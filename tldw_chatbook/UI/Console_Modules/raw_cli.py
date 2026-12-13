"""Direct-user raw CLI submission outside the provider prompt queue."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
import threading
from time import monotonic
from typing import Any
import uuid
from contextlib import nullcontext, suppress

from ...Agents.agent_models import STEP_TOOL_CALL, STEP_TOOL_RESULT
from ...Agents.run_log import (
    DEFAULT_MAX_RECORD_BYTES,
    RunLogWriter,
    configured_max_record_bytes,
    setting as run_log_setting,
)
from ...Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
    RawCliPresentation,
    message_id_from_dom_token,
)
from ...Chat.console_chat_store import RawCliMarkerTransitionError
from ...Chat.console_message_actions import ConsoleMessageActionService
from ...Chat.console_raw_cli import (
    LOCAL_COMMAND_AGENT_KIND,
    LOCAL_COMMAND_RUN_LOG_DIR,
    LOCAL_COMMAND_TASK,
    LOCAL_COMMAND_TOOL_NAME,
    RAW_CLI_ARM_DISCLOSURE_LINES,
    create_local_command_log_container,
    format_raw_cli_content,
    local_command_run_status,
    protected_local_command_log_root,
    raw_cli_activity_presentation,
    raw_cli_authority,
    raw_cli_terminal_lifecycle,
)
from ...Tools.raw_cli_executor import (
    MAX_RAW_TIMEOUT_SECONDS,
    MAX_RAW_PREVIEW_BYTES,
    RawCliRequest,
    RawCliResult,
    RawCliStreamEvent,
    validate_raw_cli_request,
)
from ...Widgets.Console.console_composer_bar import (
    ConsoleDraftStash,
    classify_console_raw_draft,
    unescape_console_raw_chat_stash,
)

_EMPTY_REFUSAL = "Raw CLI command is empty. The exact draft was restored."
_LOCKED_REFUSAL = (
    "Raw CLI is Locked. Unlock it in Settings > Privacy & Security, then arm it "
    "for this launch. The exact draft was restored."
)
_UNARMED_REFUSAL = (
    "Raw CLI is Unlocked but not armed for this launch. Choose Arm… in the "
    "composer, or arm it in Settings > Privacy & Security. The exact draft was "
    "restored."
)
#: TASK-33622.9: the composer's in-place arm, worded as Settings' own Arm.
_ARM_TITLE = "Arm raw CLI for this launch"
_ARMED_NOTICE = "Raw CLI armed for this launch. Press Enter or Run to run the command."
_ARM_LOCKED_NOTICE = (
    "Raw CLI is Locked. Unlock it in Settings > Privacy & Security, then arm it."
)
_ARM_FAILED_NOTICE = "Raw CLI could not be armed; it stays unarmed."
_AUTHORITY_CHANGED_REFUSAL = (
    "Raw CLI authority changed before launch. The exact draft was restored."
)
_CONTAINMENT_REFUSAL = (
    "Raw CLI did not launch because authority changed or process containment "
    "could not be established. The exact draft was restored."
)
_PERSISTENCE_REFUSAL = (
    "Raw CLI could not persist this command locally. The exact draft was restored."
)

_RAW_CLI_REPAINT_SECONDS = 0.05


def _utf8_prefix(value: str, byte_limit: int) -> tuple[str, bool]:
    encoded = value.encode("utf-8")
    if len(encoded) <= byte_limit:
        return value, False
    return encoded[:byte_limit].decode("utf-8", errors="ignore"), True


def _bounded_stream_append(
    stdout: str,
    stderr: str,
    stream: str,
    delta: str,
) -> tuple[str, str, bool]:
    """Append within the one combined stdout+stderr preview budget."""
    remaining = MAX_RAW_PREVIEW_BYTES - len(
        stdout.encode("utf-8") + stderr.encode("utf-8")
    )
    if remaining <= 0:
        return stdout, stderr, bool(delta)
    accepted, clipped = _utf8_prefix(delta, remaining)
    if stream == "stdout":
        stdout += accepted
    else:
        stderr += accepted
    return stdout, stderr, clipped


def restore_refused_raw_cli_stash(
    session_id: str | None,
    stash: ConsoleDraftStash,
    *,
    composer: Any | None,
    active_session_id: str | None,
    visible_session_id: str | None,
) -> bool:
    """Restore only when the composer unambiguously belongs to the origin."""
    if composer is None:
        return False
    if active_session_id != session_id or visible_session_id != session_id:
        return False
    composer.restore_stashed_draft(stash)
    return True


def prepare_visible_send(
    stash: ConsoleDraftStash | None,
    composer_accessor: Callable[[], Any | None],
    start_user_command: Callable[[ConsoleDraftStash], Any],
    commit_captured: Callable[[ConsoleDraftStash], Any] | None = None,
    *,
    captured: bool = False,
    raw_capture_scope: Callable[[], Any] = nullcontext,
) -> tuple[ConsoleDraftStash | None, Any | None, str, bool]:
    """Classify a visible draft and consume direct raw submissions.

    ``commit_captured`` (TASK-33620.15) takes a captured raw draft -- Enter,
    Send and the Workbench's send capture without clearing -- out of the
    composer before the command starts, as the destructive stash did, so a
    refusal restores it once instead of beside the live copy.

    ``captured``: ``stash`` is what the composer held at the press. Text
    typed since then is the next draft, so an empty capture (``None``) sends
    nothing but a staged image: the live composer is never read, sent or
    started as a command (on dev it was). Without it the draft is captured
    here.
    """
    if stash is not None:
        classified = classify_console_raw_draft(stash)
        if classified.kind == "raw":
            with raw_capture_scope():
                if commit_captured is not None:
                    commit_captured(stash)
                start_user_command(stash)
            return stash, None, "", True
        if classified.kind == "escaped_chat":
            stash = unescape_console_raw_chat_stash(stash)
    composer = composer_accessor()
    if stash is None and captured:
        return None, composer, "", False
    if stash is None and composer is not None:
        candidate = (
            composer.capture_draft_for_send()
            if composer.draft_text().startswith("! ")
            else None
        )
        if (
            candidate is not None
            and classify_console_raw_draft(candidate).kind == "raw"
        ):
            with raw_capture_scope():
                composer.commit_captured_draft(candidate)
                start_user_command(candidate)
            return candidate, composer, "", True
        if composer.draft_text().startswith(r"\! "):
            stash = composer.stash_draft_for_send()
        if stash is not None:
            classified = classify_console_raw_draft(stash)
            if classified.kind == "escaped_chat":
                stash = unescape_console_raw_chat_stash(stash)
    draft = (
        stash.text
        if stash is not None
        else (composer.draft_text() if composer is not None else "")
    )
    if stash is None and draft.startswith(r"\! "):
        draft = draft[1:]
    if not captured and composer is not None:
        stash = composer.capture_draft_for_send()
        draft = stash.text if stash is not None else draft
    return stash, composer, draft, False


def handle_raw_cli_message_action(controller: Any, event: Any, store: Any) -> bool:
    """Consume a raw-command Stop action; leave other actions untouched."""
    button_id = event.button.id or ""
    action_id = getattr(event.button, "console_action_id", None)
    message_id = getattr(event.button, "console_message_id", None)
    prefix = "console-message-action-raw-cli-stop-"
    if action_id != "raw-cli-stop" and not button_id.startswith(prefix):
        return False
    if not isinstance(message_id, str):
        message_id = message_id_from_dom_token(button_id.removeprefix(prefix))
    event.stop()
    session_id = store.active_session_id
    if session_id is None:
        return True
    marker = next(
        (
            message
            for message in store.messages_for_session(session_id)
            if message.id == message_id and message.raw_cli_presentation is not None
        ),
        None,
    )
    if marker is not None:
        controller.stop_user_command(marker)
    return True


class ConsoleRawCliController:
    """Capture and start one trusted user command without touching a provider."""

    def __init__(
        self,
        *,
        raw_cli_runtime: Callable[[], Any],
        active_session_id: Callable[[], str | None],
        persist_session_if_needed: Callable[[str], str | None],
        active_leaf_anchor: Callable[[str], str | None],
        persisted_leaf_anchor: Callable[[str, str], str | None],
        selected_local_root: Callable[[str], Path | None],
        private_scratch_root: Callable[[str], Path],
        refusal_stash_bank: dict[str, list[Any]],
        accepts_raw_cli_refusal_callbacks: Callable[[], bool],
        restore_stash: Callable[[str | None, ConsoleDraftStash], bool],
        append_local_error: Callable[[str | None, str], None],
        append_store_marker: Callable[..., Any],
        update_store_marker: Callable[..., Any],
        agent_runs_db: Callable[[], Any],
        run_log_access: Callable[[], Any],
        start_worker: Callable[..., Any],
        marshal_to_ui: Callable[..., Any],
        schedule_projection: Callable[[str], None] = lambda _session_id: None,
        confirm_arm: Callable[[str, str], Awaitable[bool]] | None = None,
        notify: Callable[[str, str], Any] = lambda _text, _severity: None,
        authority_changed: Callable[[], Any] = lambda: None,
        native_source: Any = None,
        emergency_stop_refusal: Callable[[], str] = lambda: "",
    ) -> None:
        self._native_source = native_source
        #: TASK-33620.1, owner decision 2026-11-23 ("hold raw CLI too"): the
        #: emergency stop's refusal copy while it holds, else "".
        self._emergency_stop_refusal = emergency_stop_refusal
        self._native_attached = native_source is not None
        self._raw_cli_runtime = raw_cli_runtime
        self._active_session_id = active_session_id
        self._persist_session_if_needed = persist_session_if_needed
        self._active_leaf_anchor = active_leaf_anchor
        self._persisted_leaf_anchor = persisted_leaf_anchor
        self._selected_local_root = selected_local_root
        self._private_scratch_root = private_scratch_root
        self._banked_stashes_by_session = refusal_stash_bank
        self._accepts_raw_cli_refusal_callbacks = accepts_raw_cli_refusal_callbacks
        self._restore_stash = restore_stash
        self._append_local_error = append_local_error
        # Task 7/8 consume these already-wired boundaries; Task 6 must not
        # invent an interim persistence or transcript representation.
        self._append_store_marker = append_store_marker
        self._update_store_marker = update_store_marker
        self._agent_runs_db = agent_runs_db
        self._run_log_access = run_log_access
        self._start_worker = start_worker
        self._marshal_to_ui = marshal_to_ui
        self._schedule_projection = schedule_projection
        self._confirm_arm = confirm_arm
        self._notify = notify
        self._authority_changed = authority_changed
        self._arm_in_flight = False

    def request_arm(self) -> bool:
        """Open the in-place arm confirmation for an unarmed raw draft.

        TASK-33622.9 (owner decision 2026-10-27): the composer's "Arm…" --
        Enter, Send or the Workbench's send on an unarmed ``! `` draft --
        arms behind the same disclosure as Settings > Privacy & Security.
        One confirmation at a time; the draft is never touched.

        Returns:
            True when a confirmation flow was started.
        """
        if self._arm_in_flight:
            self._notify("Raw CLI arm confirmation is already open.", "information")
            return False
        if self._confirm_arm is None:
            self._notify(_ARM_FAILED_NOTICE, "error")
            return False
        self._arm_in_flight = True
        try:
            self._start_worker(
                self._arm_in_place,
                exclusive=False,
                exit_on_error=False,
                name="console-raw-cli-arm",
            )
        except Exception:  # noqa: BLE001 -- no worker, no pending confirmation
            self._arm_in_flight = False
            self._notify(_ARM_FAILED_NOTICE, "error")
            return False
        return True

    async def _arm_in_place(self) -> bool:
        try:
            runtime = self._raw_cli_runtime()
            authority = raw_cli_authority(runtime)
            if authority == "locked":
                self._notify(_ARM_LOCKED_NOTICE, "warning")
                return False
            if authority == "unarmed":
                confirmed = await self._confirm_arm(  # type: ignore[misc]
                    _ARM_TITLE, "\n\n".join(RAW_CLI_ARM_DISCLOSURE_LINES)
                )
                if not confirmed:
                    return False
                if not getattr(runtime.arm(), "armed", False):
                    self._notify(_ARM_FAILED_NOTICE, "error")
                    return False
                self._notify(_ARMED_NOTICE, "warning")
            return True
        except Exception:  # noqa: BLE001 -- a failed arm leaves it unarmed
            self._notify(_ARM_FAILED_NOTICE, "error")
            return False
        finally:
            self._arm_in_flight = False
            self._authority_changed()

    def start_user_command(self, stash: ConsoleDraftStash) -> bool:
        """Start one trusted raw stash in its own non-exclusive thread worker."""
        classified = classify_console_raw_draft(stash)
        if classified.kind != "raw":
            return False
        session_id = self._active_session_id()
        held = self._emergency_stop_refusal()
        if held:
            return self._refuse(session_id, stash, held)
        if not classified.text.strip():
            return self._refuse(session_id, stash, _EMPTY_REFUSAL)

        runtime = self._raw_cli_runtime()
        if runtime.permitted is not True:
            return self._refuse(session_id, stash, _LOCKED_REFUSAL)
        if runtime.armed is not True:
            return self._refuse(session_id, stash, _UNARMED_REFUSAL)

        if not session_id:
            return self._refuse(
                session_id,
                stash,
                "Raw CLI needs an active Console session. The exact draft was restored.",
            )
        custody = None
        invocation_id = uuid.uuid4().hex
        try:
            if self._native_attached or self._native_source is not None:
                custody = self._native_source.capture(runtime, session_id, invocation_id)
            native_anchor = self._active_leaf_anchor(session_id)
            if native_anchor is not None and (
                type(native_anchor) is not str or not native_anchor.strip()
            ):
                raise RuntimeError("invalid active leaf")
            request = RawCliRequest(
                invocation_id=invocation_id,
                caller="user",
                command=classified.text,
                shell="auto",
                initial_directory=custody.root() if custody else self._submission_root(session_id),
                timeout_seconds=MAX_RAW_TIMEOUT_SECONDS,
                console_session_id=session_id,
                transcript_anchor_id=None,
            )
            request = validate_raw_cli_request(request)
            if custody is not None:
                custody.request = request
        except ValueError as exc:
            return self._refuse_before_start(custody, session_id, stash, f"Raw CLI refused: {exc}. Draft restored.")
        except Exception:  # noqa: BLE001 -- submission snapshot fails locally
            return self._refuse_before_start(
                custody,
                session_id,
                stash,
                "Raw CLI could not capture this Console context. The exact draft "
                "was restored.",
            )

        try:
            if custody is not None:
                custody._refuse_unstarted = partial(
                    self._refuse, session_id, stash, _AUTHORITY_CHANGED_REFUSAL
                )
            worker = self._start_worker(
                partial(
                    self._execute,
                    runtime,
                    request,
                    session_id,
                    stash,
                    native_anchor,
                    custody,
                ),
                thread=True,
                exclusive=False,
                name=f"console-raw-cli-{request.invocation_id}",
            )
            if custody is not None and getattr(worker, "_task", None) is not None:
                worker._task.add_done_callback(lambda task: custody.cancel_unstarted() if task.cancelled() or getattr(worker, "is_cancelled", False) else None)
        except Exception:  # noqa: BLE001 -- failed worker admission is local refusal
            return self._refuse_before_start(
                custody,
                session_id,
                stash,
                "Raw CLI worker could not start. The exact draft was restored.",
            )
        return True

    def _submission_root(self, session_id: str) -> Path:
        selected = self._selected_local_root(session_id)
        root = (
            selected if selected is not None else self._private_scratch_root(session_id)
        )
        return Path(root)

    def _refuse_before_start(self, custody, session_id, stash, message):
        if custody is not None and not custody.prevent_start():
            custody.raw.cancel(custody.request.invocation_id)
            return False
        try:
            return self._refuse(session_id, stash, message)
        finally:
            if custody is not None:
                custody.finish()

    def _execute(
        self, runtime, request, session_id, stash, native_anchor, custody=None
    ):
        if custody is None:
            return self._execute_command(
                runtime, request, session_id, stash, native_anchor
            )
        if not custody.start():
            return
        from ...Agents.execution_capacity import (
            CleanupUnprovenRefused,
            run_on_custody_thread,
        )

        # Custody runs on a daemon worker: an unproven cleanup holds that
        # worker's scopes, never this joined pool thread (TASK-40716).
        started = threading.Event()

        def execute_custody():
            started.set()
            return self._execute_custody(
                runtime, request, session_id, stash, native_anchor, custody
            )

        try:
            run_on_custody_thread(execute_custody, lambda: custody.operation)
        except CleanupUnprovenRefused as refused:
            controller = getattr(custody.runtime, "_chat_controller", None)
            if controller is not None and refused.retention is not None:
                from ...Chat.console_unproven_cleanup import offer_release

                # TASK-41307: Release sits under the command's own marker.
                marker = self._marker_id(request.invocation_id)
                with suppress(RuntimeError):  # the app already stopped
                    self._marshal_to_ui(
                        offer_release, controller, marker, refused.retention
                    )
                    self._marshal_to_ui(self._schedule_projection, session_id)
            return
        except RuntimeError:
            if started.is_set():  # the worker already refused and finished
                raise
            # No thread could start: nothing launched.
            custody.deliver(self._marshal_to_ui, self._refuse, session_id, stash, _AUTHORITY_CHANGED_REFUSAL, refusal=True)
            custody.finish()

    def _execute_custody(
        self, runtime, request, session_id, stash, native_anchor, custody
    ):
        try:
            with custody.activate():
                try:
                    try:
                        custody.check()
                    except Exception:  # noqa: BLE001 -- source failure restores the original input
                        self._marshal_to_ui(
                            self._refuse, session_id, stash, _AUTHORITY_CHANGED_REFUSAL
                        )
                        return
                    return self._execute_command(
                        runtime, request, session_id, stash, native_anchor, custody
                    )
                finally:
                    custody.finish_operation()
        except Exception:  # noqa: BLE001 -- failed worker storage admission has no launch
            custody.deliver(self._marshal_to_ui, self._refuse, session_id, stash, _AUTHORITY_CHANGED_REFUSAL, refusal=True)
        finally:
            custody.finish()

    def _execute_command(
        self,
        runtime: Any,
        request: RawCliRequest,
        session_id: str,
        stash: ConsoleDraftStash,
        native_anchor: str | None,
        custody: Any = None,
    ) -> None:
        def marshal(callback, *args):
            if custody is None:
                return self._marshal_to_ui(callback, *args)
            return custody.deliver(
                self._marshal_to_ui, callback, *args, refusal=callback == self._refuse
            )

        db = None
        run_id: str | None = None
        writer: RunLogWriter | None = None
        private_record_limit = configured_max_record_bytes()
        finalized = False
        persistence_error_reported = False

        def report_persistence_error(message: str) -> None:
            nonlocal persistence_error_reported
            if persistence_error_reported:
                return
            persistence_error_reported = True
            try:
                marshal(
                    self._append_execution_error,
                    session_id,
                    message,
                )
            except Exception:  # noqa: BLE001 -- persistence failure stays local
                pass

        def refuse_for_persistence_error() -> None:
            nonlocal persistence_error_reported
            if persistence_error_reported:
                return
            persistence_error_reported = True
            try:
                marshal(
                    self._refuse,
                    session_id,
                    stash,
                    _PERSISTENCE_REFUSAL,
                )
            except Exception:  # noqa: BLE001 -- refusal remains best-effort
                pass

        try:
            durable_conversation_id = self._persist_session_if_needed(session_id)
            if (
                type(durable_conversation_id) is not str
                or not durable_conversation_id.strip()
            ):
                refuse_for_persistence_error()
                return
            if custody is not None:
                custody.persisted(durable_conversation_id)
            anchor = None
            if native_anchor is not None:
                anchor = self._persisted_leaf_anchor(session_id, native_anchor)
                if type(anchor) is not str or not anchor.strip():
                    refuse_for_persistence_error()
                    return
            request = replace(request, transcript_anchor_id=anchor)
            if custody is not None:
                custody.request = request
        except Exception:  # noqa: BLE001 -- durable identity is mandatory
            refuse_for_persistence_error()
            return

        try:
            db = custody.database_for_run() if custody else self._agent_runs_db()
        except Exception:  # noqa: BLE001 -- unavailable persistence fails locally
            db = None
        if db is None:
            refuse_for_persistence_error()
            return
        from ...DB.base_db import operation_owned_connection

        # The native command callback owns only the connection it acquires.
        # A pre-existing caller connection remains with its original owner.
        with operation_owned_connection(db) if custody is None else nullcontext():
            if custody is not None:
                run_id = uuid.uuid4().hex
                custody.run_id = run_id
                custody.required_proven = False
            try:
                run_id = db.create_run(
                    conversation_id=durable_conversation_id,
                    agent_kind=LOCAL_COMMAND_AGENT_KIND,
                    task=LOCAL_COMMAND_TASK,
                    assistant_message_id=request.transcript_anchor_id,
                    **({"run_id": run_id} if custody is not None else {}),
                )
                if custody is not None:
                    custody.created(run_id)
                try:
                    db.append_steps(
                        run_id,
                        [
                            {
                                "index": 0,
                                "kind": STEP_TOOL_CALL,
                                "summary": "Local command started",
                                "tool_name": LOCAL_COMMAND_TOOL_NAME,
                                "args": {
                                    "command": request.command,
                                    "shell": request.shell,
                                    "cwd": str(request.initial_directory),
                                    "invocation_id": request.invocation_id,
                                },
                            }
                        ],
                    )
                except Exception:  # noqa: BLE001 -- terminalize the admitted row
                    try:
                        written = db.set_status(run_id, "error")
                        if custody is not None:
                            custody.required_proven = written is True or custody.observe_terminal("error")
                    except Exception:  # noqa: BLE001 -- original failure stays local
                        if custody is not None:
                            custody.required_proven = custody.observe_terminal("error")
                    raise
            except Exception:  # noqa: BLE001 -- never launch without its run row
                if custody is not None and custody.owner.run_id is None:
                    try:
                        row = db.get_run(run_id)
                        if row is None:
                            custody.required_proven = True
                        elif custody.matches_row(row):
                            custody.created(run_id)
                            try:
                                written = db.set_status(run_id, "error")
                                custody.required_proven = (
                                    written is True or custody.observe_terminal("error")
                                )
                            except Exception:  # noqa: BLE001 -- only original readback proves settlement
                                custody.required_proven = custody.observe_terminal(
                                    "error"
                                )
                    except Exception:  # noqa: BLE001 -- unreadable creation remains unresolved
                        pass
                refuse_for_persistence_error()
                return

            candidate_writer: RunLogWriter | None = None
            try:
                root = custody.log_root if custody is not None else self._run_log_access()
                if root is None:
                    raise RuntimeError("local command run-log root unavailable")
                # The writer's bind refuses a not-yet-existing direct child of
                # the user data directory, so the owner creates its own
                # container first (TASK-44900). With run logging switched off
                # the writer writes nothing, so nothing is created either: an
                # empty container would read as retained run-log history.
                if run_log_setting("run_log_enabled", True):
                    create_local_command_log_container(
                        protected_local_command_log_root(Path(root))
                    )
                # The log binds only where agents are refused; anywhere else
                # the bind fails and persistence reports incomplete
                # (TASK-44940).
                candidate_writer = RunLogWriter(
                    root=Path(root),
                    dir_name=LOCAL_COMMAND_RUN_LOG_DIR,
                    max_record_bytes=private_record_limit,
                    app_private=True,
                )
                candidate_writer.bind(run_id)
                if not candidate_writer.is_active:
                    raise RuntimeError("local command run-log bind failed")
                initial_record = candidate_writer.append(
                    run_id=run_id,
                    kind=LOCAL_COMMAND_AGENT_KIND,
                    type=STEP_TOOL_CALL,
                    content=request.command,
                    tool=LOCAL_COMMAND_TOOL_NAME,
                    status="running",
                    call_id=request.invocation_id,
                )
                if initial_record is None or not candidate_writer.is_active:
                    raise RuntimeError("local command run-log append failed")
                writer = candidate_writer
            except Exception:  # noqa: BLE001 -- DB remains the durable owner
                report_persistence_error("Raw CLI persistence was incomplete.")
                if candidate_writer is not None:
                    try:
                        candidate_writer.close()
                    except Exception:  # noqa: BLE001 -- close was attempted
                        pass

            def finalize_local_run(result: RawCliResult) -> None:
                nonlocal finalized
                if finalized:
                    return
                finalized = True
                status = local_command_run_status(result)
                durable_output, _ = _utf8_prefix(
                    result.record_output,
                    DEFAULT_MAX_RECORD_BYTES,
                )
                private_output, _ = _utf8_prefix(
                    result.record_output,
                    private_record_limit,
                )
                stdout_preview, _ = _utf8_prefix(
                    result.stdout_preview,
                    MAX_RAW_PREVIEW_BYTES,
                )
                remaining = MAX_RAW_PREVIEW_BYTES - len(stdout_preview.encode("utf-8"))
                stderr_preview, _ = _utf8_prefix(result.stderr_preview, remaining)
                tool_outcome = (
                    "success"
                    if result.terminal_state == "exited" and result.exit_code == 0
                    else (
                        "blocked"
                        if result.terminal_state in {"cancelled", "timed_out"}
                        else "failed"
                    )
                )
                result_step = {
                    "index": 1,
                    "kind": STEP_TOOL_RESULT,
                    "summary": "Local command completed",
                    "tool_name": LOCAL_COMMAND_TOOL_NAME,
                    "result": durable_output,
                    "args": {
                        "invocation_id": result.invocation_id,
                        "shell": result.resolved_shell,
                        "cwd": str(result.initial_directory),
                        "stdout_preview": stdout_preview,
                        "stderr_preview": stderr_preview,
                        "elapsed_seconds": result.elapsed_seconds,
                        "exit_code": result.exit_code,
                        "terminal_state": result.terminal_state,
                        "truncated": result.truncated,
                        "cleanup_proven": result.cleanup_proven,
                    },
                    "status": status,
                    "tool_outcome": tool_outcome,
                }
                try:
                    written = db.set_terminal_with_step(
                        run_id, status, None, result_step
                    )
                    if custody is not None:
                        custody.required_proven = written is True or custody.observe_terminal(status, result_step)
                except Exception:  # noqa: BLE001 -- display completion must still land
                    if custody is not None:
                        custody.required_proven = custody.observe_terminal(status, result_step)
                    report_persistence_error("Raw CLI persistence was incomplete.")
                if writer is not None:
                    try:
                        terminal_record = writer.append(
                            run_id=run_id,
                            kind=LOCAL_COMMAND_AGENT_KIND,
                            type=STEP_TOOL_RESULT,
                            content=private_output,
                            tool=LOCAL_COMMAND_TOOL_NAME,
                            status=status,
                            call_id=result.invocation_id,
                        )
                        if terminal_record is None or not writer.is_active:
                            report_persistence_error("Raw CLI persistence was incomplete.")
                    except Exception:  # noqa: BLE001 -- best-effort private log
                        report_persistence_error("Raw CLI persistence was incomplete.")
                    try:
                        writer.write_manifest(
                            {
                                "run_id": run_id,
                                "agent_kind": LOCAL_COMMAND_AGENT_KIND,
                                "status": status,
                            }
                        )
                    except Exception:  # noqa: BLE001 -- best-effort private log
                        report_persistence_error("Raw CLI persistence was incomplete.")
                    try:
                        writer.close()
                    except Exception:  # noqa: BLE001 -- close was attempted
                        report_persistence_error("Raw CLI persistence was incomplete.")

            started_at: float | None = None
            stdout = ""
            stderr = ""
            stream_truncated = False
            marker_started = False
            repaint_lock = threading.Lock()
            repaint_timer: threading.Timer | None = None
            pending_repaint: tuple[str, str, bool] | None = None
            terminal = False

            def flush_repaint() -> None:
                nonlocal repaint_timer, pending_repaint
                with repaint_lock:
                    repaint_timer = None
                    if terminal or pending_repaint is None or started_at is None:
                        return
                    pending = pending_repaint
                    pending_repaint = None
                    marshal(
                        self._update_running_marker,
                        request,
                        session_id,
                        started_at,
                        *pending,
                    )

            def cancel_repaint() -> None:
                nonlocal repaint_timer, pending_repaint, terminal
                with repaint_lock:
                    terminal = True
                    timer = repaint_timer
                    repaint_timer = None
                    pending_repaint = None
                if timer is not None:
                    timer.cancel()

            def on_registered() -> None:
                nonlocal marker_started
                marshal(
                    self._append_starting_marker,
                    request,
                    session_id,
                )
                marker_started = True

            def on_started(timestamp: float) -> None:
                nonlocal started_at
                started_at = timestamp
                marshal(
                    self._update_running_marker,
                    request,
                    session_id,
                    timestamp,
                    "",
                    "",
                    False,
                )

            def on_event(event: RawCliStreamEvent) -> None:
                nonlocal stdout, stderr, stream_truncated, repaint_timer
                nonlocal pending_repaint
                with repaint_lock:
                    if terminal:
                        return
                    stdout, stderr, clipped = _bounded_stream_append(
                        stdout,
                        stderr,
                        event.stream,
                        event.text,
                    )
                    stream_truncated = stream_truncated or event.truncated or clipped
                    pending_repaint = (stdout, stderr, stream_truncated)
                    if repaint_timer is not None:
                        return
                    repaint_timer = threading.Timer(
                        _RAW_CLI_REPAINT_SECONDS,
                        flush_repaint,
                    )
                    repaint_timer.daemon = True
                    repaint_timer.start()

            try:
                if custody is not None:
                    custody.physical_proven = False
                result = runtime.execute(
                    request,
                    on_event,
                    on_registered=on_registered,
                    on_started=on_started,
                )
            except Exception:  # noqa: BLE001 -- runtime already owns diagnostic detail
                cancel_repaint()
                failed_result = RawCliResult(
                    invocation_id=request.invocation_id,
                    caller=request.caller,
                    resolved_shell=request.shell,
                    initial_directory=request.initial_directory,
                    elapsed_seconds=(
                        0.0 if started_at is None else max(0.0, monotonic() - started_at)
                    ),
                    stdout_preview=stdout,
                    stderr_preview=stderr,
                    record_output="",
                    exit_code=None,
                    terminal_state="spawn_failed",
                    truncated=stream_truncated,
                    cleanup_proven=False,
                )
                finalize_local_run(failed_result)
                if marker_started:
                    marshal(
                        self._fail_running_marker,
                        request,
                        session_id,
                        started_at,
                        stdout,
                        stderr,
                        stream_truncated,
                    )
                else:
                    marshal(
                        self._append_execution_error,
                        session_id,
                        "Raw CLI execution failed locally.",
                    )
                return
            cancel_repaint()
            if custody is not None:
                custody.physical_proven = result.cleanup_proven is True
            finalize_local_run(result)
            if marker_started:
                marshal(
                    self._finish_marker,
                    request,
                    session_id,
                    started_at,
                    result,
                )
            if result.terminal_state == "refused":
                marshal(
                    self._refuse,
                    session_id,
                    stash,
                    _AUTHORITY_CHANGED_REFUSAL,
                )
            elif result.terminal_state == "containment_unavailable":
                marshal(
                    self._refuse,
                    session_id,
                    stash,
                    _CONTAINMENT_REFUSAL,
                )

    @staticmethod
    def _marker_id(invocation_id: str) -> str:
        return f"raw-cli-{invocation_id}"

    def _append_starting_marker(
        self,
        request: RawCliRequest,
        session_id: str,
    ) -> None:
        presentation = RawCliPresentation(
            invocation_id=request.invocation_id,
            caller=request.caller,
            lifecycle_state="starting",
            command=request.command,
            shell=request.shell,
            cwd=str(request.initial_directory),
            started_at_monotonic=None,
            elapsed_seconds=0.0,
            exit_code=None,
            truncated=False,
            cleanup_proven=None,
        )
        content, full_output = format_raw_cli_content(presentation, "", "")
        self._append_store_marker(
            session_id,
            role=ConsoleMessageRole.TOOL,
            content=content,
            tool_output_full=full_output,
            activity_presentation=raw_cli_activity_presentation("starting", None),
            raw_cli_presentation=presentation,
            record_trajectory=False,
            message_id=self._marker_id(request.invocation_id),
        )
        self._schedule_projection(session_id)

    def _update_running_marker(
        self,
        request: RawCliRequest,
        session_id: str,
        started_at: float,
        stdout: str,
        stderr: str,
        truncated: bool,
    ) -> None:
        presentation = RawCliPresentation(
            invocation_id=request.invocation_id,
            caller=request.caller,
            lifecycle_state="running",
            command=request.command,
            shell=request.shell,
            cwd=str(request.initial_directory),
            started_at_monotonic=started_at,
            elapsed_seconds=max(0.0, monotonic() - started_at),
            exit_code=None,
            truncated=bool(truncated),
            cleanup_proven=None,
        )
        content, full_output = format_raw_cli_content(presentation, stdout, stderr)
        try:
            self._update_store_marker(
                session_id,
                self._marker_id(request.invocation_id),
                content=content,
                tool_output_full=full_output,
                activity_presentation=raw_cli_activity_presentation("running", None),
                raw_cli_presentation=presentation,
            )
        except (KeyError, RawCliMarkerTransitionError):
            return
        self._schedule_projection(session_id)

    def _finish_marker(
        self,
        request: RawCliRequest,
        session_id: str,
        started_at: float | None,
        result: RawCliResult,
    ) -> None:
        lifecycle = raw_cli_terminal_lifecycle(result)
        presentation = RawCliPresentation(
            invocation_id=request.invocation_id,
            caller=request.caller,
            lifecycle_state=lifecycle,
            command=request.command,
            shell=result.resolved_shell or request.shell,
            cwd=str(result.initial_directory),
            started_at_monotonic=started_at,
            elapsed_seconds=result.elapsed_seconds,
            exit_code=result.exit_code,
            truncated=result.truncated,
            cleanup_proven=result.cleanup_proven,
        )
        content, full_output = format_raw_cli_content(
            presentation,
            result.stdout_preview,
            result.stderr_preview,
        )
        try:
            self._update_store_marker(
                session_id,
                self._marker_id(request.invocation_id),
                content=content,
                tool_output_full=full_output,
                activity_presentation=raw_cli_activity_presentation(
                    lifecycle,
                    result.exit_code,
                ),
                raw_cli_presentation=presentation,
            )
        except KeyError:
            return
        self._schedule_projection(session_id)

    def _fail_running_marker(
        self,
        request: RawCliRequest,
        session_id: str,
        started_at: float | None,
        stdout: str,
        stderr: str,
        truncated: bool,
    ) -> None:
        result = RawCliResult(
            invocation_id=request.invocation_id,
            caller=request.caller,
            resolved_shell=request.shell,
            initial_directory=request.initial_directory,
            elapsed_seconds=(
                0.0 if started_at is None else max(0.0, monotonic() - started_at)
            ),
            stdout_preview=stdout,
            stderr_preview=stderr,
            record_output="",
            exit_code=None,
            terminal_state="spawn_failed",
            truncated=truncated,
            cleanup_proven=False,
        )
        self._finish_marker(request, session_id, started_at, result)

    def stop_user_command(self, marker: ConsoleChatMessage) -> bool:
        """Stop exactly one active raw marker through its invocation id."""
        action = ConsoleMessageActionService().dispatch("raw-cli-stop", marker)
        raw_cli = marker.raw_cli_presentation
        session_id = self._active_session_id()
        if (
            action.status != "completed"
            or action.target_invocation_id is None
            or raw_cli is None
            or session_id is None
        ):
            return False
        stopping = replace(
            raw_cli,
            lifecycle_state="stopping",
            elapsed_seconds=(
                raw_cli.elapsed_seconds
                if raw_cli.started_at_monotonic is None
                else max(
                    raw_cli.elapsed_seconds,
                    monotonic() - raw_cli.started_at_monotonic,
                )
            ),
        )
        try:
            self._update_store_marker(
                session_id,
                marker.id,
                activity_presentation=raw_cli_activity_presentation("stopping", None),
                raw_cli_presentation=stopping,
            )
        except KeyError:
            return False
        self._schedule_projection(session_id)
        self._raw_cli_runtime().cancel(action.target_invocation_id)
        return True

    def _refuse(
        self,
        session_id: str | None,
        stash: ConsoleDraftStash,
        message: str,
    ) -> bool:
        if not self._refusal_callbacks_are_open():
            return False
        restored = self._restore_stash(session_id, stash)
        if not restored and session_id is not None:
            self._banked_stashes_by_session.setdefault(session_id, []).append(stash)
        self._append_local_error(session_id, message)
        return False

    def _append_execution_error(self, session_id: str, message: str) -> None:
        """Append a worker failure only while completion callbacks are open."""
        if self._refusal_callbacks_are_open():
            self._append_local_error(session_id, message)

    def _refusal_callbacks_are_open(self) -> bool:
        """Read the app-owned terminal fence, failing closed on teardown."""
        try:
            return self._accepts_raw_cli_refusal_callbacks() is True
        except Exception:  # noqa: BLE001 -- a broken lifecycle seam is closed
            return False

    def restore_banked_stashes(self, session_id: str, composer: Any) -> int:
        """Prepend exact refused stashes once their origin is reconciled."""
        if not self._refusal_callbacks_are_open():
            return 0
        stashes = self._banked_stashes_by_session.pop(session_id, [])
        for stash in reversed(stashes):
            composer.restore_stashed_draft(stash)
        return len(stashes)


__all__ = [
    "ConsoleRawCliController",
    "handle_raw_cli_message_action",
    "prepare_visible_send",
    "restore_refused_raw_cli_stash",
]
