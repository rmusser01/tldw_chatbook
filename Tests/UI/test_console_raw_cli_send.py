"""Direct-user raw CLI routing before every model-send seam."""

from __future__ import annotations

import os
from contextlib import nullcontext
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import pytest

from Tests.Chat.test_console_agent_bridge import (  # noqa: F401 - owned fixture
    _retire_original_run_databases,
)
from Tests.private_profile import private_profile_test

from tldw_chatbook.Chat.console_command_grammar import CommandParse, KIND_NOT_COMMAND
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.Tools.raw_cli_executor import RawCliResult
from tldw_chatbook.UI.Console_Modules.raw_cli import (
    ConsoleRawCliController,
    restore_refused_raw_cli_stash,
)
from tldw_chatbook.UI.Console_Modules.wiring import raw_cli_anchor_callables
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.Widgets.Console.console_composer_bar import (
    ConsoleComposerBar,
    ConsoleDraftStash,
    classify_console_raw_draft,
)
from textual.events import Key


def _stash(
    text: str,
    *,
    trusted: bool = True,
    has_paste: bool = False,
) -> ConsoleDraftStash:
    return ConsoleDraftStash(
        segments=[],
        text=text,
        has_paste=has_paste,
        raw_cli_prefix_typed=trusted,
    )


def _physical_raw_stash(command: str) -> ConsoleDraftStash:
    composer = ConsoleComposerBar()
    assert composer.handle_console_key(Key("exclamation_mark", "!")) is True
    assert composer.handle_console_key(Key("space", " ")) is True
    composer.insert_pasted_text(command)
    stash = composer.stash_draft_for_send()
    assert stash is not None
    return stash


class _Runtime:
    def __init__(self, *, permitted: bool = True, armed: bool = True) -> None:
        self.permitted = permitted
        self.armed = armed
        self.requests: list[Any] = []

    def execute(
        self,
        request: Any,
        _on_event: Any,
        *,
        on_registered: Any,
        on_started: Any,
    ) -> RawCliResult:
        self.requests.append(request)
        on_registered()
        on_started(10.0)
        return RawCliResult(
            invocation_id=request.invocation_id,
            caller=request.caller,
            resolved_shell="bash",
            initial_directory=request.initial_directory,
            elapsed_seconds=0.01,
            stdout_preview="ok\n",
            stderr_preview="",
            record_output="ok\n",
            exit_code=0,
            terminal_state="exited",
            truncated=False,
            cleanup_proven=True,
        )


def _controller(
    tmp_path: Path,
    runtime: _Runtime,
    *,
    selected_root: Path | None = None,
    anchor: str | None = "persisted-leaf",
    active_session_id: Any = lambda: "session-1",
    restore_stash: Any | None = None,
    append_local_error: Any | None = None,
    marshal_to_ui: Any | None = None,
    refusal_stash_bank: dict[str, list[ConsoleDraftStash]] | None = None,
    accepts_raw_cli_refusal_callbacks: Any = lambda: True,
    run_log_access: Any = None,
):
    restored: list[tuple[str | None, ConsoleDraftStash]] = []
    errors: list[tuple[str | None, str]] = []
    workers: list[tuple[Any, dict[str, Any]]] = []
    selected_reads: list[str] = []
    scratch_reads: list[str] = []

    def read_selected(session_id: str) -> Path | None:
        selected_reads.append(session_id)
        return selected_root

    def read_scratch(session_id: str) -> Path:
        scratch_reads.append(session_id)
        return tmp_path

    def start_worker(work: Any, **kwargs: Any) -> object:
        workers.append((work, kwargs))
        return object()

    if restore_stash is None:

        def default_restore_stash(
            session_id: str | None, stash: ConsoleDraftStash
        ) -> bool:
            restored.append((session_id, stash))
            return True

        restore_stash = default_restore_stash
    if append_local_error is None:

        def default_append_local_error(session_id: str | None, text: str) -> None:
            errors.append((session_id, text))

        append_local_error = default_append_local_error
    if marshal_to_ui is None:

        def default_marshal_to_ui(callback: Any, *args: Any) -> None:
            callback(*args)

        marshal_to_ui = default_marshal_to_ui
    if refusal_stash_bank is None:
        refusal_stash_bank = {}
    runs_db = AgentRunsDB(tmp_path / "agent-runs.db")

    controller = ConsoleRawCliController(
        raw_cli_runtime=lambda: runtime,
        active_session_id=active_session_id,
        persist_session_if_needed=lambda _session_id: "conversation-1",
        active_leaf_anchor=lambda _session_id: (
            "native-leaf" if anchor is not None else None
        ),
        persisted_leaf_anchor=lambda _session_id, _leaf_id: anchor,
        selected_local_root=read_selected,
        private_scratch_root=read_scratch,
        refusal_stash_bank=refusal_stash_bank,
        accepts_raw_cli_refusal_callbacks=accepts_raw_cli_refusal_callbacks,
        restore_stash=restore_stash,
        append_local_error=append_local_error,
        append_store_marker=lambda *args, **kwargs: None,
        update_store_marker=lambda *args, **kwargs: None,
        agent_runs_db=lambda: runs_db,
        run_log_access=run_log_access or (lambda: tmp_path / UNPROTECTED_LOG_ROOT),
        start_worker=start_worker,
        marshal_to_ui=marshal_to_ui,
    )
    return controller, restored, errors, workers, selected_reads, scratch_reads


#: TASK-44940: the default run-log root is an unprotected stand-in. The Raw
#: CLI refuses to log anywhere the agent rule does not protect, so a command
#: that reaches persistence here reports ``PERSISTENCE_INCOMPLETE`` (and its
#: durable row still lands). A test whose command must keep its log passes
#: ``_production_log_root`` on a private profile instead.
UNPROTECTED_LOG_ROOT = "unprotected-log-root"
PERSISTENCE_INCOMPLETE = "Raw CLI persistence was incomplete."


def _production_log_root() -> Path:
    """The Raw CLI's production log root, which the agent rule protects."""
    from tldw_chatbook.UI.Console_Modules.wiring import _raw_cli_run_log_root

    return _raw_cli_run_log_root()


@pytest.mark.bootstrap_profile
def test_raw_cli_controller_captures_one_submission_snapshot_and_named_worker(
    tmp_path: Path,
) -> None:
    selected = tmp_path / "selected"
    selected.mkdir()
    runtime = _Runtime()
    (
        controller,
        restored,
        errors,
        workers,
        selected_reads,
        scratch_reads,
    ) = _controller(tmp_path, runtime, selected_root=selected)
    stash = _stash("! printf ok")

    assert controller.start_user_command(stash) is True
    assert restored == []
    assert errors == []
    assert selected_reads == ["session-1"]
    assert scratch_reads == []
    assert len(workers) == 1
    work, options = workers[0]
    assert options["thread"] is True
    assert options["exclusive"] is False
    assert options["name"].startswith("console-raw-cli-")

    work()

    assert len(runtime.requests) == 1
    assert errors == [("session-1", PERSISTENCE_INCOMPLETE)]
    request = runtime.requests[0]
    assert request.caller == "user"
    assert request.command == "printf ok"
    assert request.shell == "auto"
    assert request.initial_directory == selected.resolve()
    assert request.timeout_seconds == 300.0
    assert request.console_session_id == "session-1"
    assert request.transcript_anchor_id == "persisted-leaf"


@pytest.mark.bootstrap_profile
def test_an_active_emergency_stop_holds_a_raw_command_and_clear_lets_it_run(
    tmp_path: Path,
) -> None:
    """TASK-33620.1, owner decision 2026-11-23 ("hold raw CLI too").

    The stop holds everything the composer can start. On dev a ``! `` draft
    started its command during an active stop: the raw route runs before
    the send gate. Now the command is refused with the stop's copy (naming
    /emergency-stop clear) and the exact draft comes back; once the stop is
    cleared the next raw command runs.
    """
    selected = tmp_path / "selected"
    selected.mkdir()
    runtime = _Runtime()
    controller, restored, errors, workers, _selected, _scratch = _controller(
        tmp_path, runtime, selected_root=selected
    )
    refusal = [
        "Emergency stop is active: new runs and scheduled dispatches are held. "
        "Run /emergency-stop clear to resume."
    ]
    controller._emergency_stop_refusal = lambda: refusal[0]
    held = _stash("! printf held")

    assert controller.start_user_command(held) is False
    assert workers == [], "a raw command started during an active stop"
    assert runtime.requests == []
    assert restored == [("session-1", held)]
    assert "/emergency-stop clear" in errors[0][1]

    refusal[0] = ""  # Cleared.
    assert controller.start_user_command(_stash("! printf resumed")) is True
    assert len(workers) == 1
    work, _options = workers[0]
    work()
    assert [request.command for request in runtime.requests] == ["printf resumed"]


@pytest.mark.bootstrap_profile
def test_raw_cli_anchor_resolves_the_leaf_captured_before_branch_switch(
    tmp_path: Path,
) -> None:
    runtime = _Runtime()
    runs_db = AgentRunsDB(tmp_path / "agent-runs.db")
    workers: list[Any] = []
    errors: list[str] = []
    current_leaf = "native-leaf-a"

    def persist(_session_id: str) -> str:
        nonlocal current_leaf
        current_leaf = "native-leaf-b"
        return "conversation-1"

    controller = ConsoleRawCliController(
        raw_cli_runtime=lambda: runtime,
        active_session_id=lambda: "session-1",
        persist_session_if_needed=persist,
        active_leaf_anchor=lambda _session_id: current_leaf,
        persisted_leaf_anchor=lambda _session_id, leaf_id: {
            "native-leaf-a": "persisted-leaf-a",
            "native-leaf-b": "persisted-leaf-b",
        }[leaf_id],
        selected_local_root=lambda _session_id: tmp_path,
        private_scratch_root=lambda _session_id: tmp_path,
        refusal_stash_bank={},
        accepts_raw_cli_refusal_callbacks=lambda: True,
        restore_stash=lambda _session_id, _stash: True,
        append_local_error=lambda _session_id, message: errors.append(message),
        append_store_marker=lambda *args, **kwargs: None,
        update_store_marker=lambda *args, **kwargs: None,
        agent_runs_db=lambda: runs_db,
        run_log_access=lambda: tmp_path / UNPROTECTED_LOG_ROOT,
        start_worker=lambda work, **_kwargs: workers.append(work),
        marshal_to_ui=lambda callback, *args: callback(*args),
    )

    assert controller.start_user_command(_stash("! printf branch")) is True
    assert current_leaf == "native-leaf-a"
    workers.pop()()

    assert current_leaf == "native-leaf-b"
    assert runtime.requests[0].transcript_anchor_id == "persisted-leaf-a"
    assert errors == [PERSISTENCE_INCOMPLETE]


@pytest.mark.bootstrap_profile
def test_raw_cli_persisted_anchor_rejects_leaf_owned_by_another_session() -> None:
    store = ConsoleChatStore()
    first = store.create_session(session_id="session-a")
    second = store.create_session(session_id="session-b")
    leaf = store.append_message(
        first.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="first-session leaf",
        persist=False,
    )
    store._nodes_by_session[first.id][leaf.id].persisted_message_id = "persisted-leaf-a"
    _anchor_leaf, persisted_anchor = raw_cli_anchor_callables(store)

    assert persisted_anchor(second.id, leaf.id) is None
    assert persisted_anchor(first.id, leaf.id) == "persisted-leaf-a"


@pytest.mark.bootstrap_profile
def test_raw_cli_controller_falls_back_to_private_scratch_once(tmp_path: Path) -> None:
    runtime = _Runtime()
    controller, _restored, _errors, workers, selected_reads, scratch_reads = (
        _controller(tmp_path, runtime)
    )

    assert controller.start_user_command(_stash("! pwd")) is True
    workers[0][0]()

    assert selected_reads == ["session-1"]
    assert scratch_reads == ["session-1"]
    assert runtime.requests[0].initial_directory == tmp_path.resolve()


@pytest.mark.asyncio
@private_profile_test
def test_runtime_admission_refusal_marshals_restore_to_ui(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    class RefusingRuntime(_Runtime):
        def execute(
            self,
            request: Any,
            _on_event: Any,
            *,
            on_registered: Any,
            on_started: Any,
        ) -> RawCliResult:
            del on_registered, on_started
            self.requests.append(request)
            return RawCliResult(
                invocation_id=request.invocation_id,
                caller=request.caller,
                resolved_shell=request.shell,
                initial_directory=request.initial_directory,
                elapsed_seconds=0.0,
                stdout_preview="",
                stderr_preview="",
                record_output="",
                exit_code=None,
                terminal_state="refused",
                truncated=False,
                cleanup_proven=True,
            )

    runtime = RefusingRuntime()
    marshalled: list[tuple[Any, tuple[Any, ...]]] = []
    controller, restored, errors, workers, _selected, _scratch = _controller(
        tmp_path,
        runtime,
        marshal_to_ui=lambda callback, *args: marshalled.append((callback, args)),
        run_log_access=_production_log_root,
    )
    stash = _stash("! pwd")

    assert controller.start_user_command(stash) is True
    assert restored == []
    workers[0][0]()

    assert restored == []
    assert errors == []
    assert len(marshalled) == 1

    callback, args = marshalled.pop()
    callback(*args)

    assert restored == [("session-1", stash)]
    assert "authority changed" in errors[0][1].lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("log_root", ["unprotected", "production"])
@private_profile_test
def test_prelaunch_containment_unavailable_restores_draft_on_ui_thread(
    tmp_path: Path,
    log_root: str,
    request: pytest.FixtureRequest,
) -> None:
    """The terminal path both with no kept log and with a live writer."""
    class ContainmentRefusingRuntime(_Runtime):
        def execute(
            self,
            request: Any,
            _on_event: Any,
            *,
            on_registered: Any,
            on_started: Any,
        ) -> RawCliResult:
            del on_started
            self.requests.append(request)
            on_registered()
            return RawCliResult(
                invocation_id=request.invocation_id,
                caller=request.caller,
                resolved_shell=request.shell,
                initial_directory=request.initial_directory,
                elapsed_seconds=0.0,
                stdout_preview="",
                stderr_preview="",
                record_output="",
                exit_code=None,
                terminal_state="containment_unavailable",
                truncated=False,
                cleanup_proven=True,
            )

    marshalled: list[tuple[Any, tuple[Any, ...]]] = []
    runtime = ContainmentRefusingRuntime()
    controller, restored, errors, workers, _selected, _scratch = _controller(
        tmp_path,
        runtime,
        marshal_to_ui=lambda callback, *args: marshalled.append((callback, args)),
        run_log_access=_production_log_root if log_root == "production" else None,
    )
    stash = _stash("! pwd")

    assert controller.start_user_command(stash) is True
    workers[0][0]()

    assert restored == []
    assert errors == []
    reports = [
        args
        for callback, args in marshalled
        if callback.__name__ == "_append_execution_error"
    ]
    if log_root == "unprotected":
        # The stand-in is refused before the launch, and that is reported;
        # not even its run-log directory was created.
        assert marshalled[0][0].__name__ == "_append_execution_error"
        assert reports == [("session-1", PERSISTENCE_INCOMPLETE)]
        unprotected = tmp_path / UNPROTECTED_LOG_ROOT / ".local-command-runs"
        assert not os.path.lexists(unprotected)
    else:
        from Tests.Chat.test_console_raw_cli_persistence import (
            _local_command_records,
        )

        assert reports == []
        container = _production_log_root() / ".local-command-runs"
        (run_dir,) = (path for path in container.iterdir() if path.is_dir())
        records = _local_command_records(run_dir)
        assert [record.type for record in records] == ["tool_call", "tool_result"]
        assert records[0].content == "pwd"
        assert (run_dir / "MANIFEST").is_file()
    callback, args = marshalled.pop()
    callback(*args)
    assert restored == [("session-1", stash)]
    assert "did not launch" in errors[0][1].lower()
    assert "restored" in errors[0][1].lower()


@pytest.mark.asyncio
@private_profile_test
def test_postlaunch_terminal_failure_does_not_restore_the_sent_draft(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    class TimedOutRuntime(_Runtime):
        def execute(
            self,
            request: Any,
            _on_event: Any,
            *,
            on_registered: Any,
            on_started: Any,
        ) -> RawCliResult:
            self.requests.append(request)
            on_registered()
            on_started(10.0)
            return RawCliResult(
                invocation_id=request.invocation_id,
                caller=request.caller,
                resolved_shell=request.shell,
                initial_directory=request.initial_directory,
                elapsed_seconds=3.0,
                stdout_preview="partial",
                stderr_preview="",
                record_output="partial",
                exit_code=None,
                terminal_state="timed_out",
                truncated=False,
                cleanup_proven=True,
            )

    runtime = TimedOutRuntime()
    controller, restored, errors, workers, _selected, _scratch = _controller(
        tmp_path, runtime, run_log_access=_production_log_root
    )

    assert controller.start_user_command(_stash("! sleep 10")) is True
    workers[0][0]()

    assert restored == []
    assert errors == []


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    ("text", "permitted", "armed", "copy"),
    [
        ("! ", True, True, "empty"),
        ("! echo no", False, False, "Locked"),
        ("! echo no", True, False, "not armed"),
    ],
)
def test_raw_cli_local_refusals_restore_the_exact_trusted_stash(
    tmp_path: Path,
    text: str,
    permitted: bool,
    armed: bool,
    copy: str,
) -> None:
    runtime = _Runtime(permitted=permitted, armed=armed)
    controller, restored, errors, workers, selected_reads, scratch_reads = _controller(
        tmp_path, runtime
    )
    stash = _stash(text)

    assert controller.start_user_command(stash) is False

    assert restored == [("session-1", stash)]
    assert restored[0][1] is stash
    assert restored[0][1].raw_cli_prefix_typed is True
    assert copy.lower() in errors[0][1].lower()
    assert workers == []
    assert runtime.requests == []
    assert selected_reads == []
    assert scratch_reads == []


class _Composer:
    def __init__(self, text: str) -> None:
        self.text = text
        self.restored: list[ConsoleDraftStash | None] = []

    def draft_text(self) -> str:
        return self.text

    def has_paste_segments(self) -> bool:
        return False

    def restore_stashed_draft(self, stash: ConsoleDraftStash | None) -> None:
        self.restored.append(stash)

    def capture_draft_for_send(self):
        return _stash(self.text, trusted=False)

    def stash_raw_cli_draft_for_send(self) -> ConsoleDraftStash | None:
        return None

    def commit_captured_draft(self, stash: ConsoleDraftStash) -> None:
        assert stash.text == self.text
        self.text = ""


@pytest.mark.bootstrap_profile
def test_refusal_restore_requires_active_and_visible_origin_ownership() -> None:
    stash = _stash("! pwd")
    composer = _Composer("session b")

    assert (
        restore_refused_raw_cli_stash(
            None,
            stash,
            composer=composer,
            active_session_id="session-b",
            visible_session_id="session-b",
        )
        is False
    )
    assert composer.restored == []


def _bind_visible_send_contract(screen, stash=None):
    screen._console_runtime = lambda: SimpleNamespace(
        _first_send_source_scope=nullcontext
    )
    screen._ui_responsiveness_monitor = lambda: None
    screen._answer_pending_question_with_draft = lambda _draft: False
    screen._send_console_message_from_visible_action_observed = MethodType(
        ChatScreen._send_console_message_from_visible_action_observed, screen
    )
    screen._console_visible_send_session_id = lambda: "session-1"
    screen._console_visible_draft_session_id = "session-1"
    screen._session = SimpleNamespace(refuse_send_from_unbound_composer=lambda: False)
    screen._ensure_console_chat_store = lambda: SimpleNamespace(
        set_session_draft=lambda *_args: None
    )
    screen._start_console_transcript_sync_timer = lambda: None
    screen._test_send_token = object() if stash is not None else None
    screen._console_pending_send = (
        SimpleNamespace(
            token=screen._test_send_token,
            session_id="session-1",
            stash=stash,
            received_inputs=None,
        )
        if stash is not None else None
    )


async def _send_visible_action(screen):
    return await ChatScreen._send_console_message_from_visible_action(
        screen, pending_send_token=screen._test_send_token
    )


def _route_screen(stash: ConsoleDraftStash):
    composer = _Composer(stash.text)
    raw_calls: list[ConsoleDraftStash] = []
    parsed: list[str] = []
    dispatched: list[tuple[str, ConsoleDraftStash | None]] = []

    async def dispatch(
        draft: str, *, stash: ConsoleDraftStash | None = None, session_id=None
    ) -> bool:
        dispatched.append((draft, stash))
        return True

    screen = SimpleNamespace(
        _console_pending_send_stash=stash,
        _raw_cli=SimpleNamespace(start_user_command=raw_calls.append),
        _console_composer_or_none=lambda: composer,
        query_one=lambda *_args, **_kwargs: composer,
        _console_pending_image_attachment=lambda: None,
        _focus_console_composer_if_needed=lambda **_kwargs: None,
        _dismiss_console_guidance=lambda: None,
        _console_command_registry=SimpleNamespace(
            parse=lambda text: (
                parsed.append(text) or CommandParse(kind=KIND_NOT_COMMAND)
            )
        ),
        _dispatch_console_draft_send=dispatch,
    )
    _bind_visible_send_contract(screen, stash)
    return screen, composer, raw_calls, parsed, dispatched


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_trusted_raw_stash_is_intercepted_before_slash_attachment_and_queue() -> (
    None
):
    stash = _stash("! /slash-looking-command")
    screen, _composer, raw_calls, _parsed, _dispatched = _route_screen(stash)
    staged_attachment = object()
    screen._staged_attachments = [staged_attachment]

    def forbidden() -> None:
        raise AssertionError("raw command reached a model-send seam")

    screen.query_one = lambda *_args, **_kwargs: forbidden()
    screen._console_pending_image_attachment = forbidden
    screen._console_command_registry.parse = lambda _text: forbidden()
    screen._dispatch_console_draft_send = lambda *_args, **_kwargs: forbidden()

    assert await _send_visible_action(screen) is False
    assert raw_calls == [stash]
    assert screen._console_pending_send is None
    assert screen._staged_attachments == [staged_attachment]


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stash", "expected", "expected_parse"),
    [
        (_stash(r"\! echo escaped", trusted=False), "! echo escaped", True),
        (
            _stash("! echo pasted", trusted=False, has_paste=True),
            "! echo pasted",
            False,
        ),
    ],
)
async def test_escaped_and_untrusted_bang_prefixes_follow_ordinary_chat(
    stash: ConsoleDraftStash,
    expected: str,
    expected_parse: bool,
) -> None:
    screen, _composer, raw_calls, parsed, dispatched = _route_screen(stash)

    assert await _send_visible_action(screen) is True

    assert raw_calls == []
    assert parsed == ([expected] if expected_parse else [])
    assert len(dispatched) == 1
    dispatched_text, dispatched_stash = dispatched[0]
    assert dispatched_text == expected
    assert dispatched_stash is not None
    assert dispatched_stash.text == expected
    assert dispatched_stash.raw_cli_prefix_typed is False
    assert (dispatched_stash is not stash) is expected_parse
    if expected_parse:
        assert (
            "".join(segment.text for segment in dispatched_stash.segments) == expected
        )


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_workbench_send_consumes_existing_physical_raw_provenance() -> None:
    composer = ConsoleComposerBar()
    assert composer.handle_console_key(Key("exclamation_mark", "!")) is True
    assert composer.handle_console_key(Key("space", " ")) is True
    composer.insert_pasted_text("pwd")
    raw_calls: list[ConsoleDraftStash] = []

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("alternate Send reached a model-send seam")

    screen = SimpleNamespace(
        _console_pending_send_stash=None,
        _raw_cli=SimpleNamespace(start_user_command=raw_calls.append),
        _console_composer_or_none=lambda: composer,
        query_one=forbidden,
        _console_pending_image_attachment=forbidden,
        _console_command_registry=SimpleNamespace(parse=forbidden),
        _dispatch_console_draft_send=forbidden,
    )

    _bind_visible_send_contract(screen)
    assert await _send_visible_action(screen) is False
    assert len(raw_calls) == 1
    assert raw_calls[0].text == "! pwd"
    assert raw_calls[0].raw_cli_prefix_typed is True
    assert composer.draft_text() == ""


@pytest.mark.bootstrap_profile
def test_hidden_session_refusal_banks_exact_stash_until_reconciled(
    tmp_path: Path,
) -> None:
    class RefusingRuntime(_Runtime):
        def execute(
            self,
            request: Any,
            _on_event: Any,
            *,
            on_registered: Any,
            on_started: Any,
        ) -> RawCliResult:
            del on_registered, on_started
            self.requests.append(request)
            return RawCliResult(
                invocation_id=request.invocation_id,
                caller=request.caller,
                resolved_shell=request.shell,
                initial_directory=request.initial_directory,
                elapsed_seconds=0.0,
                stdout_preview="",
                stderr_preview="",
                record_output="",
                exit_code=None,
                terminal_state="refused",
                truncated=False,
                cleanup_proven=True,
            )

    marshalled: list[tuple[Any, tuple[Any, ...]]] = []
    runtime = RefusingRuntime()
    controller, _restored, errors, workers, _selected, _scratch = _controller(
        tmp_path,
        runtime,
        active_session_id=lambda: "session-a",
        restore_stash=lambda _session_id, _stash: False,
        marshal_to_ui=lambda callback, *args: marshalled.append((callback, args)),
    )
    stash = _physical_raw_stash("pwd")

    assert controller.start_user_command(stash) is True
    workers[0][0]()
    callback, args = marshalled.pop()
    callback(*args)

    reconciled = ConsoleComposerBar()
    reconciled.load_draft("newer a")
    assert controller.restore_banked_stashes("session-a", reconciled) == 1
    restored = reconciled.stash_draft_for_send()

    assert restored is not None
    assert restored.text == "! pwdnewer a"
    assert restored.raw_cli_prefix_typed is False
    assert restored.has_paste is True
    assert restored.segments[: len(stash.segments)] == stash.segments
    classified = classify_console_raw_draft(restored)
    assert classified.kind == "chat"
    assert classified.text == "! pwdnewer a"
    assert errors[0][0] == "session-a"


@pytest.mark.bootstrap_profile
def test_hidden_session_refusal_bank_restores_multiple_stashes_in_order(
    tmp_path: Path,
) -> None:
    runtime = _Runtime(permitted=False, armed=False)
    controller, _restored, _errors, _workers, _selected, _scratch = _controller(
        tmp_path,
        runtime,
        active_session_id=lambda: "session-a",
        restore_stash=lambda _session_id, _stash: False,
    )
    first = _physical_raw_stash("first")
    second = _physical_raw_stash("second")

    assert controller.start_user_command(first) is False
    assert controller.start_user_command(second) is False

    reconciled = ConsoleComposerBar()
    reconciled.load_draft("tail")
    assert controller.restore_banked_stashes("session-a", reconciled) == 2
    assert reconciled.draft_text() == "! first! secondtail"
    assert controller.restore_banked_stashes("session-a", reconciled) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("completion", ["refused", "exception"])
@private_profile_test
async def test_marshaled_raw_completion_after_runtime_dispose_is_fenced(
    tmp_path: Path,
    completion: str,
    request: pytest.FixtureRequest,
) -> None:
    class CompletingRuntime(_Runtime):
        def execute(
            self,
            request: Any,
            _on_event: Any,
            *,
            on_registered: Any,
            on_started: Any,
        ) -> RawCliResult:
            del on_registered, on_started
            self.requests.append(request)
            if completion == "exception":
                raise RuntimeError("test runtime failure")
            return RawCliResult(
                invocation_id=request.invocation_id,
                caller=request.caller,
                resolved_shell=request.shell,
                initial_directory=request.initial_directory,
                elapsed_seconds=0.0,
                stdout_preview="",
                stderr_preview="",
                record_output="",
                exit_code=None,
                terminal_state="refused",
                truncated=False,
                cleanup_proven=True,
            )

    owner = ConsoleRuntime(type("App", (), {})())
    marshalled: list[tuple[Any, tuple[Any, ...]]] = []
    restore_attempts: list[tuple[str | None, ConsoleDraftStash]] = []

    def refuse_restore(session_id: str | None, stash: ConsoleDraftStash) -> bool:
        restore_attempts.append((session_id, stash))
        return False

    controller, _restored, errors, workers, _selected, _scratch = _controller(
        tmp_path,
        CompletingRuntime(),
        restore_stash=refuse_restore,
        refusal_stash_bank=owner.raw_cli_refusal_stash_bank,
        accepts_raw_cli_refusal_callbacks=(
            lambda: owner.accepts_raw_cli_refusal_callbacks
        ),
        marshal_to_ui=lambda callback, *args: marshalled.append((callback, args)),
        run_log_access=_production_log_root,
    )
    stash = _physical_raw_stash("pwd")

    assert controller.start_user_command(stash) is True
    workers[0][0]()
    assert len(marshalled) == 1

    await owner.dispose()
    callback, args = marshalled.pop()
    callback(*args)

    assert restore_attempts == []
    assert owner.raw_cli_refusal_stash_bank == {}
    assert errors == []


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_direct_refusal_and_banked_restore_after_dispose_are_fenced(
    tmp_path: Path,
) -> None:
    owner = ConsoleRuntime(type("App", (), {})())
    restore_attempts: list[tuple[str | None, ConsoleDraftStash]] = []

    def refuse_restore(session_id: str | None, stash: ConsoleDraftStash) -> bool:
        restore_attempts.append((session_id, stash))
        return False

    controller, _restored, errors, _workers, _selected, _scratch = _controller(
        tmp_path,
        _Runtime(),
        restore_stash=refuse_restore,
        refusal_stash_bank=owner.raw_cli_refusal_stash_bank,
        accepts_raw_cli_refusal_callbacks=(
            lambda: owner.accepts_raw_cli_refusal_callbacks
        ),
    )
    stash = _physical_raw_stash("pwd")

    await owner.dispose()
    assert controller._refuse("session-1", stash, "late refusal") is False

    assert restore_attempts == []
    assert owner.raw_cli_refusal_stash_bank == {}
    assert errors == []

    owner.raw_cli_refusal_stash_bank["session-1"] = [stash]
    composer = ConsoleComposerBar()
    composer.load_draft("later draft")
    assert controller.restore_banked_stashes("session-1", composer) == 0
    assert composer.draft_text() == "later draft"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
@pytest.mark.parametrize("captured", [False, True])
async def test_raw_publication_refusal_keeps_original_live_draft(captured):
    composer = ConsoleComposerBar()
    assert composer.handle_console_key(Key("exclamation_mark", "!"))
    assert composer.handle_console_key(Key("space", " "))
    composer.insert_pasted_text("printf preserved")
    original = composer.capture_draft_for_send()
    screen, _, raw_calls, parsed, dispatched = _route_screen(original)
    _bind_visible_send_contract(screen, original if captured else None)
    screen._console_composer_or_none = lambda: composer
    runtime = ConsoleRuntime(None)
    runtime._first_send_publishing = True
    screen._console_runtime = lambda: runtime
    notices = []
    screen.app_instance = SimpleNamespace(
        notify=lambda *args, **kwargs: notices.append(args)
    )
    revision = composer.edit_serial

    assert await _send_visible_action(screen) is False
    assert composer.draft_text() == original.text
    assert composer.edit_serial == revision
    retained = composer.capture_draft_for_send()
    assert retained.raw_cli_prefix_typed and retained.segments == original.segments
    assert not raw_calls and not parsed and not dispatched
    assert runtime._first_send_sources == 0
    assert len(notices) == 1 and "being saved" in notices[0][0]


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
@pytest.mark.parametrize("draft", ["/help", "/unknown", r"\! escaped", "ordinary"])
async def test_nonraw_routes_do_not_enter_raw_publication_gate(draft):
    screen, _, raw_calls, parsed, dispatched = _route_screen(
        _stash(draft, trusted=False)
    )

    def forbidden():
        raise AssertionError("nonraw route entered raw publication gate")

    screen._console_runtime = forbidden
    assert await _send_visible_action(screen) is True
    assert not raw_calls and parsed and dispatched


def _held_raw_screen(pending, monkeypatch):
    import tldw_chatbook.Agents.full_agent_tools_upgrade as upgrade

    monkeypatch.setattr(upgrade, "SEND_HOLD_SECONDS", 0.3)
    stash = _stash("! echo held")
    screen, composer, raw_calls, _parsed, _dispatched = _route_screen(stash)
    runtime = ConsoleRuntime(None)
    polls = []

    def check_pending():
        polls.append(1)
        return pending["on"]

    runtime._tools_check_pending = check_pending
    screen._console_runtime = lambda: runtime
    notices = []
    screen.app_instance = SimpleNamespace(
        notify=lambda *args, **kwargs: notices.append((args, kwargs))
    )
    return screen, composer, raw_calls, notices, polls, stash


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_a_raw_send_waits_for_the_tools_check_then_goes_out(monkeypatch):
    import asyncio

    pending = {"on": True}
    screen, _c, raw_calls, notices, polls, stash = _held_raw_screen(pending, monkeypatch)
    task = asyncio.create_task(_send_visible_action(screen))
    for _ in range(600):
        if len(polls) >= 3:
            break
        await asyncio.sleep(0.01)
    assert len(polls) >= 3 and not task.done()
    assert raw_calls == [] and notices == []
    pending["on"] = False
    assert await asyncio.wait_for(task, 30) is False  # raw command handled
    assert raw_calls == [stash] and notices == []


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_a_raw_send_the_check_outlasts_keeps_its_draft_and_names_why(monkeypatch):
    pending = {"on": True}
    screen, composer, raw_calls, notices, _polls, _stash = _held_raw_screen(
        pending, monkeypatch
    )
    before = composer.draft_text()
    assert await _send_visible_action(screen) is False
    assert raw_calls == [] and composer.draft_text() == before
    assert notices == [
        (
            (
                "Agent tools are still being set up. Your draft was kept; send again in a moment.",
            ),
            {"severity": "warning", "markup": False},
        )
    ]
