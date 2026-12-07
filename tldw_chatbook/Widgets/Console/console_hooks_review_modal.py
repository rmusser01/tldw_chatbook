"""Native review of saved hook definitions and their exact consent."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Button, Checkbox, Static

from tldw_chatbook import rendered_target
from tldw_chatbook.Constants import TAB_SETTINGS
from tldw_chatbook.UI.Console_Modules.hooks import HookReviewResult, in_worker_task
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

if TYPE_CHECKING:
    from textual.await_complete import AwaitComplete

    from tldw_chatbook.Agents.hook_permissions import (
        HookPermissions,
        HookReviewSnapshot,
    )
    from tldw_chatbook.Agents.run_hooks import HookSpec
    from tldw_chatbook.Chat.console_hook_review import ConsoleHookReviewProjection
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime


def command_json(spec: HookSpec) -> str:
    """Display exact argument boundaries, with control characters escaped."""
    return json.dumps(list(spec.command), ensure_ascii=True, indent=2)


def _sanitize_one_line(text: str, limit: int | None = None) -> str:
    """Escape control characters for safe single-line display, with optional truncation."""
    escaped = json.dumps(text, ensure_ascii=True)[1:-1]
    if limit is not None and len(escaped) > limit:
        return escaped[: max(1, limit - 1)] + "…"
    return escaped


def _hook_blocking_posture(entry, *, verbose: bool = False) -> str:
    """Describe whether a hook blocks execution or only observes/notifies."""
    spec = entry.spec
    if entry.source == "handler":
        if spec.required:
            return "Fail-closed (required)" if verbose else "Fail-closed"
        if "deny" in spec.effects:
            return (
                "Blocking (can deny; fail-open on error)"
                if verbose
                else "Blocking"
            )
        if spec.effects:
            return "Fail-open (adds context or edits input)" if verbose else "Fail-open"
        return "Notify (non-blocking)" if verbose else "Notify"
    if spec.event == "PreToolUse":
        return "Fail-closed (blocks tool on deny or error)" if verbose else "Fail-closed"
    if spec.event == "UserPromptSubmit":
        return "Fail-open (can deny; fails open on error)" if verbose else "Fail-open"
    return "Notify (non-blocking)" if verbose else "Notify"


def _hook_matcher_summary(entry, *, limit: int | None = 36) -> str | None:
    """Summarize the hook matcher/filter if configured."""
    spec = entry.spec
    if entry.source == "handler":
        if not spec.match:
            return None
        parts = [
            f"{key}={','.join(values)}"
            for key, values in sorted(spec.match.items())
        ]
        return _sanitize_one_line(", ".join(parts), limit)
    if not spec.matcher:
        return None
    return _sanitize_one_line(spec.matcher, limit)


def _hook_command_summary(entry, *, limit: int = 44) -> str:
    """Summarize the command or target for inline row display."""
    spec = entry.spec
    if entry.source == "handler":
        if spec.argv:
            joined = " ".join((Path(spec.argv[0]).name, *spec.argv[1:]))
            return _sanitize_one_line(joined, limit)
        if spec.server or spec.tool:
            target = f"mcp:{spec.server or '?'}/{spec.tool or '?'}"
            return _sanitize_one_line(target, limit)
        return _sanitize_one_line(spec.type, limit)
    if spec.command:
        joined = " ".join((Path(spec.command[0]).name, *spec.command[1:]))
        return _sanitize_one_line(joined, limit)
    return ""


def _hook_inline_summary(entry) -> str:
    """Build a single-line metadata summary shown inline on each hook row."""
    spec = entry.spec
    parts = [
        _sanitize_one_line(spec.event),
        _hook_blocking_posture(entry, verbose=False),
    ]
    matcher = _hook_matcher_summary(entry, limit=32)
    if matcher:
        parts.append(f"match: {matcher}")
    command = _hook_command_summary(entry, limit=44)
    if command:
        parts.append(command)
    return " · ".join(parts)


def _to_jsonable(value: Any) -> Any:
    """Recursively convert immutable mappings/sequences/sets for json.dumps."""
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_to_jsonable(item) for item in value), key=str)
    return value


def _format_hook_details(entry) -> str:
    """Format structured human-readable hook details for the expandable panel."""
    if not entry or not entry.spec:
        return "Invalid definition. Open Settings to inspect and repair the saved entry."
    spec = entry.spec
    if entry.source == "handler":
        matcher = _hook_matcher_summary(entry, limit=None)
        effects = ", ".join(sorted(spec.effects)) if spec.effects else "none"
        lines = [
            "Source: User config · v2",
            f"Handler ID: {_sanitize_one_line(spec.id)}",
            f"Type: {_sanitize_one_line(spec.type)}",
            f"Event: {_sanitize_one_line(spec.event)}",
            f"Blocking: {_hook_blocking_posture(entry, verbose=True)}",
            f"Effects: {effects}",
            f"Matcher: {matcher or 'all'}",
            f"Timeout: {spec.timeout_seconds:g}s",
        ]
        if spec.require_context:
            lines.append("Require context: yes")
        if spec.argv:
            argv_text = json.dumps(_to_jsonable(spec.argv), ensure_ascii=True, indent=2)
            lines.append(f"Command (argv):\n{argv_text}")
        if spec.cwd:
            lines.append(f"Working dir: {_sanitize_one_line(spec.cwd)}")
        if spec.env:
            env_lines = [
                f"  {_sanitize_one_line(str(k))} = {json.dumps(_to_jsonable(v), ensure_ascii=True)}"
                for k, v in sorted(spec.env.items())
            ]
            lines.append("Env:\n" + "\n".join(env_lines))
        if spec.server or spec.tool:
            server = _sanitize_one_line(spec.server or "?")
            tool = _sanitize_one_line(spec.tool or "?")
            lines.append(f"MCP target: {server} / {tool}")
        if spec.vendor_protocol:
            lines.append(f"Protocol: {_sanitize_one_line(spec.vendor_protocol)}")
        if spec.input is not None:
            input_text = json.dumps(
                _to_jsonable(spec.input), ensure_ascii=True, indent=2
            )
            lines.append(f"Input:\n{input_text}")
        return "\n".join(lines)
    return (
        f"Source: User config\n"
        f"Event: {spec.event}\n"
        f"Blocking: {_hook_blocking_posture(entry, verbose=True)}\n"
        f"Command (argv):\n{command_json(spec)}\n"
        f"Matcher: {json.dumps(_to_jsonable(spec.matcher))}\n"
        f"Timeout: {spec.timeout_s:g}s"
    )


class ConsoleHooksReviewModal(SafeModalDismissMixin, ModalScreen[HookReviewResult]):
    """Review current saved hooks; decisions never derive authority from labels."""

    SAFE_MODAL_CONTENT = "#console-hooks-review"
    BINDINGS = (("escape", "request_safe_cancel", "Cancel"),)
    CSS_PATH = str(
        Path(__file__).resolve().parents[2] / "css" / "screen_agentic_settings.tcss"
    )

    def __init__(
        self,
        *,
        snapshot: HookReviewSnapshot,
        waiting_for_send: bool,
        approve: Callable[
            [HookReviewSnapshot, Collection[str]], Awaitable[HookReviewSnapshot]
        ],
        revoke: Callable[[HookReviewSnapshot, str], Awaitable[HookReviewSnapshot]],
        disable: Callable[[HookReviewSnapshot, str], Awaitable[HookReviewSnapshot]],
        recover: Callable[[], Awaitable[HookReviewSnapshot]],
        reset: Callable[[HookReviewSnapshot], Awaitable[HookReviewSnapshot]],
        on_cancel: Callable[[], None],
        on_result: Callable[[HookReviewResult], bool] | None = None,
        on_detach: Callable[[], None] | None = None,
        runtime_projection: ConsoleHookReviewProjection | None = None,
    ) -> None:
        super().__init__()
        self.add_class("settings-hooks-review-modal")
        self.snapshot = snapshot
        self._waiting = waiting_for_send
        self._approve, self._revoke, self._disable = approve, revoke, disable
        self._recover, self._reset, self._cancel = recover, reset, on_cancel
        self._all = False
        self._selected: set[str] = set()
        self._busy = bool(runtime_projection and runtime_projection.busy)
        self._runtime_ready_pending = False
        self._runtime_result = on_result
        self._runtime_detach = on_detach
        # Public on purpose: ConsoleRuntime reads it via the HookReviewScreen
        # protocol (Chat/console_hook_review.py); do not re-privatise.
        self.hook_review_projection = runtime_projection
        self._generation = 0
        self._answer: asyncio.Future[HookReviewResult] | None = None
        #: Each Revoke/Disable button to the hook key it was rendered for, a
        #: new map per row render (TASK-42150): a late press from an earlier
        #: render resolves to nothing, not to the row now at its index.
        self._row_actions: dict[Button, str] = {}

    def update_runtime_projection(
        self, projection: ConsoleHookReviewProjection
    ) -> None:
        """Refresh disposable rows from the same resident review, including busy."""
        previous = self.hook_review_projection
        self.hook_review_projection = projection
        if not projection.busy:
            self._runtime_ready_pending = False
        if (
            previous
            and previous.snapshot is projection.snapshot
            and previous.busy == projection.busy
            and self._busy == projection.busy
        ):
            return
        self.snapshot = projection.snapshot
        self._busy = projection.busy
        if self.is_mounted:
            self.call_later(self._render_rows)

    def _submit_result(self, result: HookReviewResult) -> None:
        if self._runtime_result is None:
            self.dismiss_safe_once(result)
            return
        accepted = self._runtime_result(result)
        if result.kind == "ready":
            # Keep the presentation/token live until the runtime's original
            # permission reread has settled. Ready is not cached authority.
            if accepted:
                self._runtime_ready_pending = True
                self._busy = True
                self._sync_actions()
            return
        self.dismiss_safe_once(result)

    def answer(self) -> asyncio.Future[HookReviewResult]:
        """This review's result, settled by the modal itself.

        TASK-33621.28: not a ``push_screen`` result callback. Textual runs
        that through the requester pump's ``call_next``, and a requester that
        awaits the answer is that very pump, blocked -- the callback never
        ran and the Console's Send never settled. ``dismiss`` settles this
        future synchronously instead, and leaving the DOM without a dismissal
        settles it as a cancel, so a waiting caller always resumes.

        Returns:
            The same future on every call, created on first use. It resolves
            to the ``HookReviewResult`` the modal was dismissed with --
            ``HookReviewResult("cancel")`` for a bare dismissal or an unmount
            without one -- and is never cancelled or failed by the modal.
        """
        if self._answer is None:
            self._answer = asyncio.get_running_loop().create_future()
        return self._answer

    def _settle(self, result: HookReviewResult) -> None:
        answer = self.answer()
        if not answer.done():
            answer.set_result(result)

    def dismiss(self, result: HookReviewResult | None = None) -> AwaitComplete:
        """Settle ``answer()`` first, then dismiss as Textual does.

        Settling here, synchronously, is the TASK-33621.28 fix: a waiting
        caller resumes without any pump flushing a result callback.

        Args:
            result: The review outcome; ``None`` settles the answer as
                ``HookReviewResult("cancel")``. Passed on to Textual unchanged.

        Returns:
            Textual's ``Screen.dismiss`` awaitable, which completes once the
            modal has been popped.
        """
        self._settle(result or HookReviewResult("cancel"))
        return super().dismiss(result)

    def compose(self) -> ComposeResult:
        with Vertical(id="console-hooks-review"):
            yield Static("Review hooks", id="console-hooks-title")
            yield Static(self._notice(), id="console-hooks-notice", markup=False)
            with Horizontal(id="console-hooks-tabs"):
                yield Button(
                    "Needs review",
                    id="console-hooks-needs",
                    classes="hook-review-action",
                )
                yield Button(
                    "All hooks", id="console-hooks-all", classes="hook-review-action"
                )
                yield Button(
                    "Retry refresh",
                    id="console-hooks-retry",
                    classes="hook-review-action",
                )
                yield Button(
                    "Reset state",
                    id="console-hooks-reset",
                    disabled=self.snapshot.store_revision != ("", 0),
                    classes="hook-review-action",
                )
            rows = VerticalScroll(id="console-hooks-list")
            rows.compose = self._rows
            yield rows
            yield Button(
                "Manage in Settings (keeps draft)"
                if self._waiting
                else "Manage in Settings",
                id="console-hooks-settings",
                classes="hook-review-action",
            )
            with Horizontal(id="console-hooks-actions"):
                yield Button(
                    "Not now" if self._waiting else "Close",
                    id="console-hooks-cancel",
                    classes="hook-review-action",
                )
                yield Button(
                    "Allow all & Send" if self._waiting else "Allow all",
                    id="console-hooks-allow-all",
                    disabled=not self._pending(),
                    classes="hook-review-action",
                )
                yield Button(
                    "Allow selected",
                    id="console-hooks-allow-selected",
                    disabled=True,
                    classes="hook-review-action",
                )
                ready = Button(
                    "Continue Send",
                    id="console-hooks-ready",
                    disabled=not self.snapshot.ready,
                    classes="hook-review-action",
                )
                ready.display = self._waiting
                yield ready

    def _notice(self) -> str:
        platform = self._platform_notice()
        notice = self._review_notice()
        return f"{platform}\n{notice}" if platform else notice

    def _review_notice(self) -> str:
        if self.snapshot.notice:
            return self.snapshot.notice
        if not self.snapshot.ready:
            return self.snapshot.blocked_reason or "Review hooks."
        return "No enabled hooks need review. Permissions are remembered for these exact definitions."

    def _platform_notice(self) -> str | None:
        """Name the platform refusal while an enabled legacy hook would meet it.

        TASK-43190: the app's runtime attaches native custody, which refuses
        every legacy ``[[hooks.hook]]`` launch without process groups.
        """
        # Deferred like the module's other run_hooks use (boot path).
        from tldw_chatbook.Agents import run_hooks

        if run_hooks.native_hook_launch_supported():
            return None
        enabled = any(
            row.entry is not None
            and row.entry.source == "hook"
            and row.state in {"pending", "approved"}
            for row in self.snapshot.rows
        )
        return run_hooks.UNSUPPORTED_PLATFORM_NOTICE if enabled else None

    def _pending(self) -> set[str]:
        return {
            row.entry.key
            for row in self.snapshot.rows
            if row.entry and row.state == "pending"
        }

    def _rows(self) -> ComposeResult:
        self._row_actions = {}
        visible = [
            row
            for row in self.snapshot.rows
            if self._all or row.state in {"pending", "invalid", "recovery"}
        ]
        if not visible:
            yield Static(
                "No hooks need review." if not self._all else "No hooks configured.",
                markup=False,
            )
        for index, row in enumerate(self.snapshot.rows):
            if row not in visible:
                continue
            entry = row.entry
            with Vertical(classes="hook-review-row", id=f"hook-review-row-{index}"):
                if entry is None:
                    yield Static(
                        self.snapshot.blocked_reason
                        or "Permission state needs recovery.",
                        markup=False,
                    )
                    continue
                raw_rows = (
                    self.snapshot.config.section.get(entry.source, [])
                    if isinstance(self.snapshot.config.section, dict)
                    else []
                )
                raw = (
                    raw_rows[entry.index]
                    if isinstance(raw_rows, list) and entry.index < len(raw_rows)
                    else {}
                )
                title = raw.get("name") if isinstance(raw, dict) else None
                title = (
                    title
                    if isinstance(title, str)
                    else entry.spec.event
                    + " / "
                    + (
                        entry.spec.id
                        if entry.source == "handler"
                        else Path(entry.spec.command[0]).name
                    )
                    if entry.spec
                    else "Invalid hook"
                )
                # One-line JSON escapes prevent terminal controls or markup in chrome.
                title = json.dumps(title, ensure_ascii=True)[1:-1][:48]
                with Horizontal(classes="hook-review-heading"):
                    yield Checkbox(
                        Text(f"{index + 1} - {title}"),
                        id=f"hook-review-select-{index}",
                        classes="hook-review-select",
                        disabled=row.state != "pending",
                    )
                    yield Button(
                        "Details",
                        id=f"hook-review-details-{index}",
                        classes="hook-review-action hook-review-details",
                    )
                yield Static(
                    f"{row.change} | {row.state.capitalize()}",
                    classes="hook-review-state",
                    markup=False,
                )
                if entry.spec is not None:
                    yield Static(
                        _hook_inline_summary(entry),
                        classes="hook-review-meta",
                        markup=False,
                    )
                if entry.error:
                    yield Static(
                        entry.error + " Repair in Settings or disable Console hooks.",
                        markup=False,
                    )
                with Horizontal(classes="hook-review-controls"):
                    if row.state == "approved":
                        revoke = Button(
                            "Revoke now",
                            id=f"hook-review-revoke-{index}",
                            classes="hook-review-action",
                        )
                        self._row_actions[revoke] = entry.key
                        yield revoke
                    if (
                        entry.source == "hook"
                        and entry.enabled is not False
                        and isinstance(raw, dict)
                    ):
                        disable = Button(
                            "Disable now",
                            id=f"hook-review-disable-{index}",
                            classes="hook-review-action",
                        )
                        self._row_actions[disable] = entry.key
                        yield disable

    async def _render_rows(self) -> None:
        self._selected.clear()
        region = self.query_one("#console-hooks-list", VerticalScroll)
        await region.recompose()
        if self.app.screen is not self:
            return
        for notice in self.query("#console-hooks-notice").results(Static):
            notice.update(self._notice())
        self._sync_actions()

    def _sync_actions(self) -> None:
        for button in self.query(Button):
            if button.id not in {"console-hooks-cancel", "console-hooks-settings"}:
                button.disabled = self._busy
        for checkbox in self.query(Checkbox):
            index = int((checkbox.id or "").rsplit("-", 1)[-1])
            checkbox.disabled = (
                self._busy or self.snapshot.rows[index].state != "pending"
            )
        self.query_one("#console-hooks-allow-all", Button).disabled = (
            self._busy or not self._pending()
        )
        self.query_one("#console-hooks-allow-selected", Button).disabled = (
            self._busy or not self._selected
        )
        self.query_one("#console-hooks-ready", Button).disabled = (
            self._busy or not self._waiting or not self.snapshot.ready
        )
        self.query_one("#console-hooks-reset", Button).disabled = (
            self._busy or self.snapshot.store_revision != ("", 0)
        )

    def on_mount(self) -> None:
        self._sync_actions()

    @on(Checkbox.Changed)
    def _selection_changed(self, event: Checkbox.Changed) -> None:
        event.stop()
        if not event.checkbox.is_mounted:
            return
        index = int((event.checkbox.id or "").rsplit("-", 1)[-1])
        if index >= len(self.snapshot.rows):
            return
        row = self.snapshot.rows[index]
        if row.entry and row.state == "pending":
            if event.value:
                self._selected.add(row.entry.key)
            else:
                self._selected.discard(row.entry.key)
        self._sync_actions()

    @on(Button.Pressed)
    async def _pressed(self, event: Button.Pressed) -> None:
        event.stop()
        action = event.button.id or ""
        if action == "console-hooks-cancel":
            await self.request_safe_cancel(source="button")
            return
        if action == "console-hooks-settings":
            self._cancel()
            self._generation += 1
            self._submit_result(HookReviewResult("settings"))
            return
        if self._busy:
            return
        if action in {"console-hooks-needs", "console-hooks-all"}:
            self._all = action == "console-hooks-all"
            await self._render_rows()
        elif action.startswith("hook-review-details-"):
            index = int(action.rsplit("-", 1)[-1])
            containers = self.query(f"#hook-review-row-{index}")
            if not containers:
                return
            container = containers.first(Vertical)
            existing = container.query(".hook-review-detail")
            if existing:
                await existing.remove()
            else:
                entry = self.snapshot.rows[index].entry
                details = _format_hook_details(entry)
                detail = Static(details, classes="hook-review-detail", markup=False)
                controls = container.query(".hook-review-controls")
                if not controls:
                    return
                await container.mount(detail, before=controls.first())
                if self.app.screen is self and detail.is_mounted:
                    detail.scroll_visible(top=True, immediate=True)
        elif action == "console-hooks-ready" and self.snapshot.ready:
            self._submit_result(HookReviewResult("ready", self.snapshot))
        else:
            key = None
            if action.startswith(("hook-review-revoke-", "hook-review-disable-")):
                # The hook this button was rendered for, never the index in
                # its id: a late press from an earlier render would name
                # whichever hook now holds that row.
                key = rendered_target(self._row_actions, event.button)
                if key is None:
                    return
            self._busy = True
            self._sync_actions()
            self.run_worker(
                self._mutate(action, key), group="hook-review-write", exclusive=True
            )

    async def _mutate(self, action: str, key: str | None = None) -> None:
        generation = self._generation
        try:
            if action == "console-hooks-retry":
                updated = await self._recover()
            elif action == "console-hooks-reset":
                confirmed = asyncio.get_running_loop().create_future()

                def answer(result: bool | None) -> None:
                    if not confirmed.done():
                        confirmed.set_result(bool(result))

                self.app.push_screen(
                    ConfirmationDialog(
                        "Reset hook permissions?",
                        "Forget invalid permission state. Every enabled hook will need review.",
                        confirm_label="Reset",
                        confirm_callback=lambda: None,
                    ),
                    callback=answer,
                )
                if not await confirmed:
                    return
                updated = await self._reset(self.snapshot)
            elif action.startswith(("hook-review-revoke-", "hook-review-disable-")):
                assert key is not None
                mutate = (
                    self._revoke
                    if action.startswith("hook-review-revoke-")
                    else self._disable
                )
                updated = await mutate(self.snapshot, key)
            elif action in {"console-hooks-allow-all", "console-hooks-allow-selected"}:
                keys = (
                    self._pending()
                    if action.endswith("-all")
                    else self._selected.copy()
                )
                updated = await self._approve(self.snapshot, keys)
            else:
                return
            if generation != self._generation or self.app.screen is not self:
                return
            self.snapshot = updated
            if self._waiting and updated.ready:
                self._submit_result(HookReviewResult("ready", updated))
            else:
                await self._render_rows()
        except Exception:  # noqa: BLE001 -- retain draft and show a bounded failure
            if (
                generation == self._generation
                and self.is_mounted
                and self.app.screen is self
            ):
                try:
                    updated = await self._recover()
                    if (
                        generation != self._generation
                        or not self.is_mounted
                        or self.app.screen is not self
                    ):
                        return
                    self.snapshot = updated
                    await self._render_rows()
                except (OSError, ValueError):
                    pass
                except RuntimeError:
                    if self._runtime_result is None:
                        raise
                    # A displaced runtime review can refuse both the action
                    # and its refresh. Keep that refusal out of worker teardown.
                if (
                    generation != self._generation
                    or not self.is_mounted
                    or self.app.screen is not self
                ):
                    return
                for notice in self.query("#console-hooks-notice").results(Static):
                    notice.update(
                        "Hooks or permissions changed, or the save failed. Review current state and retry."
                    )
        finally:
            projection = self.hook_review_projection
            self._busy = (
                self._runtime_ready_pending or projection.busy
                if projection is not None
                else False
            )
            if self.is_mounted and self.app.screen is self:
                self._sync_actions()

    async def _perform_safe_cancel(self, *, source: str) -> None:
        self._generation += 1
        self._cancel()
        self._submit_result(HookReviewResult("cancel"))

    def on_unmount(self) -> None:
        self._generation += 1
        if self._runtime_detach is not None:
            self._runtime_detach()
        elif not self._safe_dismiss_committed:
            self._cancel()
        self._settle(HookReviewResult("cancel"))


async def request_hook_review(
    screen: Screen,
    owner: HookPermissions,
    snapshot: HookReviewSnapshot,
    waiting: bool,
    on_cancel: Callable[[], None],
) -> HookReviewResult:
    """Present the shared modal and wait for the modal's own answer.

    Await this from a worker. The answer does not depend on any pump's
    ``call_next`` (see ``ConsoleHooksReviewModal.answer``), but the APP pump
    delivers every key and click the modal needs, so awaiting it on the app
    pump -- a handler or an ``app.call_later`` callback -- still freezes the
    whole app (TASK-33621.28). ``ConsoleHooksController.dispatch`` hands the
    review of a Send made off a worker's own task to a worker for exactly
    this reason.
    """
    if not in_worker_task():
        # W003 cannot see this await (the modal settles its own answer), so
        # a new caller on a pump is reported here rather than found frozen.
        # Class and widget id, and a bool: no permission content is logged.
        logger.error(
            "Hook review awaited outside a worker task (screen={}, "
            "waiting_for_send={}): the caller's message pump is blocked until "
            "the review closes (TASK-33621.28).",
            type(screen).__name__ + (f"#{screen.id}" if screen.id else ""),
            waiting,
        )
    modal = ConsoleHooksReviewModal(
        snapshot=snapshot,
        waiting_for_send=waiting,
        approve=lambda saved, keys: asyncio.to_thread(owner.approve, saved, keys),
        revoke=lambda saved, key: asyncio.to_thread(owner.revoke, saved, key),
        disable=lambda saved, key: asyncio.to_thread(owner.disable, saved, key),
        recover=lambda: asyncio.to_thread(owner.recover),
        reset=lambda saved: asyncio.to_thread(owner.reset_invalid_state, saved),
        on_cancel=on_cancel,
    )
    answer = modal.answer()
    screen.app.push_screen(modal)
    try:
        result = await answer
    except asyncio.CancelledError:
        on_cancel()
        if screen.app.screen is modal:
            await modal.request_safe_cancel(source="caller")
        raise
    if result.kind == "settings":
        screen.post_message(NavigateToScreen(TAB_SETTINGS, {"category": "hooks"}))
    return result


def project_runtime_hook_review(runtime: ConsoleRuntime, pending) -> bool | None:
    """Project the resident hook head synchronously, with no retained view callback."""
    view = runtime.view
    if view is None:
        return (
            False if getattr(pending, "decision_type", None) == "hook_review" else None
        )
    try:
        app = view.app
        current = app.screen
    except (AttributeError, RuntimeError):
        return (
            False if getattr(pending, "decision_type", None) == "hook_review" else None
        )
    selected = getattr(pending, "decision_type", None) == "hook_review"
    presented = [
        screen
        for screen in getattr(app, "screen_stack", (current,))
        if getattr(screen, "hook_review_projection", None) is not None
    ]
    matching = None
    for screen in presented:
        prior = screen.hook_review_projection
        if (
            selected
            and prior.review_id == pending.decision_id
            and prior.generation == pending.payload["generation"]
            and prior.attachment_generation == runtime._attached_generation
        ):
            matching = screen
        else:
            dismiss = getattr(screen, "dismiss_safe_once_when_on_top", None)
            if callable(dismiss):
                dismiss(HookReviewResult("cancel"))
    if not selected:
        return None
    if not callable(getattr(app, "push_screen", None)):
        return False
    if pending.session_id != runtime.chat_controller.store.active_session_id:
        return False
    if matching is None and not runtime.has_answerable_view():
        return False
    host = runtime.chat_controller._interrupt_host
    projection = host.claim_hook_review_presentation(
        pending.decision_id,
        pending.payload["generation"],
        runtime._attached_generation,
        # ScreenResume can precede the popped modal's late Unmount release.
        replace_existing=matching is None,
    )
    if projection is None:
        return False
    if matching is not None:
        if (
            matching.hook_review_projection.presentation_token
            is projection.presentation_token
        ):
            matching.update_runtime_projection(projection)
            return True
        matching.dismiss_safe_once_when_on_top(HookReviewResult("cancel"))
        return False

    def apply(action, expected, keys=()):
        return runtime.apply_hook_review_action(
            projection.review_id,
            projection.generation,
            action,
            expected,
            tuple(keys),
            presentation_token=projection.presentation_token,
        )

    def resolve(result):
        accepted = runtime.resolve_initial_hook_review(
            projection.review_id,
            projection.generation,
            result,
            presentation_token=projection.presentation_token,
        )
        if accepted and result.kind == "settings":
            current_view = runtime.view
            if current_view is not None:
                current_view.post_message(
                    NavigateToScreen(TAB_SETTINGS, {"category": "hooks"})
                )
        return accepted

    modal = ConsoleHooksReviewModal(
        snapshot=projection.snapshot,
        waiting_for_send=projection.waiting_for_send,
        approve=lambda saved, keys: apply("approve", saved, keys),
        revoke=lambda saved, key: apply("revoke", saved, (key,)),
        disable=lambda saved, key: apply("disable", saved, (key,)),
        recover=lambda: apply("recover", modal.snapshot),
        reset=lambda saved: apply("reset", saved),
        on_cancel=lambda: None,
        on_result=resolve,
        on_detach=lambda: host.release_hook_review_presentation(
            projection.review_id, projection.generation, projection.presentation_token
        ),
        runtime_projection=projection,
    )
    try:
        app.push_screen(modal)
    except BaseException:
        host.release_hook_review_presentation(
            projection.review_id, projection.generation, projection.presentation_token
        )
        raise
    return True
