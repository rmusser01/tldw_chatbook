"""Native Console hook review routing, draft retention, and literal details."""

import asyncio
from contextlib import ExitStack
import os

import pytest

from Tests.Agents.test_hook_permissions import _approve, _count_reads
from Tests.Agents.test_hook_permissions import hook_file as _hook_file
from Tests.UI.pump_probe import console_attach_ended
from Tests.UI.test_console_workbench_contract import (
    ConsoleHarness,
    _configure_native_ready_console,
)
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from tldw_chatbook.Widgets.Console.console_hooks_review_modal import (
    ConsoleHooksReviewModal,
)

pytestmark = pytest.mark.bootstrap_profile

hook_file = _hook_file


def _send_in_worker(console, draft):
    """Send the way a worker caller does (spoken "Console, send."), which
    waits for the review and returns the settled outcome. A caller outside a
    worker gets AWAITING_REVIEW at once and the review runs in a worker of its
    own (TASK-33621.28), so it cannot observe these outcomes."""
    return console.run_worker(
        console._dispatch_console_draft_send(draft), group="test-hook-send"
    )


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_hooks_action_is_reachable_and_returns_focus(size, hook_file):
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=size) as pilot:
        console = host.screen
        await _wait_for_selector(console, pilot, "#console-control-hooks")
        button = console.query_one("#console-control-hooks")
        assert button.region.width and button.region.right <= console.region.right
        await console._refresh_console_hooks()
        assert str(button.label).endswith(" 1")
        assert button.tooltip == "Hook permissions: 1 need review"
        button.focus()
        await pilot.press("enter")
        async with asyncio.timeout(5):
            while not isinstance(host.screen, ConsoleHooksReviewModal):
                await pilot.pause(0.01)
        modal = host.screen
        await _wait_for_selector(modal, pilot, "#console-hooks-review")
        await pilot.pause()
        assert not modal._selected
        assert (
            modal.query_one("#console-hooks-cancel").region.bottom
            <= modal.region.bottom
        )
        await pilot.press("escape")
        await pilot.pause()
        assert host.screen is console and console.focused is button


async def test_a_warm_console_refresh_shows_an_unsafe_store_directory(
    hook_file, monkeypatch
):
    """TASK-33642: a warm refresh reuses the hook snapshot, not past a change.

    The Console's visit refresh reuses the last hook snapshot while nothing
    it read moved; a profile directory made group-writable after approval
    must reach the control bar on the next refresh, as a full read would.

    Args:
        hook_file: The private profile's config with one hook defined.
        monkeypatch: Counts full reads and control projection.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen
        await _wait_for_selector(console, pilot, "#console-control-hooks")
        owner = console._console_runtime().ensure_hook_permissions()
        reads = _count_reads(owner, monkeypatch)
        assert _approve(owner).ready
        for _ in range(3):  # settle the reuse (a reconcile write costs one)
            await console._refresh_console_hooks()
        approved = console._console_hook_review_snapshot
        assert approved.ready
        read_count = len(reads)
        await console._refresh_console_hooks()
        assert len(reads) == read_count
        assert console._console_hook_review_snapshot is approved
        button = console.query_one("#console-control-hooks")
        approved_tooltip = button.tooltip
        projections = []
        with monkeypatch.context() as patch:
            patch.setattr(
                console, "_sync_console_control_bar", lambda: projections.append(1)
            )
            button.add_class("hooks-attention")
            console._apply_console_hooks_state(approved)
            assert not button.has_class("hooks-attention")
            assert projections == []
        directory = console._console_hook_review_snapshot.store_path.parent
        with ExitStack() as restore:
            if os.name == "nt":
                from Tests.Backup_Recovery.windows_acl_fixture import (
                    _replace_protected_windows_dacl,
                    preserve_windows_dacl,
                )
                from tldw_chatbook.Utils.windows_files import _native

                restore.enter_context(preserve_windows_dacl(directory))
                _replace_protected_windows_dacl(
                    directory,
                    f"D:P(A;;FA;;;{_native().user_sid})"
                    "(A;;FA;;;SY)(A;;FA;;;BA)(A;;FA;;;WD)",
                )
            else:
                mode = directory.stat().st_mode & 0o777
                restore.callback(directory.chmod, mode)
                directory.chmod(mode | 0o020)
            await console._refresh_console_hooks()
            await pilot.pause()
            refreshed = console._console_hook_review_snapshot
            tooltip = console.query_one("#console-control-hooks").tooltip

    assert not refreshed.ready, "the control bar kept the approved state"
    assert tooltip != approved_tooltip, tooltip


@pytest.mark.parametrize("v2", [False, True])
async def test_next_send_cancel_keeps_draft_then_allow_resumes_once(hook_file, v2):
    from tldw_chatbook.UI.Console_Modules.prompt_queue import (
        ConsolePromptDispatchResult,
        ConsolePromptDispatchStatus,
    )

    if v2:
        import toml

        raw = toml.loads(hook_file.read_text())
        legacy = raw["hooks"]["hook"][0]
        raw["hooks"] = {
            "handler": [
                {
                    "id": "next-send-v2",
                    "event": "PostToolUse",
                    "type": "command",
                    "effects": [],
                    "argv": legacy["command"],
                }
            ]
        }
        hook_file.write_text(toml.dumps(raw))

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen
        composer = console._console_composer_or_none()
        composer.load_draft("retained draft")
        await pilot.pause()
        session_id = console._console_visible_send_session_id()
        calls = []

        async def dispatch(draft, **kwargs):
            calls.append(draft)
            return ConsolePromptDispatchResult(
                ConsolePromptDispatchStatus.SENT, session_id, ""
            )

        console._prompt_queue.dispatch = dispatch
        first = _send_in_worker(console, "retained draft")
        async with asyncio.timeout(5):
            while not isinstance(host.screen, ConsoleHooksReviewModal):
                await pilot.pause(0.01)
        await pilot.press("escape")
        assert not await first.wait()
        assert composer.draft_text() == "retained draft" and calls == []
        # TASK-36389: each dismissal reattaches the Console. A Send started
        # before that attach ends was refused when the attach ran late.
        await console_attach_ended(console)
        second = _send_in_worker(console, "retained draft")
        async with asyncio.timeout(5):
            while not isinstance(host.screen, ConsoleHooksReviewModal):
                await pilot.pause(0.01)
        modal = host.screen
        await _wait_for_selector(modal, pilot, "#hook-review-details-0", timeout=5)
        await pilot.click("#hook-review-details-0")
        from textual.widgets import Static

        detail = str(modal.query_one(".hook-review-detail", Static).render())
        assert '"-c"' in detail and '"pass"' in detail
        await pilot.click("#console-hooks-allow-all")
        assert await second.wait()
        assert calls == ["retained draft"]
        await console_attach_ended(console)
        third = await console._dispatch_console_draft_send("retained draft")
        assert third and calls == ["retained draft", "retained draft"]
        assert host.screen is console


async def test_escape_during_approval_keeps_send_cancelled(hook_file):
    from tldw_chatbook.UI.Console_Modules.prompt_queue import (
        ConsolePromptDispatchResult,
        ConsolePromptDispatchStatus,
    )

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen
        composer = console._console_composer_or_none()
        composer.load_draft("keep while saving")
        await pilot.pause()
        calls = []

        async def dispatch(draft, **kwargs):
            calls.append(draft)
            return ConsolePromptDispatchResult(
                ConsolePromptDispatchStatus.SENT,
                console._console_visible_send_session_id(),
                "",
            )

        console._prompt_queue.dispatch = dispatch
        send = _send_in_worker(console, "keep while saving")
        async with asyncio.timeout(5):
            while not isinstance(host.screen, ConsoleHooksReviewModal):
                await pilot.pause(0.01)
        modal = host.screen
        await _wait_for_selector(modal, pilot, "#console-hooks-allow-all", timeout=5)
        saved = asyncio.Event()
        release = asyncio.Event()
        original = modal._approve

        async def paused_write(expected, keys):
            current = await original(expected, keys)
            saved.set()
            await release.wait()
            return current

        modal._approve = paused_write
        await pilot.click("#console-hooks-allow-all")
        await asyncio.wait_for(saved.wait(), 5)
        await pilot.press("escape")
        assert not await send.wait()
        release.set()
        await pilot.pause()
        assert host.screen is console and calls == []
        assert composer.draft_text() == "keep while saving"
        assert console._console_runtime().ensure_hook_permissions().snapshot().ready


async def test_partial_approval_keeps_review_open_and_settings_cancels_send(hook_file):
    import toml

    raw = toml.loads(hook_file.read_text())
    raw["hooks"]["hook"].append({**raw["hooks"]["hook"][0], "id": "two"})
    hook_file.write_text(toml.dumps(raw))
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(80, 24)) as pilot:
        console = host.screen
        composer = console._console_composer_or_none()
        composer.load_draft("keep for settings")
        await pilot.pause()
        posted = []
        original_post = console.post_message

        def post(message):
            from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

            if isinstance(message, NavigateToScreen):
                posted.append(message)
            return original_post(message)

        console.post_message = post
        send = _send_in_worker(console, "keep for settings")
        async with asyncio.timeout(5):
            while not isinstance(host.screen, ConsoleHooksReviewModal):
                await pilot.pause(0.01)
        modal = host.screen
        await _wait_for_selector(modal, pilot, "#hook-review-select-0", timeout=5)
        await pilot.click("#hook-review-select-0")
        await pilot.click("#console-hooks-allow-selected")
        async with asyncio.timeout(5):
            while modal.snapshot.pending_count != 1 or modal._busy:
                await pilot.pause(0.01)
        assert host.screen is modal and not send.is_finished
        assert await pilot.click("#console-hooks-settings")
        assert not await asyncio.wait_for(send.wait(), 5)
        await pilot.pause()
        assert composer.draft_text() == "keep for settings"
        assert posted


async def test_all_hooks_exposes_current_revoke_and_disable_actions(hook_file):
    import toml

    from tldw_chatbook.Agents.hook_permissions import HookPermissions

    owner = HookPermissions()
    pending = owner.snapshot()
    owner.approve(pending, [pending.rows[0].entry.key])
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(80, 24)) as pilot:
        console = host.screen
        await _wait_for_selector(console, pilot, "#console-control-hooks")
        console.query_one("#console-control-hooks").focus()
        await pilot.press("enter")
        async with asyncio.timeout(5):
            while not isinstance(host.screen, ConsoleHooksReviewModal):
                await pilot.pause(0.01)
        modal = host.screen
        await _wait_for_selector(modal, pilot, "#console-hooks-all")
        modal.query_one("#console-hooks-all").focus()
        await pilot.press("enter")
        await _wait_for_selector(modal, pilot, "#hook-review-revoke-0")
        modal.query_one("#hook-review-revoke-0").focus()
        await pilot.press("enter")
        async with asyncio.timeout(5):
            while modal.snapshot.ready or modal._busy:
                await pilot.pause(0.01)
        assert owner.snapshot().rows[0].state == "pending"
        modal.query_one("#hook-review-disable-0").focus()
        await pilot.press("enter")
        async with asyncio.timeout(5):
            while not modal.snapshot.ready or modal._busy:
                await pilot.pause(0.01)
        assert toml.loads(hook_file.read_text())["hooks"]["hook"][0]["enabled"] is False
        await pilot.press("escape")
        await pilot.pause()
        assert host.screen is console


async def test_dismissal_during_row_refresh_does_not_query_removed_modal(hook_file):
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(80, 24)) as pilot:
        console = host.screen
        await _wait_for_selector(console, pilot, "#console-control-hooks")
        console.query_one("#console-control-hooks").focus()
        await pilot.press("enter")
        async with asyncio.timeout(5):
            while not isinstance(host.screen, ConsoleHooksReviewModal):
                await pilot.pause(0.01)
        modal = host.screen
        await _wait_for_selector(modal, pilot, "#console-hooks-list")
        region = modal.query_one("#console-hooks-list")
        entered, release = asyncio.Event(), asyncio.Event()

        async def paused_recompose():
            entered.set()
            await release.wait()

        region.recompose = paused_recompose
        refresh = asyncio.create_task(modal._render_rows())
        await asyncio.wait_for(entered.wait(), 5)
        await pilot.press("escape")
        await pilot.pause()
        assert host.screen is console
        synced = []
        modal._sync_actions = lambda: synced.append(True)
        release.set()
        await asyncio.wait_for(refresh, 5)
        assert synced == []


@pytest.mark.parametrize("waiting", [False, True], ids=["idle", "send-waiting"])
@pytest.mark.parametrize("caller", ["worker", "plain-task"])
async def test_a_review_awaited_off_a_worker_task_is_logged(caller, waiting, hook_file):
    """TASK-33621.28 review: W003 cannot see ``request_hook_review``'s await
    (the modal settles its own answer), and the freeze it caused on the app
    pump logged nothing. A caller off a worker task is now an ERROR in the
    app log; a worker caller -- every caller today -- is not. Run under
    ``asyncio.eager_task_factory``, as Textual's ``run_async`` runs the real
    app (``run_test`` does not): there a worker's first step runs before
    ``Worker._task`` is set, and the live hfrf1 run logged a false ERROR.
    Both ``waiting`` values run, so the logged ``waiting_for_send`` must
    follow the caller's flag rather than a constant (PR #2945 review)."""
    from loguru import logger

    errors: list[str] = []
    sink = logger.add(
        lambda message: errors.append(message.record["message"]),
        level="ERROR",
        filter=lambda record: "TASK-33621.28" in record["message"],
    )
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    try:
        async with host.run_test(size=(120, 40)) as pilot:
            loop = asyncio.get_running_loop()
            previous = loop.get_task_factory()
            loop.set_task_factory(asyncio.eager_task_factory)
            try:
                console = host.screen
                owner = console._console_runtime().ensure_hook_permissions()
                snapshot = await asyncio.to_thread(owner.snapshot)
                review = console._hooks._review(snapshot, waiting, lambda: None)
                if caller == "worker":
                    worker = console.run_worker(review, group="test-hook-review")
                    pending = worker.wait()
                else:
                    pending = asyncio.ensure_future(review)
                async with asyncio.timeout(5):
                    while not isinstance(host.screen, ConsoleHooksReviewModal):
                        await pilot.pause(0.01)
                await _wait_for_selector(host.screen, pilot, "#console-hooks-review")
                await pilot.press("escape")
                result = await asyncio.wait_for(pending, 5)
                assert result.kind == "cancel" and host.screen is console
            finally:
                loop.set_task_factory(previous)
    finally:
        logger.remove(sink)
    assert len(errors) == (1 if caller == "plain-task" else 0), errors
    if errors:
        # Attributable without a traceback: which screen's caller blocked,
        # and whether a Send was waiting on the review.
        assert "screen=ChatScreen" in errors[0], errors
        assert f"waiting_for_send={waiting}" in errors[0], errors


async def test_hooks_button_resolves_current_controller_when_worker_starts(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from Tests.UI.test_console_controller_wiring import _unmounted_console
    from tldw_chatbook.UI.Workbench.workbench_widgets import WorkbenchActionRequested

    console = _unmounted_console()
    captured = []
    before = SimpleNamespace(review_current=AsyncMock())
    after = SimpleNamespace(review_current=AsyncMock())
    monkeypatch.setattr(console, "_hooks", before)
    monkeypatch.setattr(
        console, "run_worker", lambda work, **kwargs: captured.append((work, kwargs))
    )
    await console.on_console_workbench_action_requested(
        WorkbenchActionRequested("hooks")
    )
    assert len(captured) == 1
    work, options = captured[0]
    assert options == {"group": "console-hook-review", "exclusive": True}
    assert asyncio.iscoroutinefunction(work)
    monkeypatch.setattr(console, "_hooks", after)
    await work()
    before.review_current.assert_not_awaited()
    after.review_current.assert_awaited_once_with()


async def _open_hooks_review(host, pilot):
    console = host.screen
    await _wait_for_selector(console, pilot, "#console-control-hooks")
    await console._refresh_console_hooks()
    console.query_one("#console-control-hooks").focus()
    await pilot.press("enter")
    async with asyncio.timeout(10):
        while not isinstance(host.screen, ConsoleHooksReviewModal):
            await pilot.pause(0.01)
    modal = host.screen
    await _wait_for_selector(modal, pilot, "#console-hooks-notice")
    await pilot.pause()
    return modal


def _notice_text(modal):
    from textual.widgets import Static

    return str(modal.query_one("#console-hooks-notice", Static).content)


@pytest.mark.parametrize("supported", [False, True], ids=["no-groups", "groups"])
async def test_review_names_unsupported_platform_for_enabled_legacy_hooks(
    hook_file, monkeypatch, supported
):
    """TASK-43190: where legacy hooks are refused, the review says so.

    On a host without native process groups (Windows) the app refuses every
    legacy hook before launch. The review modal, where hooks are approved,
    names that refusal (``unsupported_platform``) instead of approving a hook
    the user would then never see run. At 80x24 the warning still leaves the
    modal's Close button on screen.
    """
    from tldw_chatbook.Agents import run_hooks

    monkeypatch.setattr(run_hooks, "native_hook_launch_supported", lambda: supported)
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(80, 24)) as pilot:
        modal = await _open_hooks_review(host, pilot)
        notice = _notice_text(modal)
        if supported:
            assert "unsupported_platform" not in notice
        else:
            assert notice.startswith(run_hooks.UNSUPPORTED_PLATFORM_NOTICE), notice
        assert (
            modal.query_one("#console-hooks-cancel").region.bottom
            <= modal.region.bottom
        )
        await pilot.press("escape")
        await pilot.pause()


async def test_unsupported_platform_notice_stays_for_approved_and_leaves_on_disable(
    hook_file, monkeypatch
):
    """An approved hook is refused too; once it is disabled the notice goes.

    The hook is disabled in the saved configuration and the review reopened,
    not through the modal's Disable button: that path fails on dev too
    (``test_all_hooks_exposes_current_revoke_and_disable_actions``,
    NoMatches for ``#console-hooks-allow-all``, Windows, 2026-11-29).
    """
    import toml

    from tldw_chatbook.Agents import run_hooks
    from tldw_chatbook.Agents.hook_permissions import HookPermissions

    monkeypatch.setattr(run_hooks, "native_hook_launch_supported", lambda: False)
    owner = HookPermissions()
    pending = owner.snapshot()
    owner.approve(pending, [pending.rows[0].entry.key])
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(80, 24)) as pilot:
        console = host.screen
        modal = await _open_hooks_review(host, pilot)
        assert modal.snapshot.rows[0].state == "approved"
        assert _notice_text(modal).startswith(run_hooks.UNSUPPORTED_PLATFORM_NOTICE)
        await pilot.press("escape")
        await pilot.pause()
        assert host.screen is console

        raw = toml.loads(hook_file.read_text())
        raw["hooks"]["hook"][0]["enabled"] = False
        hook_file.write_text(toml.dumps(raw))
        modal = await _open_hooks_review(host, pilot)
        assert modal.snapshot.rows[0].state == "disabled"
        assert "unsupported_platform" not in _notice_text(modal)
        await pilot.press("escape")
        await pilot.pause()


async def test_hook_rows_show_inline_metadata_and_waiting_labels(hook_file):
    """F-27: inline event/blocking/matcher/command summary, v2 human details,
    and explicit send-waiting button labels."""
    import sys

    import toml
    from textual.widgets import Button, Static

    raw = toml.loads(hook_file.read_text())
    raw["hooks"] = {
        "hook": [
            {
                "event": "PreToolUse",
                "matcher": "fs_*",
                "command": [sys.executable, "-c", "print('guard')"],
                "timeout_s": 5,
            }
        ],
        "handler": [
            {
                "id": "audit-v2",
                "event": "PostToolUse",
                "type": "command",
                "effects": [],
                "match": {"tool_id": ["fs_write"]},
                "argv": [sys.executable, "-c", "pass"],
                "timeout_seconds": 12,
            }
        ],
    }
    hook_file.write_text(toml.dumps(raw))

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen
        modal = await _open_hooks_review(host, pilot)
        assert str(modal.query_one("#console-hooks-allow-all", Button).label) == "Allow all"
        assert (
            str(modal.query_one("#console-hooks-settings", Button).label)
            == "Manage in Settings"
        )
        metas = [str(w.render()) for w in modal.query(".hook-review-meta").results(Static)]
        assert len(metas) == 2
        assert any(
            "PreToolUse" in m and "Fail-closed" in m and "fs_*" in m
            for m in metas
        ), metas
        assert any(
            "PostToolUse" in m and "Notify" in m and "tool_id=fs_write" in m
            for m in metas
        ), metas

        # Expand v2 handler details and verify structured human-readable lines.
        v2_index = next(
            i for i, row in enumerate(modal.snapshot.rows)
            if row.entry and row.entry.source == "handler"
        )
        await pilot.click(f"#hook-review-details-{v2_index}")
        await pilot.pause()
        detail = str(modal.query_one(".hook-review-detail", Static).render())
        assert "Handler ID: audit-v2" in detail
        assert "Event: PostToolUse" in detail
        assert "Blocking: Notify" in detail
        assert "Matcher: tool_id=fs_write" in detail
        assert "Timeout: 12s" in detail
        assert '"timeout_seconds"' not in detail

        await pilot.press("escape")
        await pilot.pause()
        assert host.screen is console

        # Re-open in waiting_for_send=True mode via the hooks review controller.
        owner = console._console_runtime().ensure_hook_permissions()
        snapshot = await asyncio.to_thread(owner.snapshot)
        review_worker = console.run_worker(
            console._hooks._review(snapshot, True, lambda: None),
            group="test-hook-review-waiting",
        )
        async with asyncio.timeout(5):
            while not isinstance(host.screen, ConsoleHooksReviewModal):
                await pilot.pause(0.01)
        waiting_modal = host.screen
        await _wait_for_selector(waiting_modal, pilot, "#console-hooks-allow-all", timeout=5)
        assert (
            str(waiting_modal.query_one("#console-hooks-allow-all", Button).label)
            == "Allow all & Send"
        )
        assert (
            str(waiting_modal.query_one("#console-hooks-settings", Button).label)
            == "Manage in Settings (keeps draft)"
        )
        await pilot.press("escape")
        result = await review_worker.wait()
        assert result.kind == "cancel" and host.screen is console


def test_format_hook_details_handles_mapping_proxy_env_and_nested_mcp_input():
    """Regression: v2 handlers store immutable MappingProxyType env/input values."""
    from types import MappingProxyType, SimpleNamespace

    from tldw_chatbook.Agents.hooks_v2.models import HookHandler
    from tldw_chatbook.Widgets.Console.console_hooks_review_modal import (
        _format_hook_details,
    )

    handler = HookHandler(
        id="mcp-audit-v2",
        event="PreToolUse",
        type="mcp",
        effects=frozenset({"deny"}),
        match=MappingProxyType({"tool_id": ("fs_write", "fs_edit")}),
        timeout_seconds=15.0,
        env=MappingProxyType(
            {
                "PLAIN_VAR": "ok",
                "SECRET_REF": MappingProxyType({"from_env": "AUDIT_TOKEN"}),
            }
        ),
        server="audit-server",
        tool="check_policy",
        input=MappingProxyType(
            {
                "nested": MappingProxyType(
                    {
                        "modes": ("strict", "log"),
                        "meta": MappingProxyType({"version": 2}),
                    }
                )
            }
        ),
    )
    entry = SimpleNamespace(source="handler", spec=handler)

    details = _format_hook_details(entry)

    assert "Handler ID: mcp-audit-v2" in details
    assert 'PLAIN_VAR = "ok"' in details
    assert 'SECRET_REF = {"from_env": "AUDIT_TOKEN"}' in details
    assert "MCP target: audit-server / check_policy" in details
    assert '"strict"' in details
    assert '"version": 2' in details
