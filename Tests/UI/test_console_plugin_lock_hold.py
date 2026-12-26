"""A Console reply never starts past locked plugins without asking (TASK-49360).

Plugin authority starts locked in every app run, because its passphrase is
never stored. Until it is unlocked no plugin skill, rule or required hook
reaches a send, and nothing said so. These tests use the real plugin service
over a really installed, trusted and enabled package, reopened as a restarted
app reopens it.
"""

from __future__ import annotations

import asyncio
import shutil
from types import SimpleNamespace

import pytest
from textual.widgets import Button, Input

from Tests.Plugins import platform_support
from Tests.Plugins.conftest import native_package as _native_package
from Tests.UI.test_console_hook_review_send_freeze import (
    _key,
    _pump_runs,
    _record_dispatch,
    _record_notices,
    _until,
)
from Tests.UI.test_console_workbench_contract import (
    ConsoleHarness,
    _configure_native_ready_console,
)
from Tests.UI.test_destination_shells import _build_test_app

native_package = _native_package

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.asyncio,
    platform_support.managed_runtime,
]

DRAFT = "check this change"
PASSPHRASE = "test passphrase"
QUESTION = "ConsolePluginsLockedDialog"


def _service(root):
    from tldw_chatbook.Plugins.authority_store import FilePluginMarkerStore
    from tldw_chatbook.Plugins.service import PluginService

    return PluginService(
        root / "plugin-profile",
        workspace_lookup=lambda _: SimpleNamespace(archived=False),
        marker_store_factory=lambda _: FilePluginMarkerStore(root / "marker"),
        accept_reduced_protection=True,
    )


@pytest.fixture
def restarted(tmp_path, native_package):
    """Install one plugin, then return factories for the services of later runs."""
    opened = []

    async def install(*, enabled="global", trust=True):
        first = _service(tmp_path)
        await first.bootstrap(PASSPHRASE)
        review = await first.review_install(
            native_package(), selection=("skill:review",), workspace_id=None
        )
        await first.commit(review, review.operation_id)
        if trust:
            trusted = await first.review_trust(review.installation_id)
            await first.commit(trusted, trusted.operation_id)
        if enabled:
            workspace = None if enabled == "global" else enabled
            active = await first.review_activation(
                review.installation_id, workspace_id=workspace, intent="enabled"
            )
            await first.commit(active, active.operation_id)
        await first.aclose()
        handle.installation_id = review.installation_id
        return reopen()

    def reopen():
        service = _service(tmp_path)
        opened.append(service)
        return service

    async def close():
        for service in opened:
            await service.aclose()

    handle = SimpleNamespace(install=install, reopen=reopen, close=close)
    return handle


def _app(service):
    app = _build_test_app()
    _configure_native_ready_console(app)
    app._plugin_service = service
    app._build_plugin_service = lambda: service
    return app


def _asked(host) -> bool:
    return type(host.screen).__name__ == QUESTION and host.screen.is_mounted


async def _press_send(host, pilot, text=DRAFT):
    composer = host.screen._console_composer_or_none()
    composer.load_draft(text)
    composer.focus()
    await pilot.pause()
    _key(host, "enter", "\r")
    return composer


async def _choose(host, button: str) -> None:
    host.screen.query_one(f"#{button}", Button).press()


def _record_received(monkeypatch) -> list[str]:
    """Record the received route's intake, the first step it takes with a send."""
    from tldw_chatbook.UI.Console_Modules import wiring

    calls: list[str] = []

    def receive(_screen, draft, _session_id, _stash, **_kwargs):
        calls.append(draft)
        return ""

    monkeypatch.setattr(wiring, "receive_console_visible_intent", receive)
    return calls


@pytest.mark.parametrize("route", ["ordinary", "received"])
async def test_send_waits_for_an_answer_on_both_routes(route, restarted, monkeypatch):
    """The first send stops before either route sees it; the answer releases it."""
    service = await restarted.install()
    host = ConsoleHarness(_app(service))
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            console = host.screen
            calls = (
                _record_received(monkeypatch)
                if route == "received"
                else _record_dispatch(console)
            )
            composer = await _press_send(host, pilot)
            assert await _until(lambda: _asked(host) or calls, 20)
            assert not calls, "the message went out past locked plugins"
            assert await _pump_runs(host) and await _pump_runs(console)
            assert composer.draft_text() == DRAFT
            # A key typed for the composer must not be able to pick an answer.
            assert getattr(host.focused, "id", None) == "confirmation-dialog"
            await _choose(host, "send-without-button")
            assert await _until(lambda: calls == [DRAFT], 10), calls
            # Once per app run: the next send is not asked about.
            assert await _until(lambda: host.screen is console, 5)
            await asyncio.sleep(0.2)
            await _press_send(host, pilot, "second")
            assert await _until(lambda: calls == [DRAFT, "second"], 10), calls
            assert host.screen is console
    finally:
        await restarted.close()


@pytest.mark.parametrize("answer", ["escape", "cancel-button"])
async def test_not_now_keeps_the_draft_and_asks_again(answer, restarted):
    service = await restarted.install()
    app = _app(service)
    host = ConsoleHarness(app)
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            console = host.screen
            calls, notices = _record_dispatch(console), _record_notices(app)
            composer = await _press_send(host, pilot)
            assert await _until(lambda: _asked(host), 20)
            if answer == "escape":
                _key(host, "escape")
            else:
                await _choose(host, answer)
            assert await _until(lambda: host.screen is console and notices, 10)
            assert composer.draft_text() == DRAFT and not calls
            assert "Not sent" in notices[-1]
            await asyncio.sleep(0.2)
            await _press_send(host, pilot)
            assert await _until(lambda: _asked(host), 20), "the hold was lost"
            assert not calls
            _key(host, "escape")
            assert await _until(lambda: host.screen is console, 10)
    finally:
        await restarted.close()


async def test_unlock_publishes_the_plugins_before_the_send_continues(restarted):
    service = await restarted.install()
    host = ConsoleHarness(_app(service))
    skills_at_dispatch = []
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            console = host.screen
            calls = _record_dispatch(console)
            record = console._prompt_queue.dispatch

            async def dispatch(draft, **kwargs):
                skills_at_dispatch.append(
                    len(service.capture_maximum(None)["available_skills"])
                )
                return await record(draft, **kwargs)

            console._prompt_queue.dispatch = dispatch
            await _press_send(host, pilot)
            assert await _until(lambda: _asked(host), 20)
            await _choose(host, "confirm-button")
            assert await _until(
                lambda: (
                    type(host.screen).__name__ == "PluginAuthorityDialog"
                    and host.screen.is_mounted
                ),
                10,
            )
            host.screen.query_one("#password-input", Input).value = PASSPHRASE
            host.screen.query_one("#submit-button", Button).press()
            assert await _until(lambda: calls == [DRAFT], 30), calls
            assert skills_at_dispatch == [1]
    finally:
        await restarted.close()


async def test_closing_the_unlock_dialog_sends_nothing(restarted):
    service = await restarted.install()
    host = ConsoleHarness(_app(service))
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            console = host.screen
            calls = _record_dispatch(console)
            composer = await _press_send(host, pilot)
            assert await _until(lambda: _asked(host), 20)
            await _choose(host, "confirm-button")
            assert await _until(
                lambda: (
                    type(host.screen).__name__ == "PluginAuthorityDialog"
                    and host.screen.is_mounted
                ),
                10,
            )
            _key(host, "escape")
            assert await _until(lambda: host.screen is console, 10)
            assert composer.draft_text() == DRAFT and not calls
    finally:
        await restarted.close()


@pytest.mark.parametrize(
    "case", ["none", "disabled", "untrusted", "other-workspace", "unlocked"]
)
async def test_a_send_that_loses_nothing_is_not_asked_about(case, restarted):
    """No plugin would have run here, or they already can: just send."""
    if case == "none":
        service = restarted.reopen()
    else:
        service = await restarted.install(
            enabled={"disabled": None, "other-workspace": "workspace-b"}.get(
                case, "global"
            )
            if case != "untrusted"
            else None,
            trust=case != "untrusted",
        )
    if case == "unlocked":
        await service.unlock(PASSPHRASE)
    host = ConsoleHarness(_app(service))
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            console = host.screen
            calls = _record_dispatch(console)
            await _press_send(host, pilot)
            assert await _until(lambda: calls or _asked(host), 20)
            assert calls == [DRAFT]
            if case != "unlocked":
                assert service._thread is None, "plugin storage was opened for nothing"
    finally:
        await restarted.close()


@pytest.mark.parametrize(
    ("runner", "method", "extra"),
    [
        ("_retry_console_message", "retry_message", ()),
        ("_continue_console_message", "continue_from_message", ()),
        ("_regenerate_console_message", "regenerate_message", ()),
        ("_edit_resend_console_message", "edit_and_resend_message", ("edited",)),
        ("_resend_console_turn", "resend_turn", ()),
    ],
)
async def test_message_actions_wait_too(runner, method, extra, restarted, monkeypatch):
    """The first reply of a run may be a Regenerate, not a composer send."""
    service = await restarted.install()
    host = ConsoleHarness(_app(service))
    try:
        async with host.run_test(size=(160, 45)):
            console = host.screen
            controller = console._ensure_console_chat_controller()
            calls, reopened = [], []

            async def run(*args, **_kwargs):
                calls.append(args)
                return SimpleNamespace(accepted=True, visible_copy="")

            async def reopen(**kwargs):
                reopened.append(kwargs)

            if method == "resend_turn":
                from tldw_chatbook.Chat import console_turn_resend

                async def resend(_controller, message_id, **_kwargs):
                    return await run(message_id)

                monkeypatch.setattr(console_turn_resend, method, resend)
            else:
                monkeypatch.setattr(controller, method, run)
            monkeypatch.setattr(
                console._message, "_open_console_message_edit_modal", reopen
            )
            start = getattr(console._message, runner)
            console.run_worker(start(controller, "m1", *extra))
            assert await _until(lambda: _asked(host) or calls, 20)
            assert not calls
            _key(host, "escape")
            assert await _until(lambda: host.screen is console, 10)
            await asyncio.sleep(0.2)
            assert not calls
            # Declining must not lose the text typed in the edit dialog.
            assert reopened == (
                [{"message_id": "m1", "content": "edited"}] if extra else []
            )
            console.run_worker(start(controller, "m1", *extra))
            assert await _until(lambda: _asked(host), 20)
            await _choose(host, "send-without-button")
            assert await _until(lambda: calls == [("m1", *extra)], 10), calls
    finally:
        await restarted.close()


async def test_recovery_retry_waits_and_releases_its_card(restarted, monkeypatch):
    """After a crash the first reply can be the recovery card's Retry."""
    service = await restarted.install()
    host = ConsoleHarness(_app(service))
    try:
        async with host.run_test(size=(160, 45)):
            console = host.screen
            controller = console._ensure_console_chat_controller()
            session = controller.store.active_session_id
            calls, released = [], []

            async def act(*_args, **_kwargs):
                calls.append(1)
                return SimpleNamespace(accepted=True, visible_copy="", queue_notice="")

            monkeypatch.setattr(controller, "retry_dispatch_recovery", act)
            monkeypatch.setattr(controller, "discard_dispatch_recovery", act)

            def press(action):
                console.run_worker(
                    console._prompt_queue.handle_primary_intent(
                        session,
                        action=action,
                        expected_revision=0,
                        on_recovery_complete=lambda: released.append(action),
                    )
                )

            press("retry_response")
            assert await _until(lambda: _asked(host) or calls, 20)
            assert not calls
            _key(host, "escape")
            assert await _until(lambda: released == ["retry_response"], 10)
            assert not calls
            press("discard")  # Starts no reply, so there is nothing to ask.
            assert await _until(lambda: len(calls) == 1, 10)
            assert not _asked(host)
    finally:
        await restarted.close()


async def test_plugins_that_unlocking_cannot_help_offer_the_plugins_screen(
    restarted, monkeypatch
):
    """Another running Chatbook owns the plugins: no unlock is offered."""
    service = await restarted.install()

    async def busy():
        return "plugin_owner_busy"

    monkeypatch.setattr(service, "authority_status", busy)
    host = ConsoleHarness(_app(service))
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            console = host.screen
            calls, opened = _record_dispatch(console), []
            monkeypatch.setattr(host, "post_message", _tap(host.post_message, opened))
            await _press_send(host, pilot)
            assert await _until(lambda: _asked(host), 20)
            button = host.screen.query_one("#confirm-button", Button)
            assert str(button.label) == "Open Plugins"
            button.press()
            assert await _until(lambda: opened == ["plugins"], 10), opened
            assert not calls
    finally:
        await restarted.close()


def _tap(post, opened):
    def record(message):
        if type(message).__name__ == "NavigateToScreen":
            opened.append(message.screen_name)
            return True
        return post(message)

    return record


async def test_a_buddy_reply_waits_too(restarted):
    """A Buddy reply starts a Console turn without passing the composer."""
    from tldw_chatbook.UI.Console_Modules.plugin_lock_hold import NOT_SENT_NOTICE
    from tldw_chatbook.UI.Navigation.buddy_conversation import (
        BuddyConversationCoordinator,
    )

    service = await restarted.install()
    host = ConsoleHarness(_app(service))
    try:
        async with host.run_test(size=(160, 45)):
            console = host.screen
            store = console._ensure_console_chat_store()
            session = next(
                s for s in store.sessions() if s.id == store.active_session_id
            )
            calls = []

            async def submit(text, **_kwargs):
                calls.append(text)
                return SimpleNamespace(accepted=True, visible_copy="")

            host._plugin_service = service
            host._build_plugin_service = lambda: service
            host.console_runtime = SimpleNamespace(
                chat_controller=SimpleNamespace(
                    store=store,
                    submit_draft=submit,
                    run_state_for=lambda _id: SimpleNamespace(is_send_allowed=True),
                )
            )
            buddy = BuddyConversationCoordinator(host)
            buddy.resolve = lambda *_args, **_kwargs: session
            buddy.drafts["pet"] = DRAFT
            host.run_worker(buddy._submit("pet", DRAFT))
            assert await _until(lambda: _asked(host) or calls, 20)
            assert not calls
            _key(host, "escape")
            assert await _until(lambda: buddy.notices.get("pet"), 10)
            assert buddy.notices["pet"] == NOT_SENT_NOTICE
            assert buddy.drafts["pet"] == DRAFT and not calls
    finally:
        await restarted.close()


async def test_queue_manager_and_feedback_wait_too(restarted, monkeypatch):
    """The queue manager calls these directly, not through the shelf's intent."""
    from tldw_chatbook.Chat.console_prompt_queue import PromptQueueMode
    from tldw_chatbook.UI.Console_Modules import sent_draft

    service = await restarted.install()
    app = _app(service)
    host = ConsoleHarness(app)
    try:
        async with host.run_test(size=(160, 45)):
            console = host.screen
            controller = console._ensure_console_chat_controller()
            session = controller.store.active_session_id
            queue, calls, kept = console._prompt_queue, [], []
            notices = _record_notices(app)

            async def act(*args, **_kwargs):
                calls.append(args)

            async def keep(_screen, text, _session_id):
                kept.append(text)

            monkeypatch.setattr(controller, "skip_and_resume_prompt_queue", act)
            monkeypatch.setattr(controller, "resume_prompt_queue", act)
            monkeypatch.setattr(
                queue,
                "snapshot",
                lambda _id: SimpleNamespace(mode=PromptQueueMode.PAUSED),
            )
            monkeypatch.setattr(queue, "dispatch", act)
            monkeypatch.setattr(sent_draft, "_keep_refused_text", keep)
            for start in (
                lambda: queue.recover(
                    session, action="resume-next", expected_revision=0
                ),
                lambda: queue.toggle_pause(session, expected_revision=0),
                lambda: sent_draft.dispatch_feedback(console, "feedback"),
            ):
                worker = console.run_worker(start())
                assert await _until(lambda: _asked(host) or calls, 20)
                assert not calls
                _key(host, "escape")
                assert await _until(lambda worker=worker: worker.is_finished, 10)
                await asyncio.sleep(0.2)
            assert kept == ["feedback"] and not calls
            # Only a refused message is told that its text was kept.
            assert [n.split(":")[0] for n in notices] == [
                "Not started",
                "Not started",
                "Not sent",
            ]
    finally:
        await restarted.close()


async def test_a_cold_start_reads_the_profile_before_any_service_exists(
    restarted, tmp_path
):
    """A real first send finds no plugin service built yet."""
    service = await restarted.install()
    app = _app(service)
    app._plugin_service = None
    host = ConsoleHarness(app)
    plugins = None
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            from tldw_chatbook.config import get_user_data_dir

            calls = _record_dispatch(host.screen)
            target = get_user_data_dir() / "plugins"
            assert not target.exists()
            plugins = target  # Shared by this process's tests: removed below.
            shutil.copytree(tmp_path / "plugin-profile" / "plugins", plugins)
            await _press_send(host, pilot)
            assert await _until(lambda: _asked(host) or calls, 20)
            assert not calls
            _key(host, "escape")
            assert await _until(lambda: not _asked(host), 10)
    finally:
        await restarted.close()
        if plugins is not None:
            shutil.rmtree(plugins)


@pytest.mark.parametrize(
    ("enabled", "disabled_in", "expected"),
    [
        ("workspace-b", None, {"workspace-b"}),
        ("global", "workspace-b", {"workspace-a"}),
    ],
)
async def test_the_workspace_decides_which_plugins_count(
    enabled, disabled_in, expected, restarted, tmp_path
):
    """One workspace's own choice wins over the default, both ways."""
    from tldw_chatbook.UI.Console_Modules.plugin_lock_hold import _enabled_plugins

    service = await restarted.install(enabled=enabled)
    if disabled_in:
        await service.unlock(PASSPHRASE)
        off = await service.review_activation(
            restarted.installation_id, workspace_id=disabled_in, intent="disabled"
        )
        await service.commit(off, off.operation_id)
    await restarted.close()
    root = tmp_path / "plugin-profile"
    asked = {w for w in ("workspace-a", "workspace-b") if _enabled_plugins(root, w)}
    assert asked == expected


def _own_plugins(host, app) -> None:
    """These dialogs ask ``screen.app``, which is the real app only outside tests."""
    host._plugin_service = app._plugin_service
    host._build_plugin_service = app._build_plugin_service


def _run_view(site, started, root, monkeypatch, app):
    """The real dialog for one way to start or resume a run, and that action."""
    from Tests.Agents.workflow_support import make_workflow_request
    from Tests.Chat.test_goal_conversation_provisioning import request as goal_request
    from Tests.UI.test_workflow_setup_worker import passive, status_screen
    from tldw_chatbook.Widgets.Console.console_goal_setup_modal import (
        ConsoleGoalSetupModal,
    )
    from tldw_chatbook.Widgets.Console.console_goal_status import ConsoleGoalStatus
    from tldw_chatbook.Widgets.Console.console_workflow_setup import (
        ConsoleWorkflowSetup,
    )
    from tldw_chatbook.Widgets.Console.console_workflow_status import (
        ConsoleWorkflowStatus,
    )

    async def start(*args, **_kwargs):
        started.append(args)
        return SimpleNamespace(control_revision=2)

    kind, _, action = site.partition(" ")
    if site == "goal start":
        view = ConsoleGoalSetupModal(goal_request(str(root)), start=start)
        return view, view.launch, "#goal-setup-error"
    if kind == "goal":
        goal = SimpleNamespace(
            id="g", revision=1, launch_id="l", request=goal_request(str(root))
        )
        view = ConsoleGoalStatus(
            SimpleNamespace(
                launch=start, resume=start, notify_goal_changed=lambda _id: None
            ),
            "g",
            review_changes=None,
            app_instance=app,
        )
        monkeypatch.setattr(ConsoleGoalStatus, "on_mount", lambda _self: None)
        return (
            view,
            lambda: view.resume_goal(goal, relaunch=action == "retry"),
            "#goal-error",
        )
    request = make_workflow_request(root)
    if site == "workflow plan":
        monkeypatch.setattr(ConsoleWorkflowSetup, "on_mount", lambda _self: None)
        view = passive(
            ConsoleWorkflowSetup,
            SimpleNamespace(start=start),
            "chat",
            ("openai", "test-model"),
            request.policy,
            (((request.binding, 0),), (), None),
        )

        def plan():
            view._submitted = request  # As the button does first.
            view.run_worker(view._submit(request, view._safe_mount_generation))

        return view, plan, "#workflow-notice"
    monkeypatch.setattr(ConsoleWorkflowStatus, "on_mount", lambda _self: None)
    snapshot = SimpleNamespace(control_revision=1, status="review", request=request)

    async def read(*_args, **_kwargs):
        return snapshot

    view = status_screen(
        SimpleNamespace(view=read, approve=start, revise=start, resume=start)
    )
    decision = SimpleNamespace(canonical_json=lambda: "{}")
    return (
        view,
        lambda: view.run_worker(view._act(action, snapshot, decision, "again")),
        "#workflow-notice",
    )


@pytest.mark.parametrize(
    "site",
    [
        "goal start",
        "goal resume",
        "goal retry",
        "workflow plan",
        "workflow approve",
        "workflow revise",
        "workflow resume",
    ],
)
async def test_a_goal_or_workflow_run_waits_too(site, restarted, monkeypatch, tmp_path):
    """Unattended runs are where a silently skipped required hook hurts most."""
    service = await restarted.install()
    app = _app(service)
    host = ConsoleHarness(app)
    try:
        async with host.run_test(size=(160, 45)):
            started = []
            root = tmp_path / "project"
            root.mkdir()
            _own_plugins(host, app)
            view, act, notice = _run_view(site, started, root, monkeypatch, app)
            await host.push_screen(view)
            act()
            assert await _until(lambda: _asked(host) or started, 20)
            assert not started, "the run started past locked plugins"
            _key(host, "escape")

            def said() -> str:
                return str(view.query_one(notice).render())

            assert await _until(
                lambda: host.screen is view and "Plugins screen" in said(), 10
            )
            assert not started
            await asyncio.sleep(0.2)
            act()
            assert await _until(lambda: _asked(host), 20)
            await _choose(host, "send-without-button")
            assert await _until(lambda: started, 10)
    finally:
        await restarted.close()


@pytest.mark.parametrize("case", ["owner-busy", "restore-review"])
async def test_a_setup_form_is_never_left_for_the_plugins_screen(
    case, restarted, monkeypatch, tmp_path
):
    """Switching screens closes the form, and what was typed in it."""
    service = await restarted.install()

    async def busy():
        return "plugin_owner_busy"

    async def refused(_passphrase):
        raise ValueError("plugin_restore_review_required")

    async def review(_passphrase):
        return SimpleNamespace(restored=True)

    if case == "owner-busy":
        monkeypatch.setattr(service, "authority_status", busy)
    else:
        monkeypatch.setattr(service, "unlock", refused)
        monkeypatch.setattr(service, "review_restored_authority", review)
    app = _app(service)
    host = ConsoleHarness(app)
    opened = []
    try:
        async with host.run_test(size=(160, 45)):
            monkeypatch.setattr(host, "post_message", _tap(host.post_message, opened))
            _own_plugins(host, app)
            view, act, _ = _run_view("goal start", [], tmp_path, monkeypatch, app)
            await host.push_screen(view)
            view.query_one("#goal-objective").load_text("typed here")
            act()
            assert await _until(lambda: _asked(host), 20)
            if case == "owner-busy":
                assert not host.screen.query("#confirm-button")
                assert "The Plugins screen says why" in host.screen.message
                _key(host, "escape")
            else:
                await _choose(host, "confirm-button")
                assert await _until(
                    lambda: (
                        type(host.screen).__name__ == "PluginAuthorityDialog"
                        and host.screen.is_mounted
                    ),
                    10,
                )
                host.screen.query_one("#password-input", Input).value = PASSPHRASE
                host.screen.query_one("#submit-button", Button).press()
            assert await _until(lambda: host.screen is view, 10)
            await asyncio.sleep(0.2)
            assert not opened
            assert view.query_one("#goal-objective").text == "typed here"
    finally:
        await restarted.close()


async def test_navigation_closing_the_question_is_not_a_not_now(restarted):
    """The caller must open nothing on a screen the user is leaving."""
    from tldw_chatbook.UI.Console_Modules.plugin_lock_hold import plugins_answered

    service = await restarted.install()
    app = _app(service)
    host = ConsoleHarness(app)
    try:
        async with host.run_test(size=(160, 45)):
            console, answers = host.screen, []
            session = console._ensure_console_chat_store().active_session_id

            async def ask():
                answers.append(await plugins_answered(console, session))

            console.run_worker(ask())
            assert await _until(lambda: _asked(host), 20)
            host.screen.dismiss(None)  # What navigation does to every open dialog.
            assert await _until(lambda: answers, 10)
            assert answers == [None]
    finally:
        await restarted.close()


async def test_a_question_that_breaks_never_sends_or_exits(restarted, monkeypatch):
    from tldw_chatbook.UI.Console_Modules import plugin_lock_hold

    service = await restarted.install()

    async def broken(*_args, **_kwargs):
        raise RuntimeError("no screen")

    monkeypatch.setattr(plugin_lock_hold, "_ask", broken)
    app = _app(service)
    host = ConsoleHarness(app)
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            calls, notices = _record_dispatch(host.screen), _record_notices(app)
            composer = await _press_send(host, pilot)
            assert await _until(lambda: notices or calls, 20)
            assert "Not sent" in notices[-1] and not calls
            assert composer.draft_text() == DRAFT
            assert not vars(app)["_console_plugin_hold_asking"]
    finally:
        await restarted.close()


async def test_an_edit_is_kept_as_the_draft_when_the_user_leaves_for_plugins(
    restarted, monkeypatch
):
    """A dialog reopened under a screen switch would lose the edited text."""
    service = await restarted.install()

    async def busy():
        return "plugin_owner_busy"

    monkeypatch.setattr(service, "authority_status", busy)
    host = ConsoleHarness(_app(service))
    try:
        async with host.run_test(size=(160, 45)):
            console, opened, reopened = host.screen, [], []
            controller = console._ensure_console_chat_controller()
            monkeypatch.setattr(host, "post_message", _tap(host.post_message, opened))

            async def reopen(**kwargs):
                reopened.append(kwargs)

            monkeypatch.setattr(
                console._message, "_open_console_message_edit_modal", reopen
            )
            console.run_worker(
                console._message._edit_resend_console_message(
                    controller, "m1", "edited"
                )
            )
            assert await _until(lambda: _asked(host), 20)
            await _choose(host, "confirm-button")
            composer = console._console_composer_or_none()
            assert await _until(lambda: composer.draft_text() == "edited", 10)
            assert opened == ["plugins"] and not reopened
    finally:
        await restarted.close()
