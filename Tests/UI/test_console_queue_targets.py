"""Choosing which agent gets a queued prompt (TASK-41286, ADR-137)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest
from textual.app import App
from textual.widgets import Button, OptionList, Static

from Tests.private_profile import private_profile_test
from Tests.UI.test_console_prompt_queue import (
    _FakeChatController,
    _activity,
    _calls,
    _RegionApp,
    _registry_with_chain,
    _ui_controller,
)
from Tests.UI.test_console_prompt_queue_modal import _open, _QueueFacade, _state_text
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_prompt_queue import (
    NAMED_QUEUE_REQUIRES_ACTIVE_QUEUE,
    PromptQueueMode,
    PromptQueuePauseReason,
)
from tldw_chatbook.Chat.console_queued_dispatch import REFUSAL_COPY
from tldw_chatbook.UI.Console_Modules.composer_run_controls import choose_draft_agent
from tldw_chatbook.UI.Console_Modules.prompt_queue import (
    ConsolePromptDispatchStatus,
    ConsolePromptQueueRegion,
    derive_prompt_queue_presentation,
)
from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleDraftStash
from tldw_chatbook.Widgets.Console.console_composer_menu_modal import (
    ACTION_QUEUE_AGENT,
    build_composer_menu_entries,
)
from tldw_chatbook.Widgets.Console.console_queue_agent_modal import (
    ConsoleQueueAgentModal,
)

pytestmark = pytest.mark.bootstrap_profile


class _TargetController(_FakeChatController):
    """The dispatcher's fake controller on a real store."""

    def __init__(self, *, accepted: bool) -> None:
        super().__init__(accepted=accepted)
        self.store = ConsoleChatStore()
        self.store.create_session(title="A", session_id="session-a")
        self.captured = []

    async def queue_prompt(self, session_id, *, _captured_inputs=None, **kwargs):
        self.captured.append(_captured_inputs)
        return await super().queue_prompt(session_id, **kwargs)

    def choose(self, definition_id="agent-1", name="Researcher") -> ConsoleDraftStash:
        self.store.set_session_draft("session-a", "task")
        self.store.set_session_queue_target("session-a", definition_id, name)
        return ConsoleDraftStash([], "task", False)

    @property
    def target(self):
        return self.store.session_input_snapshot("session-a").target_definition_id


@pytest.mark.asyncio
async def test_the_ordinary_send_route_also_carries_the_chosen_agent() -> None:
    fake = _TargetController(accepted=True)
    stash, calls = fake.choose(), _calls()

    outcome = await _ui_controller(fake, calls).dispatch(
        "task", session_id="session-a", stash=stash
    )

    assert outcome.status is ConsolePromptDispatchStatus.QUEUED
    (inputs,) = fake.captured
    assert inputs.target_definition_id == "agent-1"
    assert fake.target is None


@pytest.mark.asyncio
async def test_the_ordinary_send_route_never_gives_an_agents_prompt_to_main() -> None:
    fake = _TargetController(accepted=False)
    stash, calls = fake.choose(), _calls()

    outcome = await _ui_controller(fake, calls).dispatch(
        "task", session_id="session-a", stash=stash
    )

    assert outcome.status is ConsolePromptDispatchStatus.REFUSED
    assert calls["staged"] == []
    assert calls["notified"] == [(NAMED_QUEUE_REQUIRES_ACTIVE_QUEUE, "warning")]
    assert fake.target == "agent-1"
    assert fake.store.session_draft("session-a") == "task"


@pytest.mark.asyncio
async def test_text_that_is_not_the_draft_ignores_the_drafts_agent() -> None:
    """Review feedback is dispatched without a draft; the choice stays put."""
    fake = _TargetController(accepted=True)
    fake.choose()

    outcome = await _ui_controller(fake, _calls()).dispatch("feedback")

    assert outcome.status is ConsolePromptDispatchStatus.QUEUED
    assert fake.captured == [None]
    assert fake.target == "agent-1"


# --- what the strip above the composer says -------------------------------


def _queue(*texts: str, wait: str | None = None):
    registry = _registry_with_chain()
    for text in texts:
        registry.admit(
            "session-a",
            text=text,
            expected_revision=registry.snapshot("session-a").revision,
        )
    if wait is not None:
        registry.hold_for_capacity(
            "session-a",
            reason=wait,
            expected_revision=registry.snapshot("session-a").revision,
        )
    return registry.snapshot("session-a")


@pytest.mark.parametrize(
    ("wait", "label"),
    [
        ("fleet", "Waiting for a free agent"),
        ("runtime_child", "Waiting for a free agent"),
        ("primary", "Waiting for main-agent capacity"),
    ],
)
def test_the_strip_names_what_the_next_prompt_waits_for(wait, label) -> None:
    shown = derive_prompt_queue_presentation(
        _queue("a", wait=wait), _activity(count=1)
    )
    assert shown.state_label == label


@pytest.mark.parametrize(
    ("review", "label"),
    [
        ("unsaved", "Agent request not saved"),
        ("unconfirmed", "Agent start not confirmed"),
    ],
)
def test_an_unfinished_request_keeps_resume_and_manage_with_an_empty_queue(
    review, label
) -> None:
    empty = replace(
        _queue(),
        mode=PromptQueueMode.PAUSED,
        pause_reason=PromptQueuePauseReason.DISPATCH_REFUSED,
    )
    shown = derive_prompt_queue_presentation(empty, _activity(), agent_review=review)
    assert shown.shelf_visible
    assert shown.state_label == label
    assert (shown.pause_label, shown.pause_enabled) == ("Resume", True)
    assert shown.manage_enabled


async def _shelf_text(app, pilot, presentation) -> tuple[str, str, list[str]]:
    region = app.query_one(ConsolePromptQueueRegion)
    region.sync_presentation("session-a", presentation)
    await pilot.pause()
    return (
        str(region.query_one("#console-prompt-queue-summary", Static).content),
        str(region.query_one("#console-prompt-queue-preview", Static).content),
        [button.label.plain for button in region.query(Button)],
    )


@pytest.mark.asyncio
async def test_the_strip_shows_the_chosen_agent_only_when_there_is_one() -> None:
    app = _RegionApp()
    async with app.run_test(size=(160, 10)) as pilot:
        live = _activity(accepted=True)
        plain = derive_prompt_queue_presentation(_queue(), live)
        assert not plain.shelf_visible

        chosen = derive_prompt_queue_presentation(
            _queue(), live, next_agent="Bug [b]hunter"
        )
        assert chosen.shelf_visible
        summary, _preview, buttons = await _shelf_text(app, pilot, chosen)
        assert summary == "Next prompt goes to Bug [b]hunter"
        assert buttons == ["Change", "Use Main"]

        idle = derive_prompt_queue_presentation(
            _registry_with_chain().snapshot("other"), _activity(), next_agent="Scout"
        )
        summary, _preview, buttons = await _shelf_text(app, pilot, idle)
        assert summary == "Scout takes prompts only during a reply"
        assert buttons == ["Change", "Use Main"]

        # Regenerate, Continue and agent-result replies open no queue.
        closed = derive_prompt_queue_presentation(
            _registry_with_chain().snapshot("other"),
            _activity(occupies=True),
            next_agent="Scout",
        )
        summary, _preview, _buttons = await _shelf_text(app, pilot, closed)
        assert summary == "Scout can't be queued during this reply"

        queued = derive_prompt_queue_presentation(
            _queue("later"), live, next_agent="Scout", results_held=True
        )
        summary, preview, buttons = await _shelf_text(app, pilot, queued)
        assert summary == "To Scout · Queue 1/10 · Draining"
        assert "Results ready; queued prompts have priority" in preview
        assert buttons == ["Manage", "Pause"]


@pytest.mark.asyncio
async def test_change_and_use_main_name_the_drafts_chat() -> None:
    pressed = []
    app = _RegionApp()
    async with app.run_test(size=(160, 10)) as pilot:
        region = app.query_one(ConsolePromptQueueRegion)
        region._on_primary_requested = lambda *args: pressed.append(args)
        shown = derive_prompt_queue_presentation(
            _queue(), _activity(accepted=True), next_agent="Scout"
        )
        await _shelf_text(app, pilot, shown)
        await pilot.click("#console-prompt-queue-manage")
        await pilot.click("#console-prompt-queue-pause")
        assert [(item[0], item[2]) for item in pressed] == [
            ("session-a", "draft-agent:change"),
            ("session-a", "draft-agent:main"),
        ]


def _refuse(registry, session_id):
    assert registry.pause(
        session_id,
        reason=PromptQueuePauseReason.DISPATCH_REFUSED,
        expected_revision=registry.snapshot(session_id).revision,
    ).applied


def test_the_strip_says_why_an_agent_could_not_start() -> None:
    fake = _TargetController(accepted=True)
    registry = fake.prompt_queue_registry
    registry.admit(
        "session-a",
        text="task",
        expected_revision=registry.snapshot("session-a").revision,
    )
    _refuse(registry, "session-a")
    fake.prompt_queue_coordinator.has_delegations = True
    fake.prompt_queue_coordinator.delegations = SimpleNamespace(
        review_kind=lambda _session_id: None, refusal=lambda _session_id: "no room"
    )
    ui = _ui_controller(fake, _calls())
    assert ui.presentation_for("session-a").state_label == "Start refused: no room"
    fake.prompt_queue_coordinator.delegations.refusal = lambda _session_id: ""
    assert ui.presentation_for("session-a").state_label == "Start refused"


@pytest.mark.asyncio
async def test_use_main_clears_the_choice_and_returns_to_the_composer() -> None:
    fake, calls = _TargetController(accepted=True), _calls()
    fake.choose()
    ui = _ui_controller(fake, calls)
    assert ui.draft_agent("session-a") == "Researcher"
    await ui.handle_primary_intent("session-a", action="draft-agent:main", expected_revision=0)
    assert (fake.target, ui.draft_agent("session-a")) == (None, "")
    assert calls["sync"] and calls["focused"]
    # The chat may close between the press and this.
    await ui.handle_primary_intent("closed", action="draft-agent:main", expected_revision=0)


# --- the agent list -------------------------------------------------------


_AGENTS = (("agent-1", "Researcher"), ("agent-2", "Bug [b]hunter"))


async def _pick(*keys: str, click: tuple[int, int] | None = None, current=None):
    picked = []
    app = App()
    async with app.run_test(size=(100, 30)) as pilot:
        app.push_screen(
            ConsoleQueueAgentModal(_AGENTS, current=current), picked.append
        )
        await pilot.pause()
        options = app.screen.query_one(OptionList)
        shown = [str(option.prompt) for option in options.options]
        assert options.has_focus
        if click is not None:
            await pilot.click(OptionList, offset=click)
        await pilot.press(*keys)
        await pilot.pause()
    return shown, picked


@pytest.mark.asyncio
async def test_the_agent_list_works_by_keyboard_and_mouse() -> None:
    shown, picked = await _pick("down", "down", "enter")
    assert shown == ["Main agent", "Researcher", "Bug [b]hunter"]
    assert picked == [("agent-2", "Bug [b]hunter")]
    assert (await _pick("enter"))[1] == [(None, "Main agent")]
    # It opens on the current choice.
    assert (await _pick("enter", current="agent-1"))[1] == [("agent-1", "Researcher")]
    assert (await _pick("escape"))[1] == [None]


@pytest.mark.asyncio
async def test_without_agents_the_list_says_where_to_add_one() -> None:
    app = App()
    async with app.run_test(size=(100, 30)) as pilot:
        app.push_screen(ConsoleQueueAgentModal((), current=None))
        await pilot.pause()
        text = " ".join(str(item.content) for item in app.screen.query(Static))
        assert "Settings" in text


def _picker_screen(fake, agents):
    seen = SimpleNamespace(pushed=[], notified=[], focused=[])

    async def sync_ui():
        pass

    def run_worker(work, **_kwargs):
        work.close()

    return SimpleNamespace(
        seen=seen,
        _ensure_console_chat_store=lambda: fake.store,
        _prompt_queue=SimpleNamespace(agents=agents, _sync_ui=sync_ui),
        _console_may_open_dialog=lambda: True,
        _focus_console_composer_if_needed=lambda **_k: seen.focused.append(True),
        run_worker=run_worker,
        app=SimpleNamespace(push_screen=lambda *args: seen.pushed.append(args)),
        app_instance=SimpleNamespace(
            notify=lambda text, **_k: seen.notified.append(text)
        ),
    )


@pytest.mark.asyncio
async def test_a_choice_made_after_a_chat_switch_belongs_to_the_first_chat() -> None:
    fake = _TargetController(accepted=True)

    async def agents():
        return _AGENTS

    screen = _picker_screen(fake, agents)
    await choose_draft_agent(screen, "session-a")
    [(_modal, apply)] = screen.seen.pushed
    fake.store.create_session(title="B", session_id="session-b")
    apply(("agent-2", "Hunter"))
    assert fake.target == "agent-2"
    other = fake.store.session_input_snapshot("session-b")
    assert other.target_definition_id is None

    # Closing the chat under the list drops the choice, not the app.
    fake.store.close_session("session-a")
    apply(("agent-1", "Researcher"))


@pytest.mark.asyncio
async def test_the_list_does_not_open_over_another_chat() -> None:
    fake = _TargetController(accepted=True)

    async def agents():
        fake.store.create_session(title="B", session_id="session-b")
        return _AGENTS

    screen = _picker_screen(fake, agents)
    await choose_draft_agent(screen, "session-a")
    assert screen.seen.pushed == [] == screen.seen.notified


@pytest.mark.asyncio
async def test_a_missing_agent_is_not_quietly_replaced_by_main() -> None:
    chosen, app = [], App()
    async with app.run_test(size=(100, 30)) as pilot:
        app.push_screen(
            ConsoleQueueAgentModal(_AGENTS, current="deleted"), chosen.append
        )
        await pilot.pause()
        options = app.screen.query_one(OptionList)
        hint = str(app.screen.query_one(".console-queue-agent-hint", Static).content)
        assert options.has_focus and options.highlighted is None
        assert hint.startswith("The chosen agent is turned off or deleted.")
        await pilot.press("enter")
        await pilot.pause()
        assert chosen == []
        await pilot.press("down", "enter")
        await pilot.pause()
    assert chosen == [(None, "Main agent")]


@pytest.mark.asyncio
async def test_without_an_agent_runtime_the_list_is_unreadable_not_empty() -> None:
    with pytest.raises(RuntimeError):
        await _ui_controller(_TargetController(accepted=True), _calls()).agents()


@pytest.mark.asyncio
async def test_quit_can_wait_for_an_agent_list_nobody_waits_for_any_more() -> None:
    """The read must end before quit retires the database it reads."""
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    reading, release, ended = Event(), Event(), Event()

    def list_agent_definitions(*, enabled_only):
        reading.set()
        release.wait(10)
        ended.set()
        return []

    fake = _TargetController(accepted=True)
    fake._maintenance_background = set()
    for name in ("_retain_maintenance_task", "_maintenance_task_finished"):
        setattr(fake, name, getattr(ConsoleChatController, name).__get__(fake))
    fake._agent_bridge = SimpleNamespace(
        _db=SimpleNamespace(list_agent_definitions=list_agent_definitions)
    )
    opening = asyncio.ensure_future(_ui_controller(fake, _calls()).agents())
    assert await asyncio.to_thread(reading.wait, 10)
    opening.cancel()
    await asyncio.gather(opening, return_exceptions=True)
    retained = tuple(fake._maintenance_background)
    release.set()
    await asyncio.gather(*retained)
    assert retained and ended.is_set()


@pytest.mark.asyncio
async def test_the_agent_list_is_not_read_once_the_console_has_shut_down() -> None:
    fake, reads = _TargetController(accepted=True), []
    fake._disposed = True
    fake._agent_bridge = SimpleNamespace(
        _db=SimpleNamespace(list_agent_definitions=lambda **_: reads.append(1) or [])
    )
    fake._retain_maintenance_task = asyncio.ensure_future
    with pytest.raises(RuntimeError):
        await _ui_controller(fake, _calls()).agents()
    assert reads == []


@pytest.mark.asyncio
async def test_an_unreadable_agent_list_keeps_the_choice_and_says_so() -> None:
    fake = _TargetController(accepted=True)
    fake.choose()

    async def agents():
        raise OSError("disk")

    screen = _picker_screen(fake, agents)
    await choose_draft_agent(screen, "session-a")
    assert screen.seen.pushed == []
    assert screen.seen.notified == ["Agents could not be read."]
    assert fake.target == "agent-1"


# --- the queue manager ----------------------------------------------------


class _AgentFacade(_QueueFacade):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.review = None
        self.held = False

    async def agents(self):
        return _AGENTS

    def agent_review(self, _session_id):
        return self.review

    def results_held(self, _session_id):
        return self.held

    def set_target(self, session_id, entry_id, **kwargs):
        return self.registry.set_target(session_id, entry_id=entry_id, **kwargs)


def _hint(modal) -> str:
    hint = modal.query_one("#console-prompt-queue-manager-agents", Static)
    return str(hint.content) if hint.display else ""


def _phases(modal) -> list[str]:
    return [
        str(item.content) for item in modal.query(".console-prompt-queue-entry-phase")
    ]


@pytest.mark.asyncio
async def test_the_manager_changes_a_waiting_prompts_agent_and_warns_about_order() -> None:
    facade, app = _AgentFacade(), App()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot, facade)
        assert _phases(modal) == ["Main agent · Waiting"] * 2
        assert _hint(modal) == ""

        await pilot.press("j", "a")
        await pilot.pause(0.2)
        assert isinstance(app.screen, ConsoleQueueAgentModal)
        await pilot.press("down", "enter")
        await pilot.pause(0.2)

        first, second = facade.registry.snapshot("pinned-session").entries
        assert first.target_definition_id is None
        assert (second.target_definition_id, second.target_display_name) == (
            "agent-1",
            "Researcher",
        )
        assert _phases(modal) == ["Main agent · Waiting", "Researcher · Waiting"]
        assert _hint(modal) == (
            "Background tasks may still be running when the next prompt starts."
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_an_agent_list_arriving_after_the_manager_closed_opens_nothing(
    fails,
) -> None:
    facade, app = _AgentFacade(), App()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot, facade)
        [entry, *_rest] = facade.registry.snapshot("pinned-session").entries

        async def agents():
            modal.dismiss(None)
            await pilot.pause()
            if fails:
                raise OSError("disk")
            return _AGENTS

        facade.agents = agents
        await modal._choose_agent(entry.entry_id)
        assert not modal.is_attached
        assert not isinstance(app.screen, ConsoleQueueAgentModal)


@pytest.mark.asyncio
async def test_the_manager_offers_no_agent_for_an_automatic_prompt() -> None:
    facade, app = _AgentFacade(), App()
    snapshot = facade.registry.snapshot("pinned-session")
    facade.snapshot = lambda _session_id: replace(
        snapshot,
        entries=tuple(replace(item, can_edit_target=False) for item in snapshot.entries),
    )
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot, facade)
        button = modal.query_one("#console-prompt-queue-agent", Button)
        assert button.disabled
        assert button.tooltip == "Automatic prompts always go to Main."
        await pilot.press("a")
        await pilot.pause(0.2)
        assert app.screen is modal


@pytest.mark.asyncio
async def test_the_manager_settles_an_unsaved_request_with_nothing_queued() -> None:
    facade, app = _AgentFacade(), App()
    registry = facade.registry
    registry.clear_waiting(
        "pinned-session", expected_revision=registry.snapshot("pinned-session").revision
    )
    registry.hold_for_review(
        "pinned-session", expected_revision=registry.snapshot("pinned-session").revision
    )
    facade.review, facade.held = "unsaved", True
    resumed, cleared = [], []

    async def toggle(session_id, *, expected_revision):
        resumed.append(session_id)
        return registry.end_review(session_id, expected_revision=expected_revision)

    def clear(session_id, *, expected_revision):
        cleared.append(session_id)
        facade.review = None
        return registry.end_review(session_id, expected_revision=expected_revision)

    facade.toggle_pause, facade.clear_waiting = toggle, clear
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot, facade)
        assert _state_text(modal) == "Queue 0/10 · Agent request not saved"
        assert "Results ready; queued prompts have priority" not in _hint(modal)
        resume = modal.query_one("#console-prompt-queue-toggle-pause", Button)
        clear_button = modal.query_one("#console-prompt-queue-clear", Button)
        assert (resume.display, str(resume.label)) == (True, "Resume")
        assert not clear_button.disabled

        await pilot.click("#console-prompt-queue-clear")
        await pilot.pause(0.2)
        assert "keeps running" in " ".join(
            str(item.content) for item in app.screen.query(Static)
        )
        await pilot.click("#confirm-button")
        await pilot.pause(0.2)
        assert (cleared, resumed) == (["pinned-session"], [])


@pytest.mark.asyncio
async def test_the_manager_says_why_an_agent_could_not_start() -> None:
    facade, app = _AgentFacade(), App()
    _refuse(facade.registry, "pinned-session")
    facade.refusal = lambda _session_id: "that agent is turned off or deleted"
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot, facade)
        assert _state_text(modal).endswith(
            "Paused · Start refused: that agent is turned off or deleted"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (160, 45)])
async def test_the_manager_shows_all_of_the_longest_reason(size) -> None:
    facade, app = _AgentFacade(), App()
    _refuse(facade.registry, "pinned-session")
    longest = max(REFUSAL_COPY.values(), key=len)
    facade.refusal = lambda _session_id: longest
    facade.held = True
    async with app.run_test(size=size) as pilot:
        modal = await _open(app, pilot, facade)
        painted = " ".join(
            "".join(segment.text for segment in strip).strip(" │")
            for strip in app.screen._compositor.render_strips()
        )
        assert longest in " ".join(painted.split())
        await pilot.press("e")
        await pilot.pause()
        dialog = modal.query_one("#console-prompt-queue-dialog").content_region
        for button in modal.query(Button):
            if button.display and button.region.height:
                assert dialog.contains_region(button.region), button.id


@pytest.mark.asyncio
async def test_an_unconfirmed_start_is_settled_by_resume_only() -> None:
    facade, app = _AgentFacade(), App()
    registry = facade.registry
    registry.clear_waiting(
        "pinned-session", expected_revision=registry.snapshot("pinned-session").revision
    )
    registry.hold_for_review(
        "pinned-session", expected_revision=registry.snapshot("pinned-session").revision
    )
    facade.review = "unconfirmed"
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot, facade)
        assert modal.query_one("#console-prompt-queue-toggle-pause", Button).display
        assert modal.query_one("#console-prompt-queue-clear", Button).disabled


# --- the composer menu ----------------------------------------------------


def test_the_composer_menu_offers_an_agent_only_while_there_is_a_queue() -> None:
    def entry(**kwargs):
        rows = build_composer_menu_entries(**kwargs)
        return next((r for r in rows if r.action_id == ACTION_QUEUE_AGENT), None)

    assert entry() is None
    assert entry(queue_open=True).label == "Agent for next prompt: Main…"
    # A choice left over from a finished queue can still be changed.
    chosen = entry(queue_agent="Researcher")
    assert chosen.enabled
    assert chosen.label == "Agent for next prompt: Researcher…"


@pytest.mark.asyncio
@private_profile_test
async def test_send_says_why_it_waits_for_the_chosen_agent(request) -> None:
    """The button itself: an enabled Send shows its own tooltip or a price."""
    from Tests.UI.test_console_dictation import _mounted_console, _ready_host
    from Tests.UI.test_console_mcp_approval import _wait_for_production_console_ready

    _app, host = _ready_host()
    async with host.run_test(size=(120, 30)) as pilot:
        console = await _mounted_console(host, pilot)
        await _wait_for_production_console_ready(host, pilot)
        store = console._ensure_console_chat_controller().store
        composer = console.query_one("#console-native-composer")
        composer.load_draft("task")
        send = composer.query_one("#console-send-message", Button)
        for agent, waits in ((("agent-1", "Scout"), True), ((None, ""), False)):
            store.set_session_queue_target(store.active_session_id, *agent)
            await console._sync_native_console_chat_ui()
            await pilot.pause()
            assert ("only during a reply" in str(send.tooltip)) is waits
            if waits:  # Whole in the strip beside the draft, not cut off.
                assert len(str(send.tooltip)) + 2 <= composer.SEND_REASON_MAX_WIDTH


def test_the_composer_says_why_an_agents_prompt_was_refused() -> None:
    from tldw_chatbook.Chat.console_received_dispatch import intake_refusal_copy

    refusal = RuntimeError(NAMED_QUEUE_REQUIRES_ACTIVE_QUEUE)
    assert intake_refusal_copy(refusal) == NAMED_QUEUE_REQUIRES_ACTIVE_QUEUE
    assert intake_refusal_copy(RuntimeError("other")) != "other"
