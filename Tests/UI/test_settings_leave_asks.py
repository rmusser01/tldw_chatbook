"""Leaving Settings asks before it drops an edit no draft holds (TASK-43118).

Five edits live only in the pane that shows them: the Dreams fields until
Enter or Add, an agent definition, routing or review team until Save, the
workspace card's fields until applied, Exchange capture's choices until Apply,
and a colour the Theme editor refuses. Drafts are kept when you leave a
category or Settings; these were dropped without a word, though the backup's
unsaved-work check (TASK-41049) counts them. The owner decided (2026-11-30)
that quitting and a category switch ask first. A screen switch drops them too
(measured), so it asks as well. A persona or Tool Profile picked for a
workspace is kept across categories on the screen, and dropped with it.

The guard reads them through the backup check's own pane check, so the two
cannot disagree: an edit typed back, saved or never made is not asked about,
and neither is a filter or search box.
"""

from __future__ import annotations

import pytest
from textual.widgets import Button, Checkbox, Input, TextArea

from Tests.private_profile import private_profile_test
from Tests.UI.test_destination_shells import _wait_for_selector
from Tests.UI.test_settings_category_sweep import _wait_for
from Tests.UI.test_settings_theme_picker_screen import (
    _highlight,
    _host,
    _real_app_on,
    _saved_theme,
)
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

_QUIT_TITLE = "Quit and discard unsaved Settings changes?"
#: How long a save may take to read clean. Agents' Save runs in the panel's
#: button handler, which ``_settle`` does not wait for; under ``-n 4`` load it
#: took over 10 s once (review r1 M-4).
_SAVED_WITHIN = 30.0


@pytest.fixture(autouse=True)
def _agents_store(monkeypatch, tmp_path):
    """Agents shows its forms only with a file-backed runs store; the
    harness app's ChaChaNotes is in memory, which means none."""
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
    from tldw_chatbook.Widgets import settings_agents_panel

    monkeypatch.setattr(
        settings_agents_panel,
        "_derive_runs_db",
        lambda _app: AgentRunsDB(tmp_path / "agent_runs.db", reconcile_on_init=False),
    )


async def _settle(pilot) -> None:
    from textual.worker import WorkerCancelled

    try:
        await pilot.app.workers.wait_for_complete()
    except WorkerCancelled:
        pass
    await pilot.pause()


async def _open(pilot, category: str, *, press: bool = False) -> None:
    """Open ``category``; ``press`` presses its rail row, as a click does."""
    screen = pilot.app.screen
    if press:
        screen.query_one(f"#settings-category-{category}", Button).press()
    else:
        screen._select_category(category)
    assert await _wait_for(
        pilot,
        lambda: screen.active_category == category
        and not screen._category_pane_swap_pending,
    ), category
    await _settle(pilot)


def _answer(screen):
    try:
        return screen.has_unsaved_editor_state()
    except Exception as error:  # noqa: BLE001 - the probe reads any raise as unknown
        return error


# --- The five edits. Each makes its edit and returns (still there?, undo). ---


async def _edit_dreams(host, pilot, edit=True):
    await _open(pilot, "dreams")
    field = host.screen.query_one("#settings-dreams-model", Input)
    shown = field.value
    if edit:
        field.value = "typed-model"
    return (lambda: field.is_attached and field.value == "typed-model"), (
        lambda: setattr(field, "value", shown)
    )


async def _edit_agents(host, pilot, edit=True):
    await _open(pilot, "agents")
    screen = host.screen
    assert await _wait_for(pilot, lambda: _answer(screen) is False)  # forms loaded
    field = screen.query_one("#agents-name-input", Input)
    shown = field.value
    if edit:
        field.value = "reader"
    return (lambda: field.is_attached and field.value == "reader"), (
        lambda: setattr(field, "value", shown)
    )


async def _edit_workspaces(host, pilot, edit=True):
    screen = host.screen
    registry = screen.app_instance.workspace_registry_service
    if registry.get_workspace("leave-ws") is None:
        registry.create_workspace(workspace_id="leave-ws", name="Leave WS")
    await _open(pilot, "workspaces")
    screen.query_one("#settings-workspace-row-leave-ws", Button).press()
    await _wait_for_selector(screen, pilot, "#settings-workspace-rename-input")
    await _settle(pilot)
    field = screen.query_one("#settings-workspace-rename-input", Input)
    shown = field.value
    if edit:
        field.value = "Renamed WS"
    return (lambda: field.is_attached and field.value == "Renamed WS"), (
        lambda: setattr(field, "value", shown)
    )


async def _edit_capture(host, pilot, edit=True):
    await _open(pilot, "console-behavior")
    box = host.screen.query_one("#settings-console-trace-pii-redaction", Checkbox)
    shown = box.value
    if edit:
        box.value = not shown
    return (lambda: box.is_attached and box.value is not shown), (
        lambda: setattr(box, "value", shown)
    )


async def _edit_theme(host, pilot, edit=True):
    await _highlight(host, pilot, "mine")
    await pilot.press("e")  # a saved theme, opened unmodified
    await pilot.pause(0.2)
    editor = host.screen.query_one("#settings-theme-editor")
    assert editor.is_modified is False
    field = host.screen.query_one("#settings-theme-color-primary", Input)
    shown = field.value
    if edit:
        field.value = "#zzz"  # refused: the palette keeps its colour
    return (lambda: field.is_attached and field.value == "#zzz"), (
        lambda: setattr(field, "value", shown)
    )


#: edit -> (make it, the category's rail title, words naming what is lost)
EDITS = {
    "dreams": (_edit_dreams, "Dreams", "not saved with Enter"),
    "agents": (_edit_agents, "Agents", "agent definition"),
    "workspaces": (_edit_workspaces, "Workspaces", "not applied"),
    "capture": (_edit_capture, "Console Behavior", "Exchange capture"),
    "theme": (_edit_theme, "Theme", "primary"),
}


def _prompts(host) -> list:
    return [
        screen
        for screen in host.screen_stack
        if isinstance(screen, (ConfirmationDialog, ThemeLeaveModal))
    ]


async def _the_prompt(host, pilot, edit: str):
    """The one leave prompt that is open, checked for what it says."""
    _make, title, lost = EDITS[edit]
    assert await _wait_for(pilot, lambda: bool(_prompts(host)), timeout=3.0), (
        f"{edit}: left without asking"
    )
    # Pushed is not composed: wait for its focus to land.
    assert await _wait_for(pilot, lambda: _prompts(host)[-1].focused is not None)
    [prompt] = _prompts(host)
    assert prompt is host.screen
    if edit == "theme":
        assert isinstance(prompt, ThemeLeaveModal)
        words = " ".join(str(s.content) for s in prompt.query("Static"))
        assert lost in words, words
        # Save cannot keep a refused colour, so it is not offered.
        assert not prompt.query("#settings-theme-leave-save")
        assert prompt.focused is prompt.query_one("#settings-theme-leave-stay")
    else:
        assert isinstance(prompt, ConfirmationDialog)
        assert title in prompt.message and lost in prompt.message, prompt.message
        assert prompt.focused is prompt.query_one("#cancel-button")  # Stay
    return prompt


def _discard_button(edit: str) -> str:
    return "#settings-theme-leave-discard" if edit == "theme" else "#confirm-button"


async def _finishes(pilot, worker) -> None:
    """``worker`` ends within the wait's bound (never the pytest timeout)."""
    assert await _wait_for(pilot, lambda: worker.is_finished), worker


async def _ends_without_asking(host, pilot, worker) -> None:
    """``worker`` (a quit or a navigation) ends and opens no prompt.

    Bounded: a prompt nobody answers would otherwise hold the worker until
    the pytest timeout, with no word of what was asked.
    """
    assert await _wait_for(pilot, lambda: worker.is_finished or bool(_prompts(host)))
    assert _prompts(host) == [], [
        getattr(prompt, "message", type(prompt).__name__) for prompt in _prompts(host)
    ]


class _Quit:
    """The app's real quit flow on the harness, stopped right after Settings."""

    def __init__(self, host, screen, monkeypatch):
        self.tldw, _switched = _real_app_on(host, screen, monkeypatch)
        self.host = host
        self.passed: list[bool] = []

        async def next_quit_step():
            self.passed.append(True)
            return False  # stop the real flow right after the screens' answer

        monkeypatch.setattr(self.tldw, "_confirm_console_runtime_quit", next_quit_step)

    def start(self):
        self.tldw._quit_in_progress = True
        return self.host.run_worker(self.tldw._confirm_and_quit(), exit_on_error=False)


async def _navigate(host, screen, monkeypatch):
    """The app's real screen navigation; ``switched`` records the switch."""
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    tldw, switched = _real_app_on(host, screen, monkeypatch)
    worker = host.run_worker(
        tldw.handle_screen_navigation(NavigateToScreen("console")),
        exit_on_error=False,
    )
    return worker, switched


@pytest.mark.asyncio
@pytest.mark.parametrize("leave", ["category", "quit", "screen"])
@pytest.mark.parametrize("edit", list(EDITS))
@private_profile_test
async def test_leaving_asks_before_it_drops_an_edit(request, monkeypatch, edit, leave):
    """Stay (Escape) keeps the edit where it was; Discard (a click) leaves."""
    host = _host()
    _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        make, _title, _lost = EDITS[edit]
        still_there, _undo = await make(host, pilot)
        await pilot.pause()
        category = screen.active_category
        quit_flow = _Quit(host, screen, monkeypatch) if leave == "quit" else None
        for answer in ("escape", "discard"):
            if leave == "category":
                screen.query_one("#settings-category-about", Button).press()
            elif leave == "quit":
                running = quit_flow.start()
            else:
                running, switched = await _navigate(host, screen, monkeypatch)
            prompt = await _the_prompt(host, pilot, edit)
            if leave == "quit" and edit != "theme":
                assert prompt.title == _QUIT_TITLE
            if answer == "escape":
                await pilot.press("escape")
            else:
                await pilot.click(_discard_button(edit))
            await pilot.pause(0.2)
            if leave != "category":
                await _finishes(pilot, running)
            await _settle(pilot)
            assert _prompts(host) == []
            if answer == "escape":
                assert host.screen is screen and screen.active_category == category
                assert still_there(), f"{edit}: Stay lost the edit"
                if leave == "quit":
                    assert quit_flow.passed == [] and not quit_flow.tldw._quit_in_progress
                if leave == "screen":
                    assert switched == []
            elif leave == "category":
                assert screen.active_category == "about"
            elif leave == "quit":
                assert quit_flow.passed == [True]  # the quit went on
            else:
                assert len(switched) == 1


#: Every edit untouched, typed back and saved, but the refused colour, which
#: has no save (it is typed back or discarded). Literal, and without spaces,
#: so the UI lane's census can name each node (review r1 M-3).
_NOTHING_TO_LOSE = [
    ("dreams", "untouched"),
    ("dreams", "typed-back"),
    ("dreams", "saved"),
    ("agents", "untouched"),
    ("agents", "typed-back"),
    ("agents", "saved"),
    ("workspaces", "untouched"),
    ("workspaces", "typed-back"),
    ("workspaces", "saved"),
    ("capture", "untouched"),
    ("capture", "typed-back"),
    ("capture", "saved"),
    ("theme", "untouched"),
    ("theme", "typed-back"),
]


def test_the_never_asked_cases_cover_every_edit() -> None:
    assert set(_NOTHING_TO_LOSE) == {
        (edit, how)
        for edit in EDITS
        for how in ("untouched", "typed-back", "saved")
    } - {("theme", "saved")}


@pytest.mark.asyncio
@pytest.mark.parametrize(("edit", "how"), _NOTHING_TO_LOSE)
@private_profile_test
async def test_nothing_to_lose_is_never_asked_about(request, monkeypatch, edit, how):
    """Untouched, typed back or saved: quit, a screen switch and a category
    switch all go on at once."""
    host = _host()
    _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        make, _title, _lost = EDITS[edit]
        _still_there, undo = await make(host, pilot, edit=how != "untouched")
        await pilot.pause()
        if how == "typed-back":
            undo()
        elif how == "untouched":
            pass
        elif edit == "dreams":
            await screen.query_one("#settings-dreams-model", Input).action_submit()
        elif edit == "agents":
            # Save refuses a definition without instructions, and keeps it.
            screen.query_one("#agents-instructions-area", TextArea).text = "Read."
            await pilot.pause()
            screen.query_one("#agents-save-button", Button).press()
        elif edit == "workspaces":
            screen.query_one("#settings-workspace-rename-apply", Button).press()
        elif edit == "capture":
            screen.query_one(
                "#settings-console-exchange-capture-apply", Button
            ).press()
        await pilot.pause()
        await _settle(pilot)
        assert await _wait_for(
            pilot, lambda: _answer(screen) is False, timeout=_SAVED_WITHIN
        ), _answer(screen)

        quit_flow = _Quit(host, screen, monkeypatch)
        await _ends_without_asking(host, pilot, quit_flow.start())
        assert quit_flow.passed == [True]
        running, switched = await _navigate(host, screen, monkeypatch)
        await _ends_without_asking(host, pilot, running)
        assert len(switched) == 1
        await _open(pilot, "about", press=True)
        assert _prompts(host) == []


@pytest.mark.asyncio
@private_profile_test
async def test_a_filter_or_search_box_is_never_asked_about(request, monkeypatch):
    """View state by the coordinator's ruling on TASK-41049."""
    host = _host()
    _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        await _open(pilot, "theme")
        screen.query_one("#settings-theme-filter", Input).value = "dark"
        await _open(pilot, "dreams")
        screen.query_one("#settings-category-search", Input).value = "abo"  # About stays listed
        await pilot.pause()
        await _settle(pilot)
        quit_flow = _Quit(host, screen, monkeypatch)
        await _ends_without_asking(host, pilot, quit_flow.start())
        assert quit_flow.passed == [True]
        running, switched = await _navigate(host, screen, monkeypatch)
        await _ends_without_asking(host, pilot, running)
        assert len(switched) == 1
        await _open(pilot, "about", press=True)
        assert _prompts(host) == []


@pytest.mark.asyncio
@private_profile_test
async def test_quit_names_a_draft_and_a_dropped_edit_in_one_prompt(
    request, monkeypatch
):
    """Console Behavior holds a staged draft and an unapplied capture choice:
    one prompt names both, and Keep editing keeps both."""
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        still_there, _undo = await _edit_capture(host, pilot)
        runs = screen.query_one("#settings-console-max-parallel-runs", Input)
        runs.value = "7"
        await pilot.pause()
        await _settle(pilot)
        quit_flow = _Quit(host, screen, monkeypatch)
        running = quit_flow.start()
        prompt = await _the_prompt(host, pilot, "capture")
        assert "staged changes" in prompt.message, prompt.message
        await pilot.click("#cancel-button")
        await _finishes(pilot, running)
        assert _prompts(host) == [] and quit_flow.passed == []
        assert still_there() and runs.value == "7"
        assert screen._category_has_unsaved_changes(
            screen._active_category_id()
        )


@pytest.mark.asyncio
@private_profile_test
async def test_keyboard_reaches_both_buttons(request):
    """Stay has focus; Tab then Enter is Discard."""
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        await _edit_dreams(host, pilot)
        await pilot.pause()
        screen._select_category("about")
        prompt = await _the_prompt(host, pilot, "dreams")
        await pilot.press("tab")
        assert prompt.focused is prompt.query_one("#confirm-button")
        await pilot.press("enter")
        assert await _wait_for(pilot, lambda: screen.active_category == "about")


@pytest.mark.asyncio
@private_profile_test
async def test_one_leave_prompt_at_a_time(request, monkeypatch):
    """With a category-leave prompt open, another switch, a navigation and a
    quit each end at once and open nothing; Stay still keeps the edit."""
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        still_there, _undo = await _edit_agents(host, pilot)
        await pilot.pause()
        screen._select_category("about")
        await _the_prompt(host, pilot, "agents")
        screen._select_category("appearance")
        await pilot.pause(0.2)
        running, switched = await _navigate(host, screen, monkeypatch)
        await _finishes(pilot, running)
        assert switched == [] and len(_prompts(host)) == 1
        quit_flow = _Quit(host, screen, monkeypatch)
        await _finishes(pilot, quit_flow.start())
        assert quit_flow.passed == [] and not quit_flow.tldw._quit_in_progress
        await _the_prompt(host, pilot, "agents")  # still the only one
        await pilot.press("escape")
        await pilot.pause(0.2)
        assert _prompts(host) == [] and screen.active_category == "agents"
        assert still_there()


@pytest.mark.asyncio
@private_profile_test
async def test_a_leave_prompt_that_vanishes_means_stay(request):
    """Popped by something else, the prompt answers Stay: nothing is lost and
    the next leave asks again."""
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        still_there, _undo = await _edit_workspaces(host, pilot)
        await pilot.pause()
        screen._select_category("about")
        await _the_prompt(host, pilot, "workspaces")
        await host.pop_screen()
        assert await _wait_for(
            pilot, lambda: screen._category_leave_in_progress is False
        )
        assert screen.active_category == "workspaces" and still_there()
        screen._select_category("about")
        await _the_prompt(host, pilot, "workspaces")


@pytest.mark.asyncio
@private_profile_test
async def test_ctrl_q_waits_for_a_dreams_save_in_flight(request, monkeypatch):
    """Enter, then Ctrl+Q before the write lands: the quit waits for it and,
    once saved, has nothing to ask about."""
    from Tests.Backup_Recovery.test_unsaved_editors import _held_dreams_writes

    release = _held_dreams_writes(monkeypatch)
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        await _edit_dreams(host, pilot)
        await pilot.pause()
        await screen.query_one("#settings-dreams-model", Input).action_submit()
        await pilot.pause()
        quit_flow = _Quit(host, screen, monkeypatch)
        running = quit_flow.start()
        try:
            await pilot.pause(0.5)
            assert _prompts(host) == [] and running.is_running
        finally:
            release["model"].set()
        await _ends_without_asking(host, pilot, running)
        assert quit_flow.passed == [True]


@pytest.mark.asyncio
@private_profile_test
async def test_a_workspace_pick_is_asked_about_only_on_leaving_settings(
    request, monkeypatch
):
    """A category switch keeps the pick (the screen holds it, measured); a
    quit and a screen switch drop it, so they ask."""
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        await _edit_workspaces(host, pilot, edit=False)
        pick = {"workspace_id": "leave-ws", "persona_id": "p", "memory_mode": "read_only"}
        screen._settings_workspace_assistant_pending = pick
        await _open(pilot, "about")
        assert _prompts(host) == [] and screen._settings_workspace_assistant_pending == pick

        quit_flow = _Quit(host, screen, monkeypatch)
        running = quit_flow.start()
        prompt = await _the_prompt(host, pilot, "workspaces")
        assert "picked" in prompt.message, prompt.message
        await pilot.press("escape")
        await _finishes(pilot, running)
        assert quit_flow.passed == []

        running, switched = await _navigate(host, screen, monkeypatch)
        prompt = await _the_prompt(host, pilot, "workspaces")
        assert "picked" in prompt.message, prompt.message
        await pilot.click("#confirm-button")
        await _finishes(pilot, running)
        assert len(switched) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [False, True], ids=["colour", "colour-and-name"])
@private_profile_test
async def test_back_asks_about_a_refused_colour_and_leaves_nothing_behind(
    request, monkeypatch, named
):
    """Review r1 I-1: Back went to the picker past a refused colour, which then
    stayed in the hidden editor: every later leave asked about a colour the
    user could not see, and with the name edited too, Back offered a Save that
    dropped the colour. Back now asks (no Save while a colour is refused);
    Stay keeps the editor, Discard leaves nothing for a later leave to ask."""
    host = _host()
    _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        still_there, _undo = await _edit_theme(host, pilot)
        if named:
            screen.query_one("#settings-theme-name", Input).value = "mine-renamed"
        await pilot.pause()
        pane = screen.query_one("#settings-theme-pane")
        for answer in ("escape", "discard"):
            screen.query_one("#settings-theme-back", Button).press()
            await _the_prompt(host, pilot, "theme")
            if answer == "escape":
                await pilot.press("escape")
                await pilot.pause(0.2)
                assert pane.current == "settings-theme-editor-view" and still_there()
            else:
                await pilot.click("#settings-theme-leave-discard")
        assert await _wait_for(pilot, lambda: pane.current == "settings-theme-picker")
        assert await _wait_for(
            pilot, lambda: _answer(screen) is False, timeout=_SAVED_WITHIN
        ), _answer(screen)

        quit_flow = _Quit(host, screen, monkeypatch)
        await _ends_without_asking(host, pilot, quit_flow.start())
        assert quit_flow.passed == [True]
        running, switched = await _navigate(host, screen, monkeypatch)
        await _ends_without_asking(host, pilot, running)
        assert len(switched) == 1
        await _open(pilot, "about", press=True)
        assert _prompts(host) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("leave", ["category", "quit", "screen"])
@private_profile_test
async def test_an_answer_that_never_settles_is_asked_about(request, monkeypatch, leave):
    """Review r1 I-2: unknown is asked about, never dropped silently: a pane
    whose check cannot answer asks once the settle wait runs out, and Discard
    still leaves."""
    from tldw_chatbook.UI.Settings_Modules import unsaved_state

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        await _edit_dreams(host, pilot, edit=False)  # pristine

        def cannot_answer(*_args, **_kwargs):
            raise TypeError("a settings edit is not delivered yet")

        monkeypatch.setattr(unsaved_state, "pane_dirty", cannot_answer)
        quit_flow = _Quit(host, screen, monkeypatch) if leave == "quit" else None
        if leave == "category":
            screen.query_one("#settings-category-about", Button).press()
        elif leave == "quit":
            running = quit_flow.start()
        else:
            running, switched = await _navigate(host, screen, monkeypatch)
        await _the_prompt(host, pilot, "dreams")
        await pilot.click("#confirm-button")
        if leave == "category":
            assert await _wait_for(pilot, lambda: screen.active_category == "about")
        else:
            assert await _wait_for(pilot, lambda: running.is_finished)
            assert quit_flow.passed == [True] if leave == "quit" else len(switched) == 1


@pytest.mark.asyncio
@private_profile_test
async def test_an_answer_unknown_for_a_moment_asks_nothing(request):
    """Review r1 I-2: an edit typed back whose messages have not landed reads
    unknown when the switch starts; the leave waits for it to settle clean
    and asks nothing."""
    from tldw_chatbook.UI.Settings_Modules.settings_quit_guard import pane_answer

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        _still_there, undo = await _edit_dreams(host, pilot)
        undo()  # typed back, its messages still on their way
        assert pane_answer(screen) is None
        screen._select_category("about")
        assert await _wait_for(
            pilot, lambda: screen.active_category == "about" or bool(_prompts(host))
        )
        assert _prompts(host) == [] and screen.active_category == "about"


@pytest.mark.asyncio
@private_profile_test
async def test_two_refused_colours_are_named_in_the_plural(request, monkeypatch):
    """Review r1 M-6: "The primary and secondary colour is not a #RRGGBB value"."""
    from tldw_chatbook.state.settings_config_models import (
        SettingsCategoryId,
        SettingsDraft,
    )

    from tldw_chatbook import config
    from Tests.UI.test_settings_theme_picker_screen import _loaded

    host = _host()
    # Both colours defined: a colour the file leaves out is never counted as
    # refused (TASK-41049's comparison; a proposed follow-up).
    themes = config._get_effective_config_path().parent / "themes"
    themes.mkdir(exist_ok=True)
    path = themes / "two.toml"
    path.write_text(
        '[theme]\nname = "two"\ndark = true\n'
        '[colors]\nprimary = "#0099FF"\nsecondary = "#004578"\n',
        encoding="utf-8",
    )
    host.register_theme(_loaded(path))
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        await _highlight(host, pilot, "two")
        await pilot.press("e")
        await pilot.pause(0.2)
        for colour, text in (("primary", "#zzz"), ("secondary", "#yyy")):
            screen.query_one(f"#settings-theme-color-{colour}", Input).value = text
        await pilot.pause()
        screen.query_one("#settings-category-about", Button).press()
        prompt = await _the_prompt(host, pilot, "theme")
        words = " ".join(str(static.content) for static in prompt.query("Static"))
        assert "The primary and secondary colours are not #RRGGBB values" in words
        await pilot.press("escape")
        await pilot.pause(0.2)
        draft = SettingsDraft(category=SettingsCategoryId.PROVIDERS_MODELS)
        draft.set_value("provider", "openai", "anthropic")
        screen._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS] = draft
        quit_flow = _Quit(host, screen, monkeypatch)
        running = quit_flow.start()
        assert await _wait_for(pilot, lambda: bool(_prompts(host)))
        message = _prompts(host)[0].message
        assert "Theme (the primary and secondary colours are not #RRGGBB values)" in (
            message
        ), message
        await pilot.press("escape")
        await _finishes(pilot, running)


@pytest.mark.asyncio
@private_profile_test
async def test_a_category_with_two_losses_is_named_once(request, monkeypatch):
    """Review r1 M-7: typed workspace fields and a pick named Workspaces twice."""
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        await _edit_workspaces(host, pilot)
        await pilot.pause()
        screen._settings_workspace_assistant_pending = {
            "workspace_id": "leave-ws",
            "persona_id": "p",
            "memory_mode": "read_only",
        }
        quit_flow = _Quit(host, screen, monkeypatch)
        for leave in ("quit", "screen"):
            if leave == "quit":
                running = quit_flow.start()
            else:
                running, _switched = await _navigate(host, screen, monkeypatch)
            prompt = await _the_prompt(host, pilot, "workspaces")
            assert prompt.message.count("Workspaces") == 1, prompt.message
            assert "fields" in prompt.message and "picked" in prompt.message
            await pilot.press("escape")
            await _finishes(pilot, running)


@pytest.mark.asyncio
@private_profile_test
async def test_save_and_save_as_refuse_while_a_colour_is_refused(request, monkeypatch):
    """Review r2 N-1: Save wrote the theme without the refused colour and said
    "Theme 'mine' saved"; Save as wrote mine-two.toml the same way. Both now
    refuse, write nothing and name the colour; once it is valid, Save saves."""
    from tldw_chatbook.UI.Screens.settings_screen import RagProfileNameModal

    host = _host()
    path = _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle(pilot)
        screen = host.screen
        await _edit_theme(host, pilot)
        await pilot.pause()
        notes: list[str] = []
        monkeypatch.setattr(
            host, "notify", lambda message, **_kwargs: notes.append(str(message))
        )
        editor = screen.query_one("#settings-theme-editor")
        before = path.read_text(encoding="utf-8")
        refused = "Theme not saved: the primary colour is not a #RRGGBB value"

        screen.query_one("#settings-theme-save", Button).press()
        assert await _wait_for(pilot, lambda: bool(notes)), "Save said nothing"
        assert any(refused in note for note in notes), notes
        assert path.read_text(encoding="utf-8") == before
        notes.clear()

        screen.query_one("#settings-theme-save-as", Button).press()
        await pilot.pause(0.3)
        assert not isinstance(host.screen, RagProfileNameModal)  # no name asked
        assert any(refused in note for note in notes), notes
        notes.clear()
        await editor.save_as("mine-two")  # a name given before the colour broke
        assert any(refused in note for note in notes), notes
        assert not (path.parent / "mine-two.toml").exists()
        notes.clear()

        # Press Save immediately without pausing for Input.Changed delivery:
        # a valid #RRGGBB edit must sync and save rather than mislabel as refused.
        screen.query_one("#settings-theme-color-primary", Input).value = "#123456"
        screen.query_one("#settings-theme-save", Button).press()
        assert await _wait_for(pilot, lambda: "#123456" in path.read_text(encoding="utf-8"))
        # The file is written in a thread; its toast follows when that returns.
        assert await _wait_for(pilot, lambda: any("saved" in n for n in notes)), notes


def test_theme_alone_requires_visible_dirty_editor(monkeypatch):
    """Unsettled Theme pane on the picker or a clean editor must not offer Save."""
    from types import SimpleNamespace

    from tldw_chatbook.UI.Settings_Modules import settings_quit_guard as quit_guard

    losses = [(quit_guard.SettingsCategoryId.THEME, "Theme", "theme edits not saved")]
    editor = SimpleNamespace(is_modified=False, refused_colours=lambda: [])
    screen = SimpleNamespace(_theme_editor_shown=lambda: False)
    monkeypatch.setattr(quit_guard, "_theme_editor", lambda _s: editor)

    # Hidden editor (picker shown) -> False even if dirty
    editor.is_modified = True
    assert quit_guard._theme_alone(screen, losses) is False

    # Visible but clean editor -> False
    screen._theme_editor_shown = lambda: True
    editor.is_modified = False
    assert quit_guard._theme_alone(screen, losses) is False

    # Visible and modified -> True
    editor.is_modified = True
    assert quit_guard._theme_alone(screen, losses) is True

    # Visible with refused colour -> True
    editor.is_modified = False
    editor.refused_colours = lambda: ["primary"]
    assert quit_guard._theme_alone(screen, losses) is True


def test_prompt_open_blocks_overlapping_speech_tts_and_category_leave():
    """_prompt_open prevents double prompts across category, Back, and Speech TTS."""
    from types import SimpleNamespace

    from tldw_chatbook.UI.Settings_Modules import settings_quit_guard as quit_guard

    screen = SimpleNamespace(
        _category_leave_in_progress=False,
        _speech_tts_leave_in_progress=False,
        app=SimpleNamespace(screen=object()),
    )
    assert quit_guard._prompt_open(screen) is False

    screen._speech_tts_leave_in_progress = True
    assert quit_guard._prompt_open(screen) is True

    screen._speech_tts_leave_in_progress = False
    screen._category_leave_in_progress = True
    assert quit_guard._prompt_open(screen) is True
