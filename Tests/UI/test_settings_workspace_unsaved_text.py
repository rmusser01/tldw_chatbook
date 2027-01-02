"""Settings ▸ Workspaces: text not saved yet survives a rebuild of its card."""

import asyncio
import threading

import pytest
from textual.app import App
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Input, Static, TextArea
from textual.worker import WorkerCancelled

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_settings_overview_search_journeys import _category
from Tests.UI.test_settings_provider_keyboard_journeys import _settle as _settle_workers
from Tests.UI.test_settings_speech_tts_panel import _StyledDestinationHarness
from tldw_chatbook.Widgets.Settings_Widgets.project_index_binding_card import (
    ProjectIndexBindingCard,
)

TYPED = {
    "rename-input": "New name",
    "description": "Line one\nRésumé",
    "folder-path": "~/not-added",
    "ssh-target": "me@host",
    "ssh-path": "/srv/x",
    "ssh-python": "python3.12",
}


def _host():
    app = _build_test_app()
    registry = app.workspace_registry_service
    registry.create_workspace(workspace_id="one", name="One", description="Earlier")
    registry.create_workspace(workspace_id="two", name="Two")
    return _StyledDestinationHarness(app, "settings"), registry


async def _until(pilot, ready):
    async with asyncio.timeout(30):
        while not ready():
            await pilot.pause(0.03)


async def _settle(host, pilot):
    """Also wait for a pane swap: text typed before it ends is its baseline."""
    while True:
        try:
            await _settle_workers(host, pilot)
            break
        except WorkerCancelled:  # a newer refresh replaced one: wait for that
            continue
    await _until(
        pilot, lambda: not getattr(host.screen, "_category_pane_swap_pending", False)
    )
    await pilot.pause()


async def _press(host, pilot, selector):
    button = host.screen.query_one(selector, Button)
    button.focus()
    await _settle(host, pilot)
    await _until(pilot, lambda: not button.has_class("-active"))
    await pilot.press("enter")
    await _settle(host, pilot)


async def _asked(host, pilot, screen):
    """Wait for the question, ready for a key: its Stay button has the focus."""
    await _until(
        pilot, lambda: host.screen is not screen and host.screen.focused is not None
    )


async def _open(host, pilot):
    await _category(host, pilot, "Workspaces")
    await _settle(host, pilot)
    await _press(host, pilot, "#settings-workspace-row-one")
    screen = host.screen
    await _until(pilot, lambda: screen.query("#settings-workspace-description"))
    await _settle(host, pilot)
    return screen


def _field(screen, name):
    return screen.query_one(f"#settings-workspace-{name}")


def _shown(screen, names=TYPED):
    fields = {name: _field(screen, name) for name in names}
    return {
        name: field.text if isinstance(field, TextArea) else field.value
        for name, field in fields.items()
    }


async def _type(pilot, screen, values=TYPED):
    for name, value in values.items():
        field = _field(screen, name)
        if isinstance(field, TextArea):
            field.load_text(value)
        else:
            field.value = value
    await pilot.pause()


async def _visit_another_screen(host, pilot):
    settings = host.screen
    await host.push_screen(Screen())
    await pilot.pause()
    host.pop_screen()
    await _until(pilot, lambda: host.screen is settings)
    await _settle(host, pilot)


@private_profile_test
async def test_coming_back_to_settings_keeps_unsaved_text(request):
    host, registry = _host()
    async with host.run_test(size=(120, 44)) as pilot:
        screen = await _open(host, pilot)
        # Nothing unsaved: a change made elsewhere shows on the way back.
        registry.rename_workspace("one", "Renamed elsewhere")
        await _visit_another_screen(host, pilot)
        assert _field(screen, "rename-input").value == "Renamed elsewhere"

        await _type(pilot, screen)
        await _visit_another_screen(host, pilot)
        assert _shown(screen) == TYPED

        # It is still the user's to save, and then the pane follows again.
        await _press(host, pilot, "#settings-workspace-rename-apply")
        saved = registry.get_workspace("one")
        assert (saved.name, saved.description) == ("New name", TYPED["description"])
        await _type(pilot, screen, dict.fromkeys(list(TYPED)[2:], ""))
        registry.rename_workspace("one", "Renamed again")
        await _visit_another_screen(host, pilot)
        assert _field(screen, "rename-input").value == "Renamed again"


@pytest.mark.parametrize("name", TYPED)
@private_profile_test
async def test_each_field_alone_survives_coming_back(request, name):
    host, _registry = _host()
    async with host.run_test(size=(120, 44)) as pilot:
        screen = await _open(host, pilot)
        await _type(pilot, screen, {name: TYPED[name]})
        await _visit_another_screen(host, pilot)
        assert _shown(screen, [name]) == {name: TYPED[name]}


@private_profile_test
async def test_actions_on_the_same_workspace_keep_unsaved_text(request, tmp_path):
    host, registry = _host()
    async with host.run_test(size=(120, 44)) as pilot:
        screen = await _open(host, pilot)
        await _type(pilot, screen)
        await _press(host, pilot, "#settings-workspace-set-active")
        assert registry.get_active_workspace().workspace_id == "one"
        assert not screen.query("#settings-workspace-set-active")
        assert _shown(screen) == TYPED

        registry.archive_workspace("two")
        screen.query_one("#settings-workspaces-show-archived", Checkbox).toggle()
        await pilot.pause()
        await _settle(host, pilot)
        row = screen.query_one("#settings-workspace-row-two", Button)
        assert str(row.label).startswith("(archived)")
        assert _shown(screen) == TYPED

        # So does a space typed a moment before the rebuild.
        await _type(pilot, screen, {"description": "Earlier "})
        screen._refresh_settings_workspaces_pane()
        await pilot.pause()
        await _settle(host, pilot)
        assert _shown(screen, ["description"]) == {"description": "Earlier "}
        await _type(pilot, screen)

        # What an action used is cleared; the rest stays.
        folder = tmp_path / "bound"
        folder.mkdir()
        await _type(pilot, screen, {"folder-path": str(folder)})
        await _press(host, pilot, "#settings-workspace-folder-add")
        [binding] = registry.list_folder_bindings("one")
        assert _shown(screen) == TYPED | {"folder-path": ""}

        excluded = f"excl-path-{binding.binding_id}"
        await _type(pilot, screen, {excluded: "private"})
        await _press(host, pilot, f"#settings-workspace-excl-add-{binding.binding_id}")
        assert _shown(screen, [excluded]) == {excluded: ""}
        prefixes = screen.query_one(".project-index-prefixes", Input)
        prefixes.value = "src"
        await _press(
            host, pilot, f"#settings-workspace-folder-toggle-{binding.binding_id}"
        )
        assert screen.query_one(".project-index-prefixes", Input) is not prefixes
        assert screen.query_one(".project-index-prefixes", Input).value == "src"

        await _press(host, pilot, "#settings-workspace-rename-apply")
        assert registry.get_workspace("one").name == "New name"
        assert _shown(screen) == TYPED | {"folder-path": ""}


@private_profile_test
async def test_kept_text_does_not_overwrite_a_change_made_elsewhere(request):
    host, registry = _host()
    async with host.run_test(size=(120, 44)) as pilot:
        screen = await _open(host, pilot)
        await _type(pilot, screen, {"description": "Mine"})
        registry.update_workspace_metadata("one", name="Theirs", description="Theirs")
        await _press(host, pilot, "#settings-workspace-set-active")
        assert _shown(screen, ["rename-input", "description"]) == {
            "rename-input": "Theirs",
            "description": "Mine",
        }
        await _press(host, pilot, "#settings-workspace-rename-apply")
        assert registry.get_workspace("one").description == "Theirs"
        result = screen.query_one("#settings-workspace-lifecycle-result", Static)
        assert "Reopen the workspace" in str(result.renderable)

        # Reopening it is the way out: the row asks, and Discard reads it again.
        screen.query_one("#settings-workspace-row-one", Button).press()
        await _asked(host, pilot, screen)
        await _press(host, pilot, "#confirm-button")
        await _until(pilot, lambda: _field(screen, "description").text == "Theirs")


@private_profile_test
async def test_opening_another_workspace_asks_before_dropping_text(request):
    host, _registry = _host()
    async with host.run_test(size=(120, 44)) as pilot:
        screen = await _open(host, pilot)
        await _type(pilot, screen)
        for answer in ("escape", "enter"):  # Stay has the focus
            screen.query_one("#settings-workspace-row-two", Button).press()
            await _asked(host, pilot, screen)
            await pilot.press(answer)
            await _until(pilot, lambda: host.screen is screen)
            await _settle(host, pilot)
            assert _shown(screen) == TYPED

        screen.query_one("#settings-workspace-row-two", Button).press()
        await _asked(host, pilot, screen)
        await _press(host, pilot, "#confirm-button")
        await _until(pilot, lambda: _field(screen, "rename-input").value == "Two")
        assert _shown(screen) == dict.fromkeys(TYPED, "") | {"rename-input": "Two"}

        # Nothing unsaved: no question.
        await _press(host, pilot, "#settings-workspace-row-one")
        assert host.screen is screen
        assert _field(screen, "rename-input").value == "One"


@private_profile_test
async def test_spaces_that_save_drops_are_no_unsaved_text(request, monkeypatch):
    from tldw_chatbook.UI.Settings_Modules.workspace_details import has_unsaved_text

    host, registry = _host()
    async with host.run_test(size=(120, 44)) as pilot:
        screen = await _open(host, pilot)
        with monkeypatch.context() as held:  # the fields Save leaves on screen
            held.setattr(screen, "_refresh_settings_workspaces_pane", lambda: None)
            await _type(pilot, screen, {"description": "  Mine\n"})
            assert has_unsaved_text(screen)
            await _press(host, pilot, "#settings-workspace-rename-apply")
            assert registry.get_workspace("one").description == "Mine"
            assert not has_unsaved_text(screen)
        await _press(host, pilot, "#settings-workspace-row-two")
        assert host.screen is screen
        assert _field(screen, "rename-input").value == "Two"


@pytest.mark.parametrize("typed", (False, True))
@private_profile_test
async def test_a_row_pressed_while_the_card_is_rebuilt_asks_only_for_text(
    request, monkeypatch, typed
):
    """The fields cannot tell then: they are new, the values to compare with are
    the old card's, and typed text is not back in them yet."""
    from textual.widget import Widget

    host, registry = _host()
    real_compose, pressed = Widget._compose, []
    rebuilding = False

    async def compose_as_the_row_is_pressed(widget):
        await real_compose(widget)
        if (
            rebuilding
            and not pressed
            and widget.has_class("settings-workspace-ssh-actions")
        ):
            screen = host.screen
            pressed.append(screen._category_pane_swap_pending)
            row = Button(
                id="settings-workspace-row-two", classes="settings-workspace-row"
            )
            screen.post_message(Button.Pressed(row))
            async with asyncio.timeout(20):
                while screen.message_queue_size:
                    await asyncio.sleep(0.01)

    monkeypatch.setattr(Widget, "_compose", compose_as_the_row_is_pressed)
    async with host.run_test(size=(120, 44)) as pilot:
        screen = await _open(host, pilot)
        if typed:
            await _type(pilot, screen)
        else:  # a stored value the fields have not shown yet is no typed text
            registry.rename_workspace("one", "Renamed elsewhere")
        rebuilding = True
        screen._refresh_settings_workspaces_pane()
        await _until(pilot, lambda: pressed)
        assert pressed == [True]
        if typed:
            await _asked(host, pilot, screen)
            await pilot.press("escape")
            await _until(pilot, lambda: host.screen is screen)
            await _settle(host, pilot)
            assert _shown(screen) == TYPED
        else:
            await _settle(host, pilot)
            assert host.screen is screen
            assert _field(screen, "rename-input").value == "Two"


@private_profile_test
async def test_text_typed_while_an_ssh_folder_is_added_stays(request, monkeypatch):
    from types import SimpleNamespace

    from tldw_chatbook.Tools import remote_workspace_transport
    from tldw_chatbook.UI.Screens import settings_screen

    host, registry = _host()
    release, started = threading.Event(), threading.Event()

    def add(_workspace_id, locator, **_kwargs):
        started.set()
        release.wait(20)
        return SimpleNamespace(binding_id="ssh-1", locator=locator, metadata={})

    monkeypatch.setattr(remote_workspace_transport, "ssh_available", lambda: True)
    monkeypatch.setattr(
        settings_screen, "_settings_ssh_advisory_probe", lambda *_args: None
    )
    monkeypatch.setattr(registry, "add_ssh_binding", add)
    try:
        async with host.run_test(size=(120, 44)) as pilot:
            screen = await _open(host, pilot)
            await _type(pilot, screen)
            _field(screen, "ssh-add").press()
            await _until(pilot, started.is_set)
            # A rebuild during the add offers no second one.
            old = _field(screen, "ssh-add")
            _field(screen, "set-active").press()
            await _until(
                pilot,
                lambda: (
                    screen.query("#settings-workspace-ssh-add")
                    and _field(screen, "ssh-add") is not old
                    and not screen._category_pane_swap_pending
                ),
            )
            assert _field(screen, "ssh-add").disabled
            await _type(pilot, screen, {"ssh-target": "me@next"})
            release.set()
            await _until(
                pilot,
                lambda: (
                    not screen._category_pane_swap_pending
                    and not _field(screen, "ssh-add").disabled
                ),
            )
            await _settle(host, pilot)
            assert _shown(screen) == TYPED | {
                "ssh-target": "me@next",
                "ssh-path": "",
                "ssh-python": "",
            }
    finally:
        release.set()


@pytest.mark.parametrize("outcome", ("failed", "added", "next_add_runs"))
@private_profile_test
async def test_an_ssh_add_that_ends_while_its_card_is_rebuilt_frees_the_button(
    request, monkeypatch, outcome
):
    """The new card's button is made disabled before a query can find it."""
    from types import SimpleNamespace

    from textual.widget import Widget

    from tldw_chatbook.Tools import remote_workspace_transport
    from tldw_chatbook.UI.Screens import settings_screen

    host, registry = _host()
    release, started = threading.Event(), threading.Event()
    real_compose, composed_over = Widget._compose, []

    def add(_workspace_id, locator, **_kwargs):
        started.set()
        release.wait(20)
        if outcome == "failed":
            raise RuntimeError("no such host")
        return SimpleNamespace(binding_id="ssh-1", locator=locator, metadata={})

    async def compose_as_the_add_ends(widget):
        screen = host.screen
        if (
            started.is_set()
            and not composed_over
            and widget.has_class("settings-workspace-ssh-actions")
        ):
            composed_over.append(screen._category_pane_swap_pending)
            release.set()
            async with asyncio.timeout(20):
                while screen._settings_workspace_ssh_adding is not None:
                    await asyncio.sleep(0.01)
            if outcome == "next_add_runs":  # Add pressed again, another target
                screen._settings_workspace_ssh_adding = ("me@next", "/srv/x", "")
        await real_compose(widget)

    monkeypatch.setattr(remote_workspace_transport, "ssh_available", lambda: True)
    monkeypatch.setattr(
        settings_screen, "_settings_ssh_advisory_probe", lambda *_args: None
    )
    monkeypatch.setattr(registry, "add_ssh_binding", add)
    monkeypatch.setattr(Widget, "_compose", compose_as_the_add_ends)
    try:
        async with host.run_test(size=(120, 44)) as pilot:
            screen = await _open(host, pilot)
            await _type(pilot, screen)
            _field(screen, "ssh-add").press()
            await _until(pilot, started.is_set)
            _field(screen, "set-active").press()
            await _until(pilot, lambda: composed_over)
            await _settle(host, pilot)
            assert composed_over == [True]
            assert _field(screen, "ssh-add").disabled is (outcome == "next_add_runs")
            added = {"ssh-target": "", "ssh-path": "", "ssh-python": ""}
            assert _shown(screen) == TYPED | (added if outcome == "added" else {})
    finally:
        release.set()


@private_profile_test
async def test_archived_recovery_asks_or_leaves_the_open_card(request):
    host, registry = _host()
    async with host.run_test(size=(120, 44)) as pilot:
        screen = await _open(host, pilot)
        screen._settings_workspace_archive_receipt = registry.archive_workspace("two")
        screen._refresh_settings_workspaces_pane()
        await _settle(host, pilot)
        await _type(pilot, screen)

        _field(screen, "archive-view").press()
        await _asked(host, pilot, screen)
        await pilot.press("escape")
        await _until(pilot, lambda: host.screen is screen)
        await _settle(host, pilot)
        assert _shown(screen) == TYPED

        await _press(host, pilot, "#settings-workspace-archive-undo")
        await _until(pilot, lambda: not registry.get_workspace("two").archived)
        await _settle(host, pilot)
        assert _shown(screen) == TYPED


class _CardApp(App):
    def __init__(self, card):
        super().__init__()
        self.card = card

    def compose(self):
        yield self.card


@pytest.mark.parametrize(
    "applied, typed, back",
    [
        (("docs", ""), ("", ""), ("docs", "")),
        (("docs", ""), ("docs", ".py"), ("docs", "")),
    ],
)
@private_profile_test
async def test_index_choices_keep_what_they_were_typed_over(
    request, applied, typed, back
):
    def card():
        return ProjectIndexBindingCard(
            "binding", workspace_id="one", root="/synthetic", available=False
        )

    def show(target, values):
        for control, value in zip(target._keyword_inputs(), values, strict=True):
            control.value = value

    old, new = card(), card()
    async with _CardApp(old).run_test() as pilot:
        old._painted_choices = applied
        old._painted_semantic_model = "saved-model"
        show(old, typed)
        old.query_one(".project-semantic-model", Input).value = "typed-model"
        taken = old.take_choices()
        await old.remove()
        await pilot.app.mount(new)

        new.put_back_choices(taken)
        assert tuple(field.value for field in new._keyword_inputs()) == typed
        assert new.query_one(".project-semantic-model", Input).value == "typed-model"
        assert new.has_unsaved_editor_state()

        show(new, back)
        new.query_one(".project-semantic-model", Input).value = "saved-model"
        assert not new.has_unsaved_editor_state()
