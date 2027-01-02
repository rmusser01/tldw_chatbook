"""Settings ▸ Workspaces: text not saved yet survives a rebuild of its card."""

import asyncio
import contextlib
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

        # Typing the old text back is an edit as well, not "saved".
        await _type(pilot, screen, {"description": "Earlier"})
        await _press(host, pilot, "#settings-workspace-rename-apply")
        assert "Reopen the workspace" in str(result.renderable)
        assert _shown(screen, ["description"]) == {"description": "Earlier"}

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


@pytest.mark.parametrize("error", [None, "Host refused"])
@private_profile_test
async def test_an_ssh_add_that_lands_while_its_card_is_rebuilt(
    request, monkeypatch, error
):
    from types import SimpleNamespace

    from tldw_chatbook.UI.Screens import settings_screen

    monkeypatch.setattr(
        settings_screen, "_settings_ssh_advisory_probe", lambda *_args: None
    )
    host, _registry = _host()
    async with host.run_test(size=(120, 44)) as pilot:
        screen = await _open(host, pilot)
        await _type(pilot, screen)
        ssh = tuple(TYPED[f"ssh-{name}"] for name in ("target", "path", "python"))
        screen._settings_workspace_ssh_adding = ssh
        binding = (
            None
            if error
            else SimpleNamespace(
                binding_id="ssh-1", locator="ssh://me@host/srv/x", metadata={}
            )
        )
        build, landed = screen._workspace_ssh_result_widget, []

        def land_first(workspace_id, *args):
            # Called right after the new, disabled Add button is made.
            if not landed:
                landed.append(workspace_id)
                screen._settings_workspace_ssh_add_landed("one", binding, error, False)
            return build(workspace_id, *args)

        monkeypatch.setattr(screen, "_workspace_ssh_result_widget", land_first)
        screen._refresh_settings_workspaces_pane()
        await _until(pilot, lambda: landed)
        await _settle(host, pilot)
        assert not _field(screen, "ssh-add").disabled
        used = {} if error else dict.fromkeys(list(TYPED)[3:], "")
        assert _shown(screen) == TYPED | used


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


def _index_card(monkeypatch):
    """A card, and the applied choices its status loads read."""
    from types import SimpleNamespace

    from tldw_chatbook.Workspaces.project_index.models import ProjectIndexPolicy

    card = ProjectIndexBindingCard("binding", workspace_id="one", root="/synthetic")
    loaded = SimpleNamespace(
        policy=ProjectIndexPolicy((), ()), model=card._painted_semantic_model
    )
    status = SimpleNamespace(
        state="Ready",
        job_id=None,
        job_revision=0,
        scope=SimpleNamespace(key="k", epoch=0),
    )

    class Service:
        def registry_connection_scope(self):
            return contextlib.nullcontext()

        def semantic_state(self, _key):
            return SimpleNamespace(
                settings=SimpleNamespace(
                    model_id=loaded.model,
                    provider_ref="p",
                    config_ref="c",
                    approved_destination_fingerprint=None,
                    destination_fingerprint="d",
                ),
                enabled=True,
                state="Off",
                coverage=None,
                reason=None,
                close_pending=False,
                semantic_revision=0,
            )

    def apply(_app, action):
        if action.policy is not None:
            loaded.policy = action.policy
        return status, loaded.policy, False

    module = "tldw_chatbook.Widgets.Settings_Widgets.project_index_binding_card"
    monkeypatch.setattr(f"{module}.get_project_index_service", lambda _app: Service())
    monkeypatch.setattr(f"{module}.index_status_copy", lambda *_args: "Ready")
    monkeypatch.setattr(card, "_load", lambda _app: (status, loaded.policy, False))
    monkeypatch.setattr(card, "_execute", apply)
    return card, loaded


async def _load_twice(pilot, card):
    """What a running index does: reload, every 2 s."""
    for _ in range(2):
        card.reload_status()
        await _until(pilot, lambda: not card._pending)


@private_profile_test
async def test_index_choices_applied_by_the_replaced_card_are_not_unsaved(
    request, monkeypatch
):
    from tldw_chatbook.Workspaces.project_index.models import ProjectIndexPolicy

    card, loaded = _index_card(monkeypatch)
    async with _CardApp(card).run_test() as pilot:
        await _until(pilot, lambda: card.status and not card._pending)
        # Typed on the old card, which applied it as this one took its place.
        applied = card._painted_choices, card._painted_semantic_model
        card.put_back_choices(
            ((("src;docs", ".PY"), applied[0]), ("new-model", applied[1]))
        )
        await _load_twice(pilot, card)
        assert card.has_unsaved_editor_state()  # not applied yet: still unsaved

        loaded.policy = ProjectIndexPolicy(("src", "docs"), (".py",))
        loaded.model = "new-model"
        card.query_one(".project-index-prefixes", Input).focus()
        await _load_twice(pilot, card)
        assert not card.has_unsaved_editor_state()


@private_profile_test
async def test_a_status_load_never_rewrites_half_typed_index_choices(
    request, monkeypatch
):
    from tldw_chatbook.Workspaces.project_index.models import ProjectIndexPolicy

    card, loaded = _index_card(monkeypatch)
    loaded.policy = ProjectIndexPolicy(("src", "docs"), (".py",))
    async with _CardApp(card).run_test() as pilot:
        await _until(pilot, lambda: card.status and not card._pending)
        folders = card.query_one(".project-index-prefixes", Input)
        model = card.query_one(".project-semantic-model", Input)
        folders.focus()
        folders.value = "src; docs;"
        model.value += " "
        await pilot.pause()
        # Focus also goes when the user looks something up in another window.
        for focused in (folders, None):
            card.app.set_focus(focused)
            await _load_twice(pilot, card)
            assert folders.value == "src; docs;"
            assert model.value == f"{loaded.model} "
            assert not card.has_unsaved_editor_state()  # it means the same

        folders.value = "src; docs; lib"
        await _load_twice(pilot, card)
        assert folders.value == "src; docs; lib"
        assert card.has_unsaved_editor_state()


@pytest.mark.parametrize("in_flight", ["docs; src;", "docs"])
@private_profile_test
async def test_index_choices_typed_back_after_an_apply_are_unsaved(
    request, monkeypatch, in_flight
):
    from tldw_chatbook.Workspaces.project_index.models import ProjectIndexPolicy

    card, loaded = _index_card(monkeypatch)
    loaded.policy = ProjectIndexPolicy(("docs",), ())
    apply, go_on = card._execute, threading.Event()
    monkeypatch.setattr(
        card, "_execute", lambda *args: (go_on.wait(30), apply(*args))[1]
    )
    async with _CardApp(card).run_test(size=(120, 60)) as pilot:
        await _until(pilot, lambda: card.status and not card._pending)
        folders = card.query_one(".project-index-prefixes", Input)
        folders.value = "docs; src"
        buttons = card.query(".project-index-action").results(Button)
        next(button for button in buttons if button.name == "apply").press()
        await _until(pilot, lambda: card._pending)
        folders.focus()  # back in the field before the apply has landed
        folders.value = in_flight
        go_on.set()
        await _until(pilot, lambda: not card._pending)
        assert loaded.policy.include_prefixes == ("docs", "src")
        assert folders.value == in_flight

        folders.value = "docs"  # src is to go again
        assert card.has_unsaved_editor_state()
        await _load_twice(pilot, card)
        assert folders.value == "docs"
        assert card.has_unsaved_editor_state()


@private_profile_test
async def test_index_choices_typed_before_the_first_load_keep_only_what_was_typed(
    request, monkeypatch
):
    from tldw_chatbook.Workspaces.project_index.models import ProjectIndexPolicy

    card, loaded = _index_card(monkeypatch)
    loaded.policy = ProjectIndexPolicy(("docs",), (".py",))
    load, go_on = card._load, threading.Event()
    monkeypatch.setattr(card, "_load", lambda app: (go_on.wait(30), load(app))[1])
    async with _CardApp(card).run_test() as pilot:
        folders, suffixes = card._keyword_inputs()
        assert card.status is None
        folders.value = "src"
        go_on.set()
        await _until(pilot, lambda: card.status and not card._pending)
        # Apply sends both fields: the untouched one must show what is applied.
        assert (folders.value, suffixes.value) == ("src", ".py")
        folders.value = ""  # every folder
        loaded.policy = ProjectIndexPolicy(("docs",), (".md",))  # changed elsewhere
        await _load_twice(pilot, card)
        assert (folders.value, suffixes.value) == ("", ".md")
        assert card.has_unsaved_editor_state()
        folders.value = "docs"
        assert not card.has_unsaved_editor_state()


@private_profile_test
async def test_a_model_typed_while_another_is_chosen_stays_unsaved(
    request, monkeypatch
):
    card, loaded = _index_card(monkeypatch)
    go_on = threading.Event()

    def stage(_app, action):
        go_on.wait(30)
        loaded.model = action.model_id
        return None, ""

    monkeypatch.setattr(card, "_execute_semantic", stage)
    async with _CardApp(card).run_test(size=(120, 60)) as pilot:
        await _until(pilot, lambda: card.status and not card._pending)
        model = card.query_one(".project-semantic-model", Input)
        before, model.value = model.value, "chosen"
        buttons = card.query(".project-semantic-action").results(Button)
        next(button for button in buttons if button.name == "semantic-stage").press()
        await _until(pilot, lambda: card._pending)
        model.value = before
        go_on.set()
        await _until(pilot, lambda: not card._pending)
        await _load_twice(pilot, card)
        assert (loaded.model, model.value) == ("chosen", before)
        assert card.has_unsaved_editor_state()


@private_profile_test
async def test_index_choices_put_back_after_the_first_load_follow_it(
    request, monkeypatch
):
    from tldw_chatbook.Workspaces.project_index.models import ProjectIndexPolicy

    card, loaded = _index_card(monkeypatch)
    loaded.policy = ProjectIndexPolicy(("docs",), (".py",))
    loaded.model = "chosen"
    async with _CardApp(card).run_test() as pilot:
        await _until(pilot, lambda: card.status and not card._pending)
        # The replaced card had not loaded yet when these were typed on it.
        card.put_back_choices(
            ((("src", ""), ("", "")), ("typed-model", "earlier-model"))
        )
        folders, suffixes = card._keyword_inputs()
        model = card.query_one(".project-semantic-model", Input)
        # At once: Apply may be pressed before another load.
        assert (folders.value, suffixes.value) == ("src", ".py")
        assert model.value == "typed-model"

        folders.value = "docs"
        assert card.has_unsaved_editor_state()
        model.value = "earlier-model"  # no longer the applied one
        assert card.has_unsaved_editor_state()
        model.value = "chosen"
        assert not card.has_unsaved_editor_state()
