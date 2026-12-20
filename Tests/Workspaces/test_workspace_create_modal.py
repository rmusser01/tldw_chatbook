import shutil

import pytest
from textual.app import App
from textual.widgets import Button, Checkbox, Input, Static

from Tests.private_profile import private_profile_test
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Third_Party.textual_fspicker import SelectDirectory
from tldw_chatbook.Widgets.workspace_create_modal import (
    WorkspaceCreateModal,
    WorkspaceCreateResult,
)
from tldw_chatbook.Workspaces.registry_service import (
    LocalWorkspaceRegistryService,
    WorkspaceRegistryServiceError,
)


async def _click_visible(pilot, selector):
    """Scroll a real focusable action into view before clicking it."""
    control = pilot.app.screen.query_one(selector)
    control.focus()
    await pilot.pause()
    await pilot.wait_for_scheduled_animations()
    await pilot.pause()
    region, clip = pilot.app.screen._compositor.visible_widgets[control]
    assert region.intersection(clip) == region
    assert await pilot.click(selector)


def _registry(tmp_path):
    db = WorkspaceDB(tmp_path / "ws.sqlite", client_id="create-modal-tests")
    return LocalWorkspaceRegistryService(db)


class _RaisingListWorkspacesRegistry:
    """Wraps a real registry but fails ``list_workspaces()`` (Qodo finding
    6a): simulates a registry read failure surfacing during modal
    construction, before the modal is even pushed/mounted."""

    def __init__(self, inner: LocalWorkspaceRegistryService) -> None:
        self._inner = inner

    def list_workspaces(self, *args, **kwargs):
        raise WorkspaceRegistryServiceError("registry read failed")

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _FlakyBindRegistry:
    """Wraps a real registry; ``add_folder_binding()`` fails until armed to
    succeed (Qodo finding 7's retry-capable binding-failure behavior)."""

    def __init__(self, inner: LocalWorkspaceRegistryService) -> None:
        self._inner = inner
        self.should_fail = True

    def add_folder_binding(self, workspace_id, path, **kwargs):
        if self.should_fail:
            raise WorkspaceRegistryServiceError("Folder does not exist")
        return self._inner.add_folder_binding(workspace_id, path, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _HarnessApp(App[None]):
    CSS = WorkspaceCreateModal.BUNDLED_CSS

    def __init__(self, registry, *, description: str | None = None):
        super().__init__()
        # NOTE: `App.__init__` already defines `self._registry` (a WeakSet of
        # mounted DOM nodes, consulted at shutdown in `_close_all`). Naming
        # this `_registry` clobbers that internal attribute and breaks
        # teardown with `TypeError: '...' object is not iterable`, so the
        # harness's own workspace registry gets a non-colliding name.
        self._workspace_registry = registry
        # Optional per-test override of the modal's ``description`` kwarg
        # (TASK-17962 provenance test) -- ``None`` means "don't pass it",
        # exercising the modal's own default instead.
        self._modal_description = description
        self.result = "unset"

    def on_mount(self) -> None:
        def _done(result):
            self.result = result

        kwargs: dict = {"registry_service": self._workspace_registry}
        if self._modal_description is not None:
            kwargs["description"] = self._modal_description
        self.push_screen(WorkspaceCreateModal(**kwargs), _done)


@pytest.mark.asyncio
@private_profile_test
async def test_explainer_describes_private_scratch_and_optional_folders(
    request, tmp_path
):
    app = _HarnessApp(_registry(tmp_path))
    async with app.run_test() as pilot:
        await pilot.pause()
        explainer = app.screen.query_one("#workspace-create-explainer", Static)
        copy = str(explainer.renderable).lower()

        assert "private scratch" in copy
        assert "folder access is optional" in copy
        assert "no file access" not in copy


@pytest.mark.asyncio
@private_profile_test
async def test_browse_pushes_picker_and_fills_path(request, tmp_path):
    app = _HarnessApp(_registry(tmp_path))
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, WorkspaceCreateModal)
        await _click_visible(pilot, "#workspace-create-browse")
        await pilot.pause()
        assert isinstance(app.screen, SelectDirectory)
        project = tmp_path / "project"
        project.mkdir()
        app.screen.dismiss(project)
        await pilot.pause()
        assert app.screen is modal  # focus/stack returned to the modal
        assert modal.query_one("#workspace-create-folder-path", Input).value == str(
            project
        )


@pytest.mark.asyncio
@private_profile_test
async def test_escape_dismisses_with_none(request, tmp_path):
    app = _HarnessApp(_registry(tmp_path))
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert app.result is None


@pytest.mark.asyncio
@private_profile_test
async def test_invalid_folder_shows_inline_error(request, tmp_path):
    app = _HarnessApp(_registry(tmp_path))
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-folder-path", Input).value = str(
            tmp_path / "missing"
        )
        await _click_visible(pilot, "#workspace-create-folder-add")
        await pilot.pause()
        error = modal.query_one("#workspace-create-error", Static)
        assert "does not exist" in str(error.renderable)
        assert app.result == "unset"  # still open


@pytest.mark.asyncio
@private_profile_test
async def test_create_with_folder_returns_result_and_binds(request, tmp_path):
    registry = _registry(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-name", Input).value = "Video Tool"
        modal.query_one("#workspace-create-folder-path", Input).value = str(project)
        await _click_visible(pilot, "#workspace-create-folder-add")
        await pilot.pause()
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
    result = app.result
    assert isinstance(result, WorkspaceCreateResult)
    assert result.name == "Video Tool"
    assert result.bound_folders == (str(project.resolve()),)
    assert result.failed_folders == ()
    assert result.make_active is True
    stored = registry.get_workspace(result.workspace_id)
    assert stored is not None and stored.name == "Video Tool"
    locators = [b.locator for b in registry.list_folder_bindings(result.workspace_id)]
    assert locators == [str(project.resolve())]


@pytest.mark.asyncio
@private_profile_test
async def test_duplicate_name_error_keeps_modal_open(request, tmp_path):
    registry = _registry(tmp_path)
    registry.create_workspace(workspace_id="workspace-local-9", name="Video Tool")
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-name", Input).value = "Video Tool"
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
        error = modal.query_one("#workspace-create-error", Static)
        assert "already exists" in str(error.renderable)
        assert app.result == "unset"


@pytest.mark.asyncio
@private_profile_test
async def test_make_active_checkbox_carried_on_result(request, tmp_path):
    app = _HarnessApp(_registry(tmp_path))
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-make-active", Checkbox).value = False
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
    assert app.result.make_active is False


class _ActivationOrderRegistry:
    """Wraps a real registry and logs ``set_active_workspace`` calls."""

    def __init__(self, inner: LocalWorkspaceRegistryService, log: list) -> None:
        self._inner = inner
        self._log = log

    def set_active_workspace(self, workspace_id):
        self._log.append(("activate", workspace_id))
        return self._inner.set_active_workspace(workspace_id)

    def __getattr__(self, name):
        return getattr(self._inner, name)


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize(
    ("make_active", "interview"),
    [(True, False), (True, True), (False, False)],
    ids=["make-active", "interview-defers", "not-active"],
)
async def test_make_active_takes_effect_before_the_dialog_closes(
    request, tmp_path, monkeypatch, make_active, interview
):
    """The caller's result callback runs later, queued on the opener's pump.

    In process-backed Console the opener resumes first, so a callback-only
    activation left the previous workspace active for about a second after the
    dialog closed (TASK-40608 journey: zero bindings on the "active" workspace).
    With "make active" and no profile interview, the new workspace must already
    be active when the dialog dismisses. The interview path still defers to the
    caller's continuation, and an unchecked box never activates.
    """
    inner = _registry(tmp_path)
    inner.ensure_default_workspace()
    log: list = []
    original = WorkspaceCreateModal.dismiss_safe_once

    def dismiss(self, result):
        active = inner.get_active_workspace()
        log.append(("dismiss", active.workspace_id if active else None))
        return original(self, result)

    monkeypatch.setattr(WorkspaceCreateModal, "dismiss_safe_once", dismiss)
    app = _HarnessApp(_ActivationOrderRegistry(inner, log))
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-name", Input).value = "Ordered"
        modal.query_one("#workspace-create-make-active", Checkbox).value = make_active
        modal.query_one("#workspace-create-profile-interview", Checkbox).value = interview
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
    created = app.result.workspace_id
    if make_active and not interview:
        assert log == [("activate", created), ("dismiss", created)]
    else:
        assert log == [("dismiss", "workspace-default")]


@pytest.mark.asyncio
@private_profile_test
async def test_any_early_activation_failure_is_left_to_the_caller(request, tmp_path):
    """The dialog still closes with its result, so the caller's own activation
    call meets the failure and reports it as before (Library catches every
    exception there and says the workspace could not be activated)."""
    inner = _registry(tmp_path)
    inner.ensure_default_workspace()
    log: list = []
    registry = _ActivationOrderRegistry(inner, log)

    def fail(workspace_id):
        log.append(("activate", workspace_id))
        raise RuntimeError("simulated activation failure")

    registry.set_active_workspace = fail
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-name", Input).value = "Unswitched"
        modal.query_one("#workspace-create-make-active", Checkbox).value = True
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
    assert app.result.make_active is True
    assert log == [("activate", app.result.workspace_id)]
    assert inner.get_active_workspace().workspace_id == "workspace-default"


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize("second_press", ["retry", "escape"])
async def test_binding_retry_activates_only_when_the_retry_closes_the_dialog(
    request, tmp_path, second_press
):
    """After a folder binding fails, a successful Retry activates the new
    workspace before the dialog closes, as a first-try success does. Escape
    instead delivers the partial result and leaves activation to the caller."""
    inner = _registry(tmp_path)
    inner.ensure_default_workspace()
    log: list = []
    flaky = _FlakyBindRegistry(_ActivationOrderRegistry(inner, log))
    project = tmp_path / "project"
    project.mkdir()
    app = _HarnessApp(flaky)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-name", Input).value = "Retried"
        modal.query_one("#workspace-create-make-active", Checkbox).value = True
        modal.query_one("#workspace-create-folder-path", Input).value = str(project)
        await _click_visible(pilot, "#workspace-create-folder-add")
        await pilot.pause()
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
        assert app.result == "unset"
        assert log == []

        flaky.should_fail = False
        if second_press == "retry":
            modal.query_one("#workspace-create-confirm", Button).press()
        else:
            await pilot.press("escape")
        await pilot.pause()

    result = app.result
    assert isinstance(result, WorkspaceCreateResult)
    assert result.make_active is True
    active = inner.get_active_workspace().workspace_id
    if second_press == "retry":
        assert log == [("activate", result.workspace_id)]
        assert active == result.workspace_id
    else:
        assert log == []
        assert active == "workspace-default"


@pytest.mark.asyncio
@private_profile_test
async def test_profile_interview_offer_is_opt_in_and_carried_on_result(
    request, tmp_path
):
    app = _HarnessApp(_registry(tmp_path))
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        offer = modal.query_one("#workspace-create-profile-interview", Checkbox)
        assert offer.value is False
        offer.value = True
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
    assert app.result.offer_profile_interview is True


@pytest.mark.asyncio
@private_profile_test
async def test_double_submit_creates_exactly_one_workspace_no_crash(request, tmp_path):
    """Finding 1: rapid Enter-Enter (or a double-click race on Create) must
    not create a duplicate workspace, and must not raise ScreenStackError
    from a second dismiss landing after the modal has already popped.

    Leaving the name Input blank exercises the real race: each call falls
    back to a freshly-computed auto-generated name ("Workspace 1", then
    "Workspace 2"), so the registry's duplicate-name rejection does not
    incidentally save the unguarded code from creating two workspaces.
    """
    registry = _registry(tmp_path)
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, WorkspaceCreateModal)
        modal.query_one("#workspace-create-name", Input).value = ""
        # Simulates the second queued Enter/click landing before the screen
        # has actually popped off the stack.
        modal._create()
        modal._create()
        await pilot.pause()
    assert isinstance(app.result, WorkspaceCreateResult)
    workspaces = registry.list_workspaces()
    assert len(workspaces) == 1


@pytest.mark.asyncio
@private_profile_test
async def test_add_folder_empty_input_clears_stale_error(request, tmp_path):
    """Finding 5: an invalid-folder error must not linger once the field is
    cleared and Add is pressed again on blank input.

    Uses Button.press() rather than pilot.click() for the second press:
    Textual's own Button._on_click() skips press() while the button still
    carries its ~0.2s "-active" press-effect class, so two pilot.click()s on
    the same button in quick succession silently drop the second one -- an
    unrelated Textual debounce, not the seam this test is pinning.
    """
    app = _HarnessApp(_registry(tmp_path))
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-folder-path", Input).value = str(
            tmp_path / "missing"
        )
        modal.query_one("#workspace-create-folder-add", Button).press()
        await pilot.pause()
        error = modal.query_one("#workspace-create-error", Static)
        assert "does not exist" in str(error.renderable)

        modal.query_one("#workspace-create-folder-path", Input).value = ""
        modal.query_one("#workspace-create-folder-add", Button).press()
        await pilot.pause()
        error = modal.query_one("#workspace-create-error", Static)
        assert str(error.renderable) == ""


@pytest.mark.asyncio
@private_profile_test
async def test_remove_folder_clears_stale_error(request, tmp_path):
    """Finding 5: removing a bound folder must not leave a prior invalid-
    folder error rendered."""
    registry = _registry(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-folder-path", Input).value = str(project)
        modal.query_one("#workspace-create-folder-add", Button).press()
        await pilot.pause()

        modal.query_one("#workspace-create-folder-path", Input).value = str(
            tmp_path / "missing"
        )
        modal.query_one("#workspace-create-folder-add", Button).press()
        await pilot.pause()
        error = modal.query_one("#workspace-create-error", Static)
        assert "does not exist" in str(error.renderable)

        modal.query_one("#workspace-create-folder-remove-0", Button).press()
        await pilot.pause()
        error = modal.query_one("#workspace-create-error", Static)
        assert str(error.renderable) == ""


@pytest.mark.asyncio
@private_profile_test
async def test_overlong_name_shows_inline_error_and_creates_nothing(request, tmp_path):
    """Finding 2: a name sanitize_string(raw, 100) would truncate/strip must
    be rejected inline at the boundary rather than silently mangled into the
    registry."""
    registry = _registry(tmp_path)
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-name", Input).value = "x" * 300
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
        assert app.screen is modal
        error = modal.query_one("#workspace-create-error", Static)
        assert "too long" in str(error.renderable)
        assert app.result == "unset"
    assert registry.list_workspaces() == ()


@pytest.mark.asyncio
@private_profile_test
async def test_registry_read_failure_still_mounts_usable_modal(request, tmp_path):
    """Finding 6a: next_local_workspace_identity() raising during __init__
    (list_workspaces() failing) must not crash the modal before it can even
    mount -- it falls back to an empty suggested name and shows an inline
    error so the user can still type a name and retry."""
    stub = _RaisingListWorkspacesRegistry(_registry(tmp_path))
    app = _HarnessApp(stub)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, WorkspaceCreateModal)
        name_input = modal.query_one("#workspace-create-name", Input)
        assert name_input.value == ""
        assert name_input.placeholder == "Workspace name"
        error = modal.query_one("#workspace-create-error", Static)
        assert "registry could not be read" in str(error.renderable)


@pytest.mark.asyncio
@private_profile_test
async def test_identity_failure_at_create_resets_committed_for_retry(
    request, tmp_path, monkeypatch
):
    """Finding 6b: next_local_workspace_identity() raising inside _create()
    used to run AFTER _committed was set True and OUTSIDE the try/except
    that resets it, permanently locking the Create button for the session.
    It must now reset _committed so a subsequent Create succeeds."""
    import tldw_chatbook.Widgets.workspace_create_modal as wcm_module

    registry = _registry(tmp_path)
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, WorkspaceCreateModal)

        def _raise(_registry_service):
            raise WorkspaceRegistryServiceError("boom")

        monkeypatch.setattr(wcm_module, "next_local_workspace_identity", _raise)
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
        assert app.screen is modal
        assert app.result == "unset"
        error = modal.query_one("#workspace-create-error", Static)
        assert "boom" in str(error.renderable)

        monkeypatch.undo()
        # NOTE: a second pilot.click() on the *same* button in quick
        # succession is silently dropped by Textual's own ~0.2s "-active"
        # press-effect debounce (see test_add_folder_empty_input_clears_
        # stale_error above) -- use Button.press() to bypass it.
        modal.query_one("#workspace-create-confirm", Button).press()
        await pilot.pause()
    assert isinstance(app.result, WorkspaceCreateResult)
    assert len(registry.list_workspaces()) == 1


@pytest.mark.asyncio
@private_profile_test
async def test_folder_binding_failure_keeps_modal_open_and_retries(request, tmp_path):
    """Finding 7: a per-folder add_folder_binding() failure must not
    dismiss the modal or lose the already-created workspace -- it renders
    the failure inline, and a subsequent Create press retries only the
    remaining folder(s) without creating a second workspace."""
    inner = _registry(tmp_path)
    stub = _FlakyBindRegistry(inner)
    project = tmp_path / "project"
    project.mkdir()
    app = _HarnessApp(stub)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-name", Input).value = "Video Tool"
        modal.query_one("#workspace-create-folder-path", Input).value = str(project)
        await _click_visible(pilot, "#workspace-create-folder-add")
        await pilot.pause()
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()

        assert app.screen is modal
        assert app.result == "unset"
        error = modal.query_one("#workspace-create-error", Static)
        assert "Folder does not exist" in str(error.renderable)
        assert len(inner.list_workspaces()) == 1

        stub.should_fail = False
        # NOTE: a second pilot.click() on the *same* button in quick
        # succession is silently dropped by Textual's own ~0.2s "-active"
        # press-effect debounce (see test_add_folder_empty_input_clears_
        # stale_error above) -- use Button.press() to bypass it.
        modal.query_one("#workspace-create-confirm", Button).press()
        await pilot.pause()

    result = app.result
    assert isinstance(result, WorkspaceCreateResult)
    created = inner.list_workspaces()
    assert len(created) == 1
    assert result.workspace_id == created[0].workspace_id
    assert result.bound_folders == (str(project.resolve()),)
    assert result.failed_folders == ()


@pytest.mark.asyncio
@private_profile_test
async def test_escape_after_partial_create_returns_partial_result(request, tmp_path):
    """Finding 7: cancel after a partial create is a fact, not something
    Cancel/Escape can undo -- it must deliver the partial result instead of
    None so callers still sync their workspace list."""
    inner = _registry(tmp_path)
    stub = _FlakyBindRegistry(inner)
    project = tmp_path / "project"
    project.mkdir()
    app = _HarnessApp(stub)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-name", Input).value = "Video Tool"
        modal.query_one("#workspace-create-profile-interview", Checkbox).value = True
        modal.query_one("#workspace-create-folder-path", Input).value = str(project)
        await _click_visible(pilot, "#workspace-create-folder-add")
        await pilot.pause()
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
        assert app.result == "unset"
        offer = modal.query_one("#workspace-create-profile-interview", Checkbox)
        assert offer.value is True
        assert offer.disabled is True
        offer.value = False

        await pilot.press("escape")
        await pilot.pause()

    result = app.result
    assert isinstance(result, WorkspaceCreateResult)
    assert result.name == "Video Tool"
    created = inner.list_workspaces()
    assert len(created) == 1
    assert result.workspace_id == created[0].workspace_id
    assert result.offer_profile_interview is True


@pytest.mark.asyncio
@private_profile_test
async def test_folder_with_skills_annotated_and_carried_on_result(request, tmp_path):
    registry = _registry(tmp_path)
    project = tmp_path / "project"
    skill = project / ".SKILLS" / "alpha-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\ndescription: x\n---\nB\n", encoding="utf-8")
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-folder-path", Input).value = str(project)
        await _click_visible(pilot, "#workspace-create-folder-add")
        await pilot.pause()
        rows = [
            str(s.renderable) for s in modal.query(".workspace-create-folder-locator")
        ]
        # TASK-17964: exact grammar, not merely a substring -- must read
        # "1 project skill", never the old literal "1 project skill(s)".
        assert any(
            row == f"{project.resolve()} — contains 1 project skill" for row in rows
        ), rows
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
    assert len(app.result.project_skills) == 1
    assert app.result.project_skills[0].entries[0].name == "alpha-skill"


@pytest.mark.asyncio
@private_profile_test
async def test_kill_switch_suppresses_folder_discovery_scan(
    request, tmp_path, monkeypatch
):
    """Finding 1: with the ``[skills] project_skills_prompt_enabled``
    kill-switch off, ``_add_folder`` must not scan the bound folder for
    project skills AT ALL -- "no scanning" must be literally true, not
    merely "no offer" later. Monkeypatches ``discover_project_skills`` with
    a recorder to prove the call never happens.
    """
    calls: list = []

    def _recorder(root):
        calls.append(root)
        return None

    monkeypatch.setattr("tldw_chatbook.config.get_cli_setting", lambda *a, **k: False)
    monkeypatch.setattr(
        "tldw_chatbook.Widgets.workspace_create_modal.discover_project_skills",
        _recorder,
    )

    registry = _registry(tmp_path)
    project = tmp_path / "project"
    skill = project / ".SKILLS" / "alpha-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\ndescription: x\n---\nB\n", encoding="utf-8")

    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-folder-path", Input).value = str(project)
        await _click_visible(pilot, "#workspace-create-folder-add")
        await pilot.pause()

    assert calls == []


@pytest.mark.asyncio
@private_profile_test
async def test_removed_and_rescanned_folder_clears_stale_discovery(request, tmp_path):
    """Finding 9 (Qodo review, PR #1810): a removed folder's stale
    ``_folder_discoveries`` entry must not linger -- ``_remove_folder`` has
    to pop it -- and a fresh ``_add_folder`` rescan that finds nothing
    usable (e.g. the ``.SKILLS/`` dir was deleted since the last scan) must
    CLEAR any previously-recorded entry for that same locator, not merely
    leave the old one in place (assign-or-pop, not assign-only).
    """
    registry = _registry(tmp_path)
    project = tmp_path / "project"
    skill = project / ".SKILLS" / "alpha-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\ndescription: x\n---\nB\n", encoding="utf-8")
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-folder-path", Input).value = str(project)
        await _click_visible(pilot, "#workspace-create-folder-add")
        await pilot.pause()
        rows = [
            str(s.renderable) for s in modal.query(".workspace-create-folder-locator")
        ]
        assert any(
            row == f"{project.resolve()} — contains 1 project skill" for row in rows
        ), rows

        # Remove the folder -- its discovery must be popped, not left stale.
        modal.query_one("#workspace-create-folder-remove-0", Button).press()
        await pilot.pause()
        assert modal._folder_discoveries == {}

        # Delete the .SKILLS/ dir, then re-add the SAME folder -- the fresh
        # (empty) scan must not resurrect the stale annotation.
        shutil.rmtree(project / ".SKILLS")
        modal.query_one("#workspace-create-folder-path", Input).value = str(project)
        await _click_visible(pilot, "#workspace-create-folder-add")
        await pilot.pause()
        rows = [
            str(s.renderable) for s in modal.query(".workspace-create-folder-locator")
        ]
        assert not any("project skill" in row for row in rows)

        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
    assert app.result.project_skills == ()


# ---------------------------------------------------------------------------
# TASK-17962 follow-ups
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_enter_key_on_name_input_submits_via_real_keypress(request, tmp_path):
    """The Enter-submit fast path (``Input.Submitted`` on
    ``#workspace-create-name`` -> ``_create``) driven by a REAL keypress,
    not a direct ``modal._create()`` call or a Button press -- the
    task-17961 blind-spot lesson: a synthetic call can pass while the real
    focus/keypress path is broken.
    """
    registry = _registry(tmp_path)
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, WorkspaceCreateModal)
        name_input = modal.query_one("#workspace-create-name", Input)
        # AUTO_FOCUS already targets this input on mount, but assert the
        # precondition explicitly -- the keypress must land where the user
        # would actually be typing.
        assert modal.focused is name_input
        name_input.value = "Video Tool"
        await pilot.press("enter")
        await pilot.pause()
    result = app.result
    assert isinstance(result, WorkspaceCreateResult)
    assert result.name == "Video Tool"
    assert len(registry.list_workspaces()) == 1


@pytest.mark.asyncio
@private_profile_test
async def test_real_toctou_folder_deleted_before_create_shows_inline_failure(
    request, tmp_path
):
    """A real TOCTOU race: the folder validates and is added at Add time,
    then is deleted from disk before Create actually attempts the binding
    -- ``failed_folders`` must come from the real ``add_folder_binding()``
    call raising, not a synthetic result object or a stubbed registry.
    """
    registry = _registry(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-name", Input).value = "Video Tool"
        modal.query_one("#workspace-create-folder-path", Input).value = str(project)
        await _click_visible(pilot, "#workspace-create-folder-add")
        await pilot.pause()

        # The race: the bound folder disappears between Add and Create.
        shutil.rmtree(project)

        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()

        assert app.screen is modal
        assert app.result == "unset"  # still open -- Finding 7's retry state
        error = modal.query_one("#workspace-create-error", Static)
        assert str(project.resolve()) in str(error.renderable)
        assert "does not exist" in str(error.renderable)

    # The workspace itself was created -- only the folder binding failed.
    created = registry.list_workspaces()
    assert len(created) == 1
    assert created[0].name == "Video Tool"
    assert registry.list_folder_bindings(created[0].workspace_id) == ()


@pytest.mark.asyncio
@private_profile_test
async def test_make_active_checkbox_survives_folder_add_recompose(request, tmp_path):
    """Unchecking "Switch to this workspace" via a REAL click, then adding a
    folder (which triggers ``refresh(recompose=True)``), must not silently
    reset the checkbox back to checked -- ``_stash_form_state`` is what
    preserves it across the rebuild.
    """
    registry = _registry(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        await _click_visible(pilot, "#workspace-create-make-active")
        await pilot.pause()
        assert modal.query_one("#workspace-create-make-active", Checkbox).value is False

        modal.query_one("#workspace-create-folder-path", Input).value = str(project)
        await _click_visible(pilot, "#workspace-create-folder-add")
        await pilot.pause()

        # compose() re-ran (a new folder row now exists) -- the checkbox
        # widget was rebuilt too, and must still read unchecked.
        assert modal.query(".workspace-create-folder-item")
        assert modal.query_one("#workspace-create-make-active", Checkbox).value is False


@pytest.mark.asyncio
@private_profile_test
async def test_surface_description_is_carried_onto_created_record(request, tmp_path):
    """TASK-17962 controller ruling: per-surface ``description`` provenance
    is restored -- a caller-supplied ``description`` reaches
    ``create_workspace`` verbatim, so the created record still says which
    surface it came from (the wording Console/Settings/Library each pass
    is pinned in their own handler tests / by inspection; this test pins
    the modal's own plumbing all three share).
    """
    registry = _registry(tmp_path)
    # Mirrors what Console's _create_console_workspace passes into the
    # shared modal's constructor.
    app = _HarnessApp(registry, description="Local workspace created from Console.")
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-name", Input).value = "Video Tool"
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()

    result = app.result
    assert isinstance(result, WorkspaceCreateResult)
    stored = registry.get_workspace(result.workspace_id)
    assert stored is not None
    assert stored.description == "Local workspace created from Console."


@pytest.mark.asyncio
@private_profile_test
async def test_default_description_used_when_surface_passes_none(request, tmp_path):
    """Without an explicit ``description``, the modal falls back to its own
    generic wording rather than an empty string."""
    registry = _registry(tmp_path)
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-name", Input).value = "Video Tool"
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()

    result = app.result
    assert isinstance(result, WorkspaceCreateResult)
    stored = registry.get_workspace(result.workspace_id)
    assert stored is not None
    assert stored.description == "Created from the workspace setup dialog."


# ---------------------------------------------------------------------------
# TASK-47857: a path typed into the folder field binds on Create, and Enter
# in that field adds it -- before this, both silently discarded the path.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_create_binds_a_typed_folder_path_without_add_folder(request, tmp_path):
    registry = _registry(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-name", Input).value = "Pacman Game"
        modal.query_one("#workspace-create-folder-path", Input).value = str(project)
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
    result = app.result
    assert isinstance(result, WorkspaceCreateResult)
    assert result.bound_folders == (str(project.resolve()),)
    locators = [b.locator for b in registry.list_folder_bindings(result.workspace_id)]
    assert locators == [str(project.resolve())]


@pytest.mark.asyncio
@private_profile_test
async def test_create_with_an_invalid_typed_folder_shows_error_and_creates_nothing(
    request, tmp_path
):
    registry = _registry(tmp_path)
    app = _HarnessApp(registry)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#workspace-create-name", Input).value = "Pacman Game"
        modal.query_one("#workspace-create-folder-path", Input).value = str(
            tmp_path / "missing"
        )
        await _click_visible(pilot, "#workspace-create-confirm")
        await pilot.pause()
        error = modal.query_one("#workspace-create-error", Static)
        assert "does not exist" in str(error.renderable)
        assert app.screen is modal
        assert app.result == "unset"
    assert registry.list_workspaces() == ()


@pytest.mark.asyncio
@private_profile_test
async def test_enter_in_the_folder_field_adds_the_folder(request, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    app = _HarnessApp(_registry(tmp_path))
    async with app.run_test() as pilot:
        await pilot.pause()
        modal = app.screen
        folder_input = modal.query_one("#workspace-create-folder-path", Input)
        folder_input.focus()
        await pilot.pause()
        folder_input.value = str(project)
        await pilot.press("enter")
        await pilot.pause()
        assert app.result == "unset"  # Enter adds; it does not create
        locators = [
            str(item.renderable)
            for item in modal.query(".workspace-create-folder-locator")
        ]
        assert locators == [str(project.resolve())]
        assert modal.query_one("#workspace-create-folder-path", Input).value == ""
