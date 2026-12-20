from __future__ import annotations

import asyncio
import os
import threading
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest
from textual.widgets import Button, Checkbox, Collapsible, Input, Select, Static

from Tests.app_module_patches import set_app_global
from Tests.Model_Artifacts.gguf_test_helpers import make_gguf
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.Constants import TAB_LLM
from tldw_chatbook.config import get_cli_setting
from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
    current_server_claim,
    release_server_claim,
    reserve_server_launch,
)
from tldw_chatbook.LLM_Management.llamacpp_associations import (
    LlamaCppAssociation,
    LlamaCppAssociationRepository,
)
from tldw_chatbook.LLM_Management.llamacpp_profiles import (
    LlamaCppLaunchProfileV1,
    LlamaCppProfileRepository,
    LlamaCppTuning,
)
from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository
from tldw_chatbook.Model_Artifacts import ModelArtifactService
from tldw_chatbook.UI.LLM_Management import llamacpp_setup_view as llama_setup_module
from tldw_chatbook.UI.LLM_Management.llamacpp_setup_view import LlamaCppSetupView
from tldw_chatbook.UI.LLM_Management_Window import LLMManagementWindow
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Screens import llm_screen as llm_screen_module
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.skipif(
        os.name != "posix", reason="private setup storage requires POSIX"
    ),
]


@pytest.fixture
def stores(tmp_path, monkeypatch):
    profile_path = tmp_path / "profiles.json"
    runtime_root = tmp_path / "runtimes"
    associations_root = tmp_path / "associations"
    profiles = LlamaCppProfileRepository(profile_path)
    runtimes = RuntimeRepository(runtime_root)
    setups = LlamaCppAssociationRepository(associations_root)
    service = ModelArtifactService(tmp_path / "models")

    variants = []
    for index in range(2):
        source = tmp_path / str(index)
        source.mkdir()
        gguf = source / "same-name.gguf"
        gguf.write_bytes(make_gguf(architecture="llama", name=f"Fixture {index}"))
        ref = service.import_local_gguf(gguf).reference
        service.activate(ref)
        executable = source / "llama-server"
        executable.write_text(f"#!/bin/sh\nexit {index}\n")
        executable.chmod(0o700)
        runtime = runtimes.register_custom(
            executable, expected_revision=runtimes.load().revision
        )
        use = runtimes.resolve_for_launch(runtime)
        try:
            runtimes.store_probe(
                use,
                "b42",
                ("--ctx-size",),
                expected_revision=runtimes.load().revision,
            )
        finally:
            use.close()
        variants.append((ref, runtime))
    first, second = variants
    profile = LlamaCppLaunchProfileV1(
        str(uuid4()), "Small context", LlamaCppTuning(context_size=2048)
    )
    profiles.save(profile, expected_revision=0)
    runtimes.select_next(first[1], expected_revision=runtimes.load().revision)
    monkeypatch.setattr(
        llama_setup_module, "LlamaCppProfileRepository", lambda: profiles
    )
    monkeypatch.setattr(llama_setup_module, "RuntimeRepository", lambda: runtimes)
    import tldw_chatbook.LLM_Management.llamacpp_associations as associations

    association_repository = LlamaCppAssociationRepository
    monkeypatch.setattr(
        associations,
        "LlamaCppAssociationRepository",
        lambda: association_repository(associations_root),
    )

    def no_splash(section, key=None, default=None):
        if section == "splash_screen" and key == "enabled":
            return False
        return get_cli_setting(section, key, default)

    async def probe_down(*_args, **_kwargs):
        return False

    set_app_global(monkeypatch, "get_cli_setting", no_splash)
    monkeypatch.setattr(llm_screen_module, "_probe_local_server", probe_down)
    return service, profiles, runtimes, setups, profile, first, second


async def _until(check):
    async with asyncio.timeout(12):
        while not check():  # noqa: ASYNC110 - wait for mounted state and workers
            await asyncio.sleep(0.04)


@asynccontextmanager
async def _open_lab(monkeypatch, service, model):
    from tldw_chatbook.UI import LLM_Management_Window as window_module

    monkeypatch.setattr(window_module, "managed_service", lambda: service)
    app = _build_test_app()
    async with app.run_test(size=(100, 36)) as pilot:
        await _until(lambda: app._ui_ready)
        await app.handle_screen_navigation(NavigateToScreen(TAB_LLM))
        await _until(lambda: bool(app.screen.query(LLMManagementWindow)))
        window = app.screen.query_one(LLMManagementWindow)
        await _until(lambda: bool(window.query("#llamacpp-association-status")))
        mode = window.query_one("#llamacpp-gguf-source-mode", Select)
        select = window.query_one("#llamacpp-gguf-managed-select", Select)
        await _until(lambda: not select.disabled)
        mode.value = "managed"
        select.value = model
        await _until(lambda: window._selected_llamacpp_managed_ref() == model)
        panel = window.query_one("#llamacpp-associations", Collapsible)
        await _until(
            lambda: (
                panel.is_mounted
                and panel.screen is app.screen
                and all(node.display for node in panel.ancestors_with_self)
            )
        )
        panel.collapsed = False
        remember = panel.query_one("#llamacpp-association-remember", Button)
        setup = window.query_one(LlamaCppSetupView)
        profile_select = setup.query_one("#llamacpp-profile-select", Select)
        try:
            await _until(
                lambda: (
                    not remember.disabled
                    and not profile_select.disabled
                    and setup.runtime_controls().available_revision is not None
                )
            )
        except TimeoutError:
            pytest.fail(
                f"Saved setups did not settle. {_status(panel)} "
                f"Profiles disabled={profile_select.disabled}; "
                f"runtime revision={setup.runtime_controls().available_revision}; "
                f"Lab view={window.active_view}, panel visible={panel._visible()}",
                pytrace=False,
            )
        yield app, pilot, window, panel


async def _confirm(app, panel, yes=True):
    try:
        await _until(lambda: isinstance(app.screen, ConfirmationDialog))
    except TimeoutError:
        pytest.fail(f"Confirmation did not open. {_status(panel)}", pytrace=False)
    await _until(lambda: bool(app.screen.query("#confirm-button")))
    app.screen.query_one("#confirm-button" if yes else "#cancel-button", Button).press()
    await _until(lambda: not isinstance(app.screen, ConfirmationDialog))


def _status(panel):
    return str(panel.query_one("#llamacpp-association-status", Static).renderable)


@pytest.mark.asyncio
async def test_remember_restart_and_recall_exact_profile_and_runtime(
    stores, monkeypatch
):
    service, profiles, runtimes, setups, profile, first, second = stores
    async with _open_lab(monkeypatch, service, first[0]) as (app, pilot, window, panel):
        tuning = window.query_one("#llamacpp-profile-select", Select)
        tuning.value = profile.profile_id
        field = window.query_one("#llamacpp-context-size", Input)
        await _until(lambda: field.value == "2048")
        panel.query_one("#llamacpp-association-runtime", Checkbox).value = True
        button = panel.query_one("#llamacpp-association-remember", Button)
        button.scroll_visible(animate=False)
        button.focus()
        await _until(lambda: button.has_focus)
        await pilot.press("enter")
        await _until(lambda: "Setup remembered" in _status(panel))
        assert setups.load().associations == (
            LlamaCppAssociation(first[0], profile.profile_id, first[1]),
        )
        assert current_server_claim(app, "llamacpp") is None
        await _until(lambda: not button.has_class("-active"))
        button.press()
        await _confirm(app, panel, yes=False)
        await _until(lambda: not button.disabled)
        assert setups.load().revision == 1

    profiles.save(
        LlamaCppLaunchProfileV1(
            profile.profile_id, "Renamed profile", LlamaCppTuning(context_size=3072)
        ),
        expected_revision=profiles.load().revision,
    )
    runtimes.select_next(second[1], expected_revision=runtimes.load().revision)
    async with _open_lab(monkeypatch, service, second[0]) as (
        app,
        _pilot,
        window,
        panel,
    ):
        recall = panel.query_one("#llamacpp-association-recall", Button)
        assert recall.disabled
        field = window.query_one("#llamacpp-context-size", Input)
        field.value = "4096"
        window.query_one("#llamacpp-gguf-managed-select", Select).value = first[0]
        await _until(lambda: not recall.disabled)
        assert field.value == "4096"
        assert "Renamed profile" in _status(panel)
        recall.press()
        await _confirm(app, panel, yes=False)
        await _until(lambda: not recall.disabled)
        assert field.value == "4096" and runtimes.load().selected == second[1]

        await _until(lambda: not recall.has_class("-active"))
        claim = reserve_server_launch(app, "llamacpp", authority="Managed GGUF")
        assert claim is not None
        claim._runtime_ref = second[1]
        claim._launch_preview = "Captured launch"
        try:
            recall.press()
            await _confirm(app, panel)
            await _until(lambda: "Setup recalled for next Start" in _status(panel))
            assert window.llamacpp_runtime_controls().selected_ref() == first[1]
            assert field.value == "3072" and runtimes.load().selected == first[1]
            assert current_server_claim(app, "llamacpp") is claim
            assert claim._runtime_ref == second[1]
            assert claim._launch_preview == "Captured launch"
        finally:
            assert release_server_claim(app, "llamacpp", claim)
        launch = window.llamacpp_launch_options()
        assert launch.runtime_ref == first[1]
        assert ("--ctx-size", "3072") in tuple(
            zip(launch.additional_args, launch.additional_args[1:], strict=False)
        )
        assert window.gguf_source_snapshot("llamacpp").managed_ref == first[0]


@pytest.mark.asyncio
async def test_unresolved_row_can_be_forgotten_and_defaults_keep_current_runtime(
    stores, monkeypatch
):
    service, profiles, runtimes, setups, profile, first, second = stores
    saved = setups.remember(
        LlamaCppAssociation(first[0], None, None), expected_revision=0
    )
    setups.remember(
        LlamaCppAssociation(second[0], str(uuid4()), None),
        expected_revision=saved.revision,
    )
    service.delete(second[0])
    async with _open_lab(monkeypatch, service, first[0]) as (
        app,
        _pilot,
        window,
        panel,
    ):
        field = window.query_one("#llamacpp-context-size", Input)
        field.value = "2048"
        before = runtimes.load()
        recall = panel.query_one("#llamacpp-association-recall", Button)
        await _until(lambda: not recall.disabled)
        await _pilot.pause()
        recall.press()
        await _confirm(app, panel)
        await _until(lambda: field.value == "")
        assert runtimes.load() == before
        mode = window.query_one("#llamacpp-gguf-source-mode", Select)
        mode.value = "external"
        await _until(lambda: recall.disabled)
        assert panel.query_one("#llamacpp-association-remember", Button).disabled
        orphan = panel.query_one("#llamacpp-association-model", Select)
        orphan.value = second[0]
        await _until(lambda: "Unavailable: model, profile" in _status(panel))
        panel.query_one("#llamacpp-association-forget", Button).press()
        await _confirm(app, panel)
        await _until(lambda: "Setup forgotten" in _status(panel))
        assert setups.load().find(second[0]) is None
        assert setups.load().find(first[0]) is not None
        assert profiles.load().profiles == (profile,)
        assert runtimes.load() == before
        with service.acquire(first[0]) as lease:
            assert lease.handle.root == first[0]


@pytest.mark.asyncio
async def test_recall_discards_source_change_and_runtime_cas_failure(
    stores, monkeypatch
):
    service, _profiles, runtimes, setups, profile, first, second = stores
    setups.remember(
        LlamaCppAssociation(first[0], profile.profile_id, second[1]),
        expected_revision=0,
    )
    release = threading.Event()
    async with _open_lab(monkeypatch, service, first[0]) as (
        app,
        _pilot,
        window,
        panel,
    ):
        field = window.query_one("#llamacpp-context-size", Input)
        field.value = "4096"
        recall = panel.query_one("#llamacpp-association-recall", Button)
        await _until(lambda: not recall.disabled)
        await _pilot.pause()
        started = threading.Event()
        original = panel._read_owners

        def held(include_runtime):
            result = original(include_runtime)
            started.set()
            assert release.wait(8)
            return result

        try:
            with monkeypatch.context() as patch:
                patch.setattr(panel, "_read_owners", held)
                recall.press()
                assert await asyncio.to_thread(started.wait, 8)
                window.query_one(
                    "#llamacpp-gguf-managed-select", Select
                ).value = second[0]
                await _until(
                    lambda: window._selected_llamacpp_managed_ref() == second[0]
                )
                release.set()
                await _until(lambda: not panel.recalling)
        finally:
            release.set()
        assert field.value == "4096" and runtimes.load().selected == first[1]
        assert not isinstance(app.screen, ConfirmationDialog)

        window.query_one("#llamacpp-gguf-managed-select", Select).value = first[0]
        await _until(lambda: not recall.disabled)
        select = runtimes.select_next

        def competing_writer(ref, *, expected_revision, publication_scope):
            select(first[1], expected_revision=expected_revision)
            return select(
                ref,
                expected_revision=expected_revision,
                publication_scope=publication_scope,
            )

        monkeypatch.setattr(runtimes, "select_next", competing_writer)
        recall.press()
        await _confirm(app, panel)
        await _until(lambda: not panel.recalling)
        assert field.value == "4096" and runtimes.load().selected == first[1]
        assert "changed" in _status(panel).casefold()
