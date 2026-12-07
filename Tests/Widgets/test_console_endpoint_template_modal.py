"""Component tests for the Console "New endpoint from template" modal (ADR-343)."""

import os
import threading
import tomllib
from pathlib import Path

import pytest
from textual.widgets import Button, Input, Static

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from tldw_chatbook import config as config_module
from tldw_chatbook.Chat.custom_endpoint_registry import load_custom_endpoints
from tldw_chatbook.Widgets.Console.console_endpoint_template_modal import (
    ConsoleEndpointTemplateModal,
)


class _TemplateModalHarness(ConsolidatedCSSApp):
    """StyledModalHarness-equivalent minimal host for the template modal."""

    CSS = """
    Screen {
        layout: vertical;
    }
    """
    CSS_PATH = str(
        Path(__file__).resolve().parents[2]
        / "tldw_chatbook"
        / "css"
        / "tldw_cli_modular.tcss"
    )

    def __init__(self, app_config: dict) -> None:
        super().__init__()
        self.app_config = app_config
        self.created_provider_id: str | None = None

    def on_console_endpoint_template_modal_endpoint_created(
        self, event: ConsoleEndpointTemplateModal.EndpointCreated
    ) -> None:
        self.created_provider_id = event.provider_id


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_creates_entry_and_dismisses_with_id(
    request, tmp_path, monkeypatch
):
    # app_config fixtures follow Tests/UI/test_console_session_settings.py's
    # tmp-path config pattern (isolate_config style)
    # Select the private profile before import; recovery ownership is source-bound.
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    config_module.load_settings(force_reload=True)
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    try:
        app = _TemplateModalHarness(app_config={})
        async with app.run_test(size=(100, 40)) as pilot:
            modal = ConsoleEndpointTemplateModal(
                app_config=app.app_config,
                providers_models={"llama_cpp": ["model-a"]},
                template_provider="llama_cpp",
            )
            await app.push_screen(modal)
            await pilot.click("#endpoint-template-name")
            await pilot.press(*"GPU box")
            await pilot.click("#endpoint-template-url")
            # pilot.press types nothing for multi-char strings (char-less Key
            # events), so unpack the URL into single-character keys.
            await pilot.press("ctrl+a", *"http://192.168.1.9:8080")
            await pilot.click("#endpoint-template-create")
            await pilot.pause()
        assert app.created_provider_id == "custom-ep:gpu-box"
        entry = load_custom_endpoints(app.app_config)["gpu-box"]
        assert entry.family == "llama_cpp"
        assert entry.base_url == "http://192.168.1.9:8080"
        # The [custom_endpoints.<slug>] section round-trips through the real
        # (unmonkeypatched) atomic writer into the temp config file itself.
        raw = tomllib.loads(config_path.read_text())
        assert raw["custom_endpoints"]["gpu-box"] == {
            "display_name": "GPU box",
            "family": "llama_cpp",
            "base_url": "http://192.168.1.9:8080",
            "models": ["model-a"],
            "created_from": "llama_cpp",
        }
    finally:
        config_module.load_settings(force_reload=True)
        config_module.load_cli_config_and_ensure_existence(force_reload=True)


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_shows_validation_inline(request, tmp_path):
    # app_config fixtures follow Tests/UI/test_console_session_settings.py's
    # tmp-path config pattern (isolate_config style)
    app = _TemplateModalHarness(app_config={})
    async with app.run_test(size=(100, 40)) as pilot:
        modal = ConsoleEndpointTemplateModal(
            app_config=app.app_config,
            providers_models={"llama_cpp": ["model-a"]},
            template_provider="llama_cpp",
        )
        await app.push_screen(modal)
        await pilot.click("#endpoint-template-name")
        await pilot.press(*"GPU box")
        await pilot.click("#endpoint-template-url")
        # Unpacked for the same multi-char press limitation as above.
        await pilot.press("ctrl+a", *"ftp://192.168.1.9:8080")
        error = app.screen.query_one("#endpoint-template-error", Static)
        # TASK-40300 review M1: the endpoint contract's own reason.
        assert "Start the address with http:// or https://" in error.renderable
        create = app.screen.query_one("#endpoint-template-create", Button)
        assert create.disabled is True
        assert app.created_provider_id is None
        assert load_custom_endpoints(app.app_config) == {}


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_surfaces_slug_exhaustion_inline(
    request, tmp_path, monkeypatch
):
    # Every derivable slug for the name is taken: Create must surface the
    # collision inline (error-banner pattern) instead of persisting an
    # entry that overwrites an existing slug's config section.
    # Select the private profile before import; recovery ownership is source-bound.
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    config_module.load_settings(force_reload=True)
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    try:
        # gpu-box plus gpu-box-2 .. gpu-box-9999: exhausts bare base and
        # every suffixed candidate through the 4-digit suffix search.
        squatted = {"gpu-box"} | {f"gpu-box-{n}" for n in range(2, 10000)}
        app_config = {
            "custom_endpoints": {
                slug: {
                    "display_name": "Squatter",
                    "family": "llama_cpp",
                    "base_url": "http://127.0.0.1:8080",
                }
                for slug in squatted
            }
        }
        app = _TemplateModalHarness(app_config=app_config)
        async with app.run_test(size=(100, 40)) as pilot:
            modal = ConsoleEndpointTemplateModal(
                app_config=app.app_config,
                providers_models={"llama_cpp": ["model-a"]},
                template_provider="llama_cpp",
            )
            await app.push_screen(modal)
            await pilot.click("#endpoint-template-name")
            await pilot.press(*"GPU box")
            await pilot.click("#endpoint-template-create")
            await pilot.pause()
            error = app.screen.query_one("#endpoint-template-error", Static)
            assert "already in use" in str(error.renderable)
            assert error.display is True
            # Create stays usable (retry with another name) and no entry
            # was persisted -- the modal is still up and the file untouched.
            create = app.screen.query_one("#endpoint-template-create", Button)
            assert create.disabled is False
        assert app.created_provider_id is None
        assert "custom_endpoints" not in tomllib.loads(config_path.read_text())
    finally:
        config_module.load_settings(force_reload=True)
        config_module.load_cli_config_and_ensure_existence(force_reload=True)


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_hides_error_banner_on_untouched_blank_form(
    request, tmp_path
):
    """H8: at mount the blank template is invalid (no name, no URL) but the
    form is untouched -- Create is disabled from the first frame while the
    error banner stays hidden instead of scolding the untouched form."""
    app = _TemplateModalHarness(app_config={})
    async with app.run_test(size=(100, 40)) as pilot:
        modal = ConsoleEndpointTemplateModal(
            app_config=app.app_config,
            providers_models={},
        )
        await app.push_screen(modal)
        await pilot.pause()
        error = app.screen.query_one("#endpoint-template-error", Static)
        assert error.display is False
        create = app.screen.query_one("#endpoint-template-create", Button)
        assert create.disabled is True


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_shows_error_banner_after_first_edit(request, tmp_path):
    """Once the user edits a field, the same invalid state surfaces the
    banner (validation feedback begins with interaction)."""
    app = _TemplateModalHarness(app_config={})
    async with app.run_test(size=(100, 40)) as pilot:
        modal = ConsoleEndpointTemplateModal(
            app_config=app.app_config,
            providers_models={},
        )
        await app.push_screen(modal)
        await pilot.pause()
        await pilot.click("#endpoint-template-name")
        await pilot.press("G")
        await pilot.pause()
        error = app.screen.query_one("#endpoint-template-error", Static)
        assert error.display is True
        # TASK-40300 review M1: the endpoint contract's own reason.
        assert str(error.renderable) == "Enter an endpoint URL."
        create = app.screen.query_one("#endpoint-template-create", Button)
        assert create.disabled is True


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_from_entry_preselects_same_family_starter(
    request, tmp_path
):
    """H5: opened with template_provider=custom-ep:X, the active template is
    the synthetic same-family starter (entry's family, blank name, blank URL
    -- a second server, not the family default and not a copy of X), placed
    immediately before X's '(duplicate)' option, which stays selectable."""
    from textual.widgets import OptionList, Select

    app_config = {
        "custom_endpoints": {
            "gpu": {
                "display_name": "GPU llama",
                "family": "llama_cpp",
                "base_url": "http://192.168.1.5:8080",
                "models": ["model-a"],
            }
        }
    }
    app = _TemplateModalHarness(app_config=app_config)
    async with app.run_test(size=(100, 40)) as pilot:
        modal = ConsoleEndpointTemplateModal(
            app_config=app.app_config,
            providers_models={},
            template_provider="custom-ep:gpu",
        )
        await app.push_screen(modal)
        await pilot.pause()

        url = app.screen.query_one("#endpoint-template-url", Input)
        assert url.value == ""
        family = app.screen.query_one("#endpoint-template-family", Select)
        assert family.value == "llama_cpp"
        name = app.screen.query_one("#endpoint-template-name", Input)
        assert name.value == ""
        models = app.screen.query_one("#endpoint-template-models", Input)
        assert models.value == ""

        picker = app.screen.query_one("#endpoint-template-picker", OptionList)
        labels = [str(option.prompt) for option in picker.options]
        duplicate_index = next(
            index
            for index, label in enumerate(labels)
            if "GPU llama (duplicate)" in label
        )
        assert "Same family (llama.cpp) — new URL" in labels[duplicate_index - 1]
        assert picker.highlighted == duplicate_index - 1


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_builtin_template_provider_unchanged(request, tmp_path):
    """A built-in template_provider keeps the plain prefill behavior: no
    synthetic starter is inserted and the family default URL prefills."""
    from textual.widgets import OptionList

    app = _TemplateModalHarness(app_config={})
    async with app.run_test(size=(100, 40)) as pilot:
        modal = ConsoleEndpointTemplateModal(
            app_config=app.app_config,
            providers_models={"llama_cpp": ["model-a"]},
            template_provider="llama_cpp",
        )
        await app.push_screen(modal)
        await pilot.pause()

        url = app.screen.query_one("#endpoint-template-url", Input)
        assert url.value == "http://127.0.0.1:9099"
        picker = app.screen.query_one("#endpoint-template-picker", OptionList)
        labels = [str(option.prompt) for option in picker.options]
        assert not any("Same family" in label for label in labels)


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_llama_url_placeholder_explains_both_defaults(
    request, tmp_path
):
    """H4: the llama family's URL placeholder explains the prefill/default
    split instead of quoting a port the prefill does not use."""
    from textual.widgets import Select

    app = _TemplateModalHarness(app_config={})
    async with app.run_test(size=(100, 40)) as pilot:
        modal = ConsoleEndpointTemplateModal(
            app_config=app.app_config,
            providers_models={},
            template_provider="llama_cpp",
        )
        await app.push_screen(modal)
        await pilot.pause()
        url = app.screen.query_one("#endpoint-template-url", Input)
        assert url.value == "http://127.0.0.1:9099"
        assert url.placeholder == "llama-server default :8080 · Chatbook default :9099"

        # Switching family re-renders the explanatory placeholder per family.
        family = app.screen.query_one("#endpoint-template-family", Select)
        family.value = "openai_compatible"
        await pilot.pause()
        assert url.placeholder == "http://127.0.0.1:8080"


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_prefill_filters_placeholder_model_sentinels(
    request, tmp_path
):
    """CE-004: the app's model placeholder sentinels (None/null spellings a
    configured model list may carry) are not models -- a template seeded from
    the provider's configured list must not prefill them into the Models
    field (the UAT captured Models prefilled with the literal string None)."""
    app = _TemplateModalHarness(app_config={})
    async with app.run_test(size=(100, 40)) as pilot:
        modal = ConsoleEndpointTemplateModal(
            app_config=app.app_config,
            providers_models={"llama_cpp": ["None", "null", "model-a"]},
            template_provider="llama_cpp",
        )
        await app.push_screen(modal)
        await pilot.pause()

        models = app.screen.query_one("#endpoint-template-models", Input)
        assert models.value == "model-a"


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_parsed_models_drop_placeholder_entries(
    request, tmp_path, monkeypatch
):
    """CE-004: manually entered placeholder model ids parse to nothing -- a
    models input of 'None, real-model' must persist only the real model
    instead of writing models = ["None", ...] into the registry entry."""
    # Select the private profile before import; recovery ownership is source-bound.
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    config_module.load_settings(force_reload=True)
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    try:
        app = _TemplateModalHarness(app_config={})
        async with app.run_test(size=(100, 40)) as pilot:
            modal = ConsoleEndpointTemplateModal(
                app_config=app.app_config,
                providers_models={"llama_cpp": ["model-a"]},
                template_provider="llama_cpp",
            )
            await app.push_screen(modal)
            await pilot.click("#endpoint-template-name")
            await pilot.press(*"GPU box")
            await pilot.click("#endpoint-template-models")
            await pilot.press("ctrl+a", *"None, real-model")
            await pilot.click("#endpoint-template-create")
            await pilot.pause()

        assert app.created_provider_id == "custom-ep:gpu-box"
        entry = load_custom_endpoints(app.app_config)["gpu-box"]
        assert entry.models == ("real-model",)
        raw = tomllib.loads(config_path.read_text())
        assert raw["custom_endpoints"]["gpu-box"]["models"] == ["real-model"]
    finally:
        config_module.load_settings(force_reload=True)
        config_module.load_cli_config_and_ensure_existence(force_reload=True)


async def _activate_duplicate_option(pilot, app, label_fragment: str) -> None:
    """Highlight and commit the picker option whose label contains the
    fragment (H5: opening from an entry now preselects the same-family
    starter, so a true duplicate is an explicit picker choice)."""
    from textual.widgets import OptionList

    picker = app.screen.query_one("#endpoint-template-picker", OptionList)
    picker.focus()
    index = next(
        index
        for index, option in enumerate(picker.options)
        if label_fragment in str(option.prompt)
    )
    picker.highlighted = index
    await pilot.press("enter")
    await pilot.pause()


def _registry_section() -> dict:
    """A valid raw ``[custom_endpoints.<slug>]`` table for fake loads."""
    return {
        "display_name": "Competitor",
        "family": "llama_cpp",
        "base_url": "http://127.0.0.1:8080",
    }


def _conflict_result() -> "config_module.ConfigMutationResult":
    """A locked-snapshot precondition abort (slug taken under the lock)."""
    return config_module.ConfigMutationResult(
        False, False, None, conflict=True, conflict_reason="identity_changed"
    )


def _saved_result() -> "config_module.ConfigMutationResult":
    return config_module.ConfigMutationResult(True, True, None)


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_rederives_slug_when_concurrent_create_takes_it(
    request,
    monkeypatch,
):
    """A competing same-process create that commits the derived slug under
    the config writer lock must not be overwritten: the create-only write
    aborts with a collision and the slug is re-derived for a retry."""
    import tldw_chatbook.Widgets.Console.console_endpoint_template_modal as modal_module

    saved_mutations = []
    write_results = [_conflict_result(), _saved_result()]

    def fake_apply(section_values, **_kwargs):
        # First create-only write collides (a competitor committed
        # "gpu-box" under the lock); the retry for the re-derived slug
        # succeeds.
        saved_mutations.append(section_values)
        return write_results.pop(0)

    monkeypatch.setattr(modal_module, "load_custom_endpoints", lambda _cfg: {})
    monkeypatch.setattr(
        modal_module, "apply_settings_mutation_to_cli_config", fake_apply
    )
    app = _TemplateModalHarness(app_config={})
    async with app.run_test(size=(100, 40)) as pilot:
        modal = ConsoleEndpointTemplateModal(
            app_config=app.app_config,
            providers_models={"llama_cpp": ["model-a"]},
            template_provider="llama_cpp",
        )
        await app.push_screen(modal)
        await pilot.click("#endpoint-template-name")
        await pilot.press(*"GPU box")
        await pilot.click("#endpoint-template-create")
        await pilot.pause()

    # The successful write went to a re-derived slug, not the collided one.
    assert [list(mutation) for mutation in saved_mutations] == [
        ["custom_endpoints.gpu-box"],
        ["custom_endpoints.gpu-box-2"],
    ]
    assert app.created_provider_id == "custom-ep:gpu-box-2"
    assert "gpu-box-2" in load_custom_endpoints(app.app_config)


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_surfaces_in_use_error_when_rederive_attempts_exhaust(
    request,
    monkeypatch,
):
    """When every bounded re-derivation attempt collides with a concurrent
    create, Create surfaces the inline name-in-use error and writes nothing
    (not the generic save-failure copy)."""
    import tldw_chatbook.Widgets.Console.console_endpoint_template_modal as modal_module

    saved_mutations = []

    def fake_apply(section_values, **_kwargs):
        # Every create-only write collides: a competitor keeps committing
        # each derived slug under the lock.
        saved_mutations.append(section_values)
        return _conflict_result()

    monkeypatch.setattr(modal_module, "load_custom_endpoints", lambda _cfg: {})
    monkeypatch.setattr(
        modal_module, "apply_settings_mutation_to_cli_config", fake_apply
    )
    app = _TemplateModalHarness(app_config={})
    async with app.run_test(size=(100, 40)) as pilot:
        modal = ConsoleEndpointTemplateModal(
            app_config=app.app_config,
            providers_models={"llama_cpp": ["model-a"]},
            template_provider="llama_cpp",
        )
        await app.push_screen(modal)
        await pilot.click("#endpoint-template-name")
        await pilot.press(*"GPU box")
        await pilot.click("#endpoint-template-create")
        await pilot.pause()
        # Still mounted, error banner carries the in-use copy, Create usable.
        error = app.screen.query_one("#endpoint-template-error", Static)
        assert "already in use" in str(error.renderable)
        create = app.screen.query_one("#endpoint-template-create", Button)
        assert create.disabled is False

    # All three bounded attempts collided and nothing was persisted.
    assert [list(mutation) for mutation in saved_mutations] == [
        ["custom_endpoints.gpu-box"],
        ["custom_endpoints.gpu-box-2"],
        ["custom_endpoints.gpu-box-3"],
    ]
    assert app.created_provider_id is None


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_does_not_overwrite_disk_entry_missing_from_stale_view(
    request, tmp_path, monkeypatch
):
    """A competitor entry committed to disk after this modal's in-memory view
    was built must survive Create: the write shares the config writer lock,
    so the occupied section aborts the mutation and the slug re-derives
    instead of replacing the competitor's URL/models/credentials."""
    # Select the private profile before import; recovery ownership is source-bound.
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    config_module.load_settings(force_reload=True)
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    try:
        # The competitor commits "gpu-box" to the real config file; the
        # modal's in-memory app_config below stays stale (empty), exactly
        # like a create racing a writer whose commit is not mirrored into
        # this mapping.
        assert config_module.save_settings_to_cli_config(
            {
                "custom_endpoints": {
                    "gpu-box": {
                        "display_name": "Competitor",
                        "family": "llama_cpp",
                        "base_url": "http://127.0.0.1:8080",
                    }
                }
            }
        )
        app = _TemplateModalHarness(app_config={})
        async with app.run_test(size=(100, 40)) as pilot:
            modal = ConsoleEndpointTemplateModal(
                app_config=app.app_config,
                providers_models={"llama_cpp": ["model-a"]},
                template_provider="llama_cpp",
            )
            await app.push_screen(modal)
            await pilot.click("#endpoint-template-name")
            await pilot.press(*"GPU box")
            await pilot.click("#endpoint-template-create")
            await pilot.pause()

        raw = tomllib.loads(config_path.read_text())
        # The competitor's section is intact and ours went to a fresh slug.
        assert raw["custom_endpoints"]["gpu-box"]["display_name"] == "Competitor"
        assert raw["custom_endpoints"]["gpu-box-2"]["display_name"] == "GPU box"
        assert app.created_provider_id == "custom-ep:gpu-box-2"
    finally:
        config_module.load_settings(force_reload=True)
        config_module.load_cli_config_and_ensure_existence(force_reload=True)


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_create_runs_registry_derivation_off_the_event_loop(
    request,
    monkeypatch,
):
    """Registry loading and slug derivation during Create run in a worker
    thread (asyncio.to_thread), never on the UI event loop -- a registry
    with thousands of occupied slugs must not freeze the modal's controls."""
    import tldw_chatbook.Widgets.Console.console_endpoint_template_modal as modal_module

    loads_on_main_thread = []

    def fake_load(_app_config):
        loads_on_main_thread.append(
            threading.current_thread() is threading.main_thread()
        )
        return {}

    monkeypatch.setattr(modal_module, "load_custom_endpoints", fake_load)
    monkeypatch.setattr(
        modal_module,
        "apply_settings_mutation_to_cli_config",
        lambda _section_values, **_kwargs: _saved_result(),
    )
    app = _TemplateModalHarness(app_config={})
    async with app.run_test(size=(100, 40)) as pilot:
        modal = ConsoleEndpointTemplateModal(
            app_config=app.app_config,
            providers_models={"llama_cpp": ["model-a"]},
            template_provider="llama_cpp",
        )
        await app.push_screen(modal)
        await pilot.click("#endpoint-template-name")
        await pilot.press(*"GPU box")
        await pilot.click("#endpoint-template-create")
        await pilot.pause()

    assert app.created_provider_id == "custom-ep:gpu-box"
    # Modal init loads on the UI thread; Create's derivation load must not.
    assert loads_on_main_thread[0] is True
    assert any(entry is False for entry in loads_on_main_thread[1:])


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_duplicate_carries_env_ref_and_copy_name(
    request, tmp_path, monkeypatch
):
    """Duplicating an existing entry copies the credential *reference*
    (api_key_env, never the stored api_key) and prefills the display name
    suffixed ' (copy)' (spec: creation-from-template decision)."""
    # Select the private profile before import; recovery ownership is source-bound.
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    config_module.load_settings(force_reload=True)
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    try:
        app_config = {
            "custom_endpoints": {
                "paid": {
                    "display_name": "Paid",
                    "family": "openai_compatible",
                    "base_url": "https://api.example.com/v1",
                    "api_key_env": "PAID_KEY",
                    "api_key": "stored-secret",
                    "models": ["m1"],
                }
            }
        }
        app = _TemplateModalHarness(app_config=app_config)
        async with app.run_test(size=(100, 40)) as pilot:
            modal = ConsoleEndpointTemplateModal(
                app_config=app.app_config,
                providers_models={},
                template_provider="custom-ep:paid",
            )
            await app.push_screen(modal)
            await _activate_duplicate_option(pilot, app, "Paid (duplicate)")
            # The duplicate template prefills the display name with (copy).
            name = app.screen.query_one("#endpoint-template-name", Input)
            assert name.value == "Paid (copy)"
            await pilot.click("#endpoint-template-create")
            await pilot.pause()

        assert app.created_provider_id == "custom-ep:paid-copy"
        # The stored secret never crosses over; the env reference does.
        raw = tomllib.loads(config_path.read_text())
        duplicated = raw["custom_endpoints"]["paid-copy"]
        assert duplicated["api_key_env"] == "PAID_KEY"
        assert "api_key" not in duplicated
        assert duplicated["display_name"] == "Paid (copy)"
        assert duplicated["base_url"] == "https://api.example.com/v1"
        assert duplicated["created_from"] == "custom-ep:paid"
        # The in-memory mirror keeps the credential reference too, so the
        # opener's readiness/credential resolution sees it without a reload.
        assert (
            load_custom_endpoints(app.app_config)["paid-copy"].api_key_env == "PAID_KEY"
        )
    finally:
        config_module.load_settings(force_reload=True)
        config_module.load_cli_config_and_ensure_existence(force_reload=True)


@pytest.mark.asyncio
@private_profile_test
async def test_template_modal_duplicate_prefill_respects_display_name_limit(
    request, tmp_path, monkeypatch
):
    """Duplicating an entry named at the 80-character maximum must prefill a
    still-valid duplicate name: the source is truncated to reserve the
    seven-character ' (copy)' suffix instead of leaving Create disabled."""
    # Select the private profile before import; recovery ownership is source-bound.
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    config_module.load_settings(force_reload=True)
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    try:
        app_config = {
            "custom_endpoints": {
                "long": {
                    # Valid at exactly the registry's 80-char maximum.
                    "display_name": "L" * 80,
                    "family": "openai_compatible",
                    "base_url": "https://api.example.com/v1",
                }
            }
        }
        app = _TemplateModalHarness(app_config=app_config)
        async with app.run_test(size=(100, 40)) as pilot:
            modal = ConsoleEndpointTemplateModal(
                app_config=app.app_config,
                providers_models={},
                template_provider="custom-ep:long",
            )
            await app.push_screen(modal)
            await _activate_duplicate_option(pilot, app, "(duplicate)")
            name = app.screen.query_one("#endpoint-template-name", Input)
            # 73 truncated source chars + " (copy)" = exactly 80.
            assert name.value == "L" * 73 + " (copy)"
            create = app.screen.query_one("#endpoint-template-create", Button)
            assert create.disabled is False
            await pilot.click("#endpoint-template-create")
            await pilot.pause()

        assert app.created_provider_id == "custom-ep:" + "l" * 64
        raw = tomllib.loads(config_path.read_text())
        duplicated = raw["custom_endpoints"]["l" * 64]
        assert duplicated["display_name"] == "L" * 73 + " (copy)"
        assert duplicated["base_url"] == "https://api.example.com/v1"
    finally:
        config_module.load_settings(force_reload=True)
        config_module.load_cli_config_and_ensure_existence(force_reload=True)


@pytest.mark.asyncio
async def test_endpoint_template_modal_scroll_body_and_single_mount_generation():
    """TASK-45500.5 (F-07): form body lives inside VerticalScroll, actions stay
    docked outside it, and on_mount does not double-bump _safe_mount_generation."""
    from textual.containers import VerticalScroll

    app = _TemplateModalHarness(app_config={})
    async with app.run_test(size=(80, 24)) as pilot:
        modal = ConsoleEndpointTemplateModal(
            app_config=app.app_config,
            providers_models={},
        )
        await app.push_screen(modal)
        await pilot.pause()

        body = modal.query_one("#endpoint-template-body")
        assert isinstance(body, VerticalScroll)
        actions = modal.query_one(".console-endpoint-template-actions")
        assert body not in actions.ancestors
        error = modal.query_one("#endpoint-template-error", Static)
        assert body not in error.ancestors
        assert error.display is False
        assert modal._safe_mount_generation == 1

        # Triggering a validation error makes the error banner visible without
        # scrolling inside an 80x24 viewport.
        await pilot.click("#endpoint-template-name")
        await pilot.press("G")
        await pilot.pause()
        modal_box = modal.query_one("#console-endpoint-template-modal")
        assert error.display is True
        assert error.region.height >= 1
        assert error.region.bottom <= actions.region.y
        assert actions.region.bottom <= modal_box.region.bottom


@pytest.mark.asyncio
async def test_endpoint_template_modal_dirty_cancel_confirms_before_discarding():
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

    results: list[str | None] = []
    app = _TemplateModalHarness(app_config={})
    async with app.run_test(size=(90, 34)) as pilot:
        modal = ConsoleEndpointTemplateModal(
            app_config=app.app_config,
            providers_models={},
        )
        await app.push_screen(modal, callback=results.append)
        await pilot.pause()

        modal.query_one("#endpoint-template-name", Input).value = "Local GPU"
        await pilot.press("escape")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmationDialog)

        await pilot.click("#cancel-button")
        await pilot.pause()
        assert app.screen is modal
        assert results == []

        await pilot.click("#endpoint-template-cancel")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmationDialog)

        await pilot.click("#confirm-button")
        await pilot.pause()
        await pilot.pause()

    assert results == [None]


@pytest.mark.asyncio
async def test_endpoint_template_modal_required_markers_hint_and_round_error_border():
    """F-33/F-34: required fields carry '*', an untouched blank form shows a
    calm hint explaining why Create is disabled, and the error banner uses a
    full round border instead of a banned side-stripe border-left."""
    assert "border: round $error;" in ConsoleEndpointTemplateModal.BUNDLED_CSS
    assert "border-left:" not in ConsoleEndpointTemplateModal.BUNDLED_CSS

    app = _TemplateModalHarness(app_config={})
    async with app.run_test(size=(100, 40)) as pilot:
        modal = ConsoleEndpointTemplateModal(
            app_config=app.app_config,
            providers_models={},
        )
        await app.push_screen(modal)
        await pilot.pause()

        labels = [
            str(w.renderable) for w in modal.query(".console-endpoint-template-label")
        ]
        assert any("Display name" in lbl and "*" in lbl for lbl in labels)
        assert any("Endpoint" in lbl and "*" in lbl for lbl in labels)

        hint = modal.query_one("#endpoint-template-required-hint", Static)
        error = modal.query_one("#endpoint-template-error", Static)
        create = modal.query_one("#endpoint-template-create", Button)
        assert create.disabled is True
        assert error.display is False
        assert hint.display is True
        assert "Create" in str(hint.renderable)

        await pilot.click("#endpoint-template-name")
        await pilot.press(*"My Box")
        await pilot.click("#endpoint-template-url")
        await pilot.press(*"http://127.0.0.1:8080")
        await pilot.pause()
        assert create.disabled is False
        assert hint.display is False
        assert error.display is False
