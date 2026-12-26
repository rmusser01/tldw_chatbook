"""Screen-level tests for Settings > Image Gen (task 4 of the Settings >
Image Gen plan): category registration (rail + search) and the read-only
panel's population from a scratch config.

Harness mirrors ``Tests/UI/test_internal_prompts_search_survives_save.py``:
``DestinationHarness`` + ``_open_settings_category`` (both from
``test_destination_shells``/``test_settings_configuration_hub``). The
module-local ``scratch_config`` fixture seeds the already-selected private
profile through the real config writer.
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
import tomllib

import pytest
from textual.widgets import Button, Checkbox, Input, Select, Static

import tldw_chatbook.UI.Screens.settings_screen as settings_screen_module
from Tests.private_profile import private_profile_test
from Tests.UI.test_destination_shells import (
    DestinationHarness,
    _active_destination_screen,
    _build_test_app,
    _visible_text,
)
from Tests.UI.test_settings_configuration_hub import (
    _click_scrolled_settings_button,
    _open_settings_category,
    _wait_for_settings_search_focus,
    _wait_for_settings_text,
)
from Tests.UI.test_settings_narrow_layout import _SettingsCssHarness, _settle
from tldw_chatbook.app import WideViewportTierMixin
from tldw_chatbook.Image_Generation.config import (
    DEFAULT_SWARMUI_TIMEOUT_SECONDS,
    get_image_generation_config,
    reset_image_generation_config_cache,
)
from tldw_chatbook.config import ConfigMutationResult
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.state.settings_config_models import SettingsCategoryId
from tldw_chatbook.UI.Settings_Modules import settings_video_gen_defaults as video_defaults
from tldw_chatbook.UI.Settings_Modules.settings_image_gen_defaults import (
    BACKEND_IDS,
    BACKEND_LABELS,
    ImageGenProbeResult,
    effective_placeholder,
)
from tldw_chatbook.Widgets.settings_image_gen_panel import ImageGenSettingsPanel


_ALL_SECRET_ENV_VARS = (
    "OPENROUTER_API_KEY",
    "NOVITA_API_KEY",
    "TOGETHER_API_KEY",
    "DASHSCOPE_API_KEY",
    "QWEN_API_KEY",
    "SWARMUI_TOKEN",
)


def _seed_selected_image_config(text):
    """Seed only image defaults in the already-selected private child profile."""
    from tldw_chatbook import config

    path = Path(os.environ["TLDW_CONFIG_PATH"])
    with path.open("rb") as stream:
        current = tomllib.load(stream)
    assert config.delete_settings_from_cli_config(
        "image_generation", list(current.get("image_generation", {}))
    )
    assert config.save_settings_to_cli_config(tomllib.loads(text))
    reset_image_generation_config_cache()


@pytest.fixture
def scratch_config():
    """Return the selected-profile writer without seeding in the parent."""
    return _seed_selected_image_config


@pytest.fixture(autouse=True)
def _reset_image_gen_cache():
    reset_image_generation_config_cache()
    yield
    reset_image_generation_config_cache()


async def _open_image_gen(pilot) -> None:
    await _open_settings_category(pilot, "#settings-category-image_generation")
    await _wait_for_image_gen_loaded(pilot)


async def _wait_for_image_gen_loaded(pilot, *, timeout: float = 5.0) -> None:
    """TASK-32926: the panel composes pending until its config loads off-thread."""
    await pilot.app.workers.wait_for_complete()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pilot.app.screen.query("#settings-imagegen-default_backend"):
            await pilot.pause()
            return
        await pilot.pause(0.02)
    raise AssertionError("Image Gen panel never finished loading its config")


async def _open_real_settings_destination(app, pilot, *, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if getattr(app, "_initial_screen_pushed", False):
            break
        await pilot.pause(0.02)
    else:
        raise AssertionError("app never finished pushing its initial destination")

    await app.handle_screen_navigation(NavigateToScreen("settings"))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        screen = app.screen
        if type(screen).__name__ == "SettingsScreen" and list(
            screen.query("#settings-category-image_generation")
        ):
            break
        await pilot.pause(0.02)
    else:
        raise AssertionError(
            "Settings destination never mounted its Image Gen category"
        )

    button = screen.query_one("#settings-category-image_generation")
    if not button.display:
        groups = screen.query("#settings-category-group-domain-defaults")
        if groups:
            groups.first().press()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            candidates = screen.query("#settings-category-image_generation")
            if candidates and candidates.first().display:
                button = candidates.first()
                break
            await pilot.pause(0.02)
        else:
            raise AssertionError("Image Gen category never became visible")
    category_list = screen.query_one("#settings-category-list")
    category_list.scroll_to_widget(button, animate=False)
    await pilot.pause()
    screen.handle_category_button_pressed(Button.Pressed(button))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        screen = app.screen
        if (
            type(screen).__name__ == "SettingsScreen"
            and screen.active_category == SettingsCategoryId.IMAGE_GENERATION.value
            and list(screen.query("#settings-imagegen-default_backend"))
        ):
            return screen
        await pilot.pause(0.02)
    raise AssertionError("Settings never activated and mounted the Image Gen panel")


@pytest.mark.asyncio
@private_profile_test
async def test_image_gen_category_in_rail_and_search(request, scratch_config):
    scratch_config("")
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)

        rail_button = screen.query_one("#settings-category-image_generation", Button)
        assert "Image Gen" in str(rail_button.label)

        await pilot.press("/")
        await _wait_for_settings_search_focus(screen, pilot)
        await pilot.press(*"swarmui")
        await _wait_for_settings_text(screen, pilot, "swarmui")

        assert screen.query_one("#settings-category-image_generation").display

        await _open_image_gen(pilot)
        assert screen.active_category == SettingsCategoryId.IMAGE_GENERATION.value
        assert "Image Gen" in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_panel_populates_from_scratch_config(request, scratch_config):
    scratch_config(
        """
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]

[image_generation.openrouter]
default_model = "m-x"
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        # openrouter row: enabled + marked default.
        enabled_checkbox = panel.query_one(
            "#settings-imagegen-enabled-openrouter", Checkbox
        )
        assert enabled_checkbox.value is True
        default_marker = panel.query_one(
            "#settings-imagegen-default-marker-openrouter", Static
        )
        assert "Default" in str(default_marker.renderable)

        # A non-enabled, non-default backend stays unchecked with no marker.
        sd_cpp_checkbox = panel.query_one(
            "#settings-imagegen-enabled-stable_diffusion_cpp", Checkbox
        )
        assert sd_cpp_checkbox.value is False
        sd_cpp_marker = panel.query_one(
            "#settings-imagegen-default-marker-stable_diffusion_cpp", Static
        )
        assert str(sd_cpp_marker.renderable) == ""

        # openrouter's default_model field renders the RAW config value.
        openrouter_model = panel.query_one(
            "#settings-imagegen-field-openrouter-default_model", Input
        )
        assert openrouter_model.value == "m-x"

        # swarmui's default_model is unset: input stays empty, placeholder is
        # whatever the resolved effective value would be (task-620 lesson) --
        # here that's "" (swarmui has no baked-default model), but the
        # mechanism must still wire placeholder == effective_placeholder(...).
        from tldw_chatbook.Image_Generation.config import get_image_generation_config

        cfg = get_image_generation_config(reload=True)
        swarmui_model = panel.query_one(
            "#settings-imagegen-field-swarmui-default_model", Input
        )
        assert swarmui_model.value == ""
        assert swarmui_model.placeholder == effective_placeholder(
            cfg, "swarmui", "default_model"
        )

        # A field WITH a real, non-empty Python-level baked default
        # (swarmui timeout_seconds) proves the placeholder mechanism shows
        # the actual value that will be used, not a degenerate empty string.
        # This only holds because the panel reads the USER'S OWN unmerged
        # config file for the VALUE (load_user_image_generation_table()) --
        # config.py's bundled default template bakes a literal
        # `timeout_seconds = 120` into every backend's TOML section, and
        # load_cli_config_and_ensure_existence deep-merges that template
        # into the loaded config regardless of what's on disk. Reading the
        # MERGED config for the value (the pre-fix bug) would show "120" as
        # the VALUE here even though this scratch file never sets it.
        swarmui_timeout = panel.query_one(
            "#settings-imagegen-field-swarmui-timeout_seconds", Input
        )
        assert swarmui_timeout.value == ""
        assert swarmui_timeout.placeholder == str(DEFAULT_SWARMUI_TIMEOUT_SECONDS)


@pytest.mark.asyncio
@private_profile_test
async def test_fresh_config_shows_placeholder_not_merged_default_value(
    request, scratch_config
):
    """Set-vs-default blur regression (Fix Round 1).

    A config file with NO ``[image_generation]`` section at all (the
    freshest possible install state) must render every field EMPTY with its
    resolved-effective value as the placeholder -- never the value baked
    into config.py's bundled default template. Uses the design spec's own
    named example (openrouter's model): pre-fix, ``SettingsConfigAdapter
    .load()``'s deep-merged config made this render as if the user had
    explicitly set ``default_model`` to the template's baked value.
    """
    scratch_config(
        """
[general]
default_theme = "textual-dark"
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        openrouter_model = panel.query_one(
            "#settings-imagegen-field-openrouter-default_model", Input
        )
        assert openrouter_model.value == ""
        assert openrouter_model.placeholder == "google/gemini-2.5-flash-image"


@pytest.mark.asyncio
@private_profile_test
async def test_secret_input_never_echoes_saved_key(request, scratch_config):
    saved_key = "sk-should-never-render-in-the-ui"
    scratch_config(
        f"""
[image_generation.openrouter]
api_key = "{saved_key}"
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        secret_input = panel.query_one(
            "#settings-imagegen-field-openrouter-api_key", Input
        )
        assert secret_input.value == ""

        source_line = panel.query_one(
            "#settings-imagegen-key-source-openrouter", Static
        )
        assert str(source_line.renderable) == "local config key saved"

        assert saved_key not in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_env_key_shows_env_source_line(request, scratch_config, monkeypatch):
    for var in _ALL_SECRET_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-secret-value-not-rendered")
    scratch_config("")

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        secret_input = panel.query_one(
            "#settings-imagegen-field-openrouter-api_key", Input
        )
        assert secret_input.value == ""

        source_line = panel.query_one(
            "#settings-imagegen-key-source-openrouter", Static
        )
        assert str(source_line.renderable) == "env: OPENROUTER_API_KEY"
        assert "env-secret-value-not-rendered" not in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_save_revert_disabled_test_buttons_enabled(request, scratch_config):
    """Save/Revert stay disabled with nothing staged, but the eight Test
    buttons (task 6: wired to `probe_backend`) are clickable regardless of
    dirty state -- a probe reads the CURRENT form values, so it is useful
    even with no unsaved edits at all."""
    scratch_config("")
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        assert panel.query_one("#settings-imagegen-save", Button).disabled
        assert panel.query_one("#settings-imagegen-revert", Button).disabled
        for backend_id in BACKEND_IDS:
            assert not panel.query_one(
                f"#settings-imagegen-test-{backend_id}", Button
            ).disabled


# ---------------------------------------------------------------------------
# Task 5: draft/dirty editing + Save/Revert.
# ---------------------------------------------------------------------------


@private_profile_test
@pytest.mark.asyncio
async def test_edit_marks_dirty_and_save_writes_nested_toml(request, tmp_path):
    _seed_selected_image_config("""
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]

[image_generation.openrouter]
default_model = "old-model"
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        model_input = panel.query_one(
            "#settings-imagegen-field-openrouter-default_model", Input
        )
        model_input.value = "openai/gpt-5-image-mini"
        await pilot.pause()

        rail_button = screen.query_one("#settings-category-image_generation", Button)
        assert "*" in str(rail_button.label)
        assert not panel.query_one("#settings-imagegen-save", Button).disabled

        panel.query_one("#settings-imagegen-save", Button).scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click("#settings-imagegen-save")
        await _wait_for_settings_text(screen, pilot, "Image Gen defaults saved.")

        config_path = Path(os.environ["TLDW_CONFIG_PATH"])
        with open(config_path, "rb") as f:
            saved = tomllib.load(f)
        assert (
            saved["image_generation"]["openrouter"]["default_model"]
            == "openai/gpt-5-image-mini"
        )

        cfg = get_image_generation_config(reload=True)
        assert cfg.openrouter_image_default_model == "openai/gpt-5-image-mini"

        rail_button = screen.query_one("#settings-category-image_generation", Button)
        assert "*" not in str(rail_button.label)


@pytest.mark.asyncio
@private_profile_test
async def test_save_blocked_when_default_disabled(request, scratch_config, tmp_path):
    scratch_config(
        """
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]
"""
    )
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    before = config_path.read_text(encoding="utf-8")

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        enabled_checkbox = panel.query_one(
            "#settings-imagegen-enabled-openrouter", Checkbox
        )
        enabled_checkbox.value = False
        await pilot.pause()

        await _click_scrolled_settings_button(screen, pilot, "#settings-imagegen-save")
        await pilot.pause()
        await pilot.pause()

        assert "Default backend must be enabled" in _visible_text(screen)

    after = config_path.read_text(encoding="utf-8")
    assert after == before


@pytest.mark.asyncio
@private_profile_test
async def test_revert_discards_draft(request, scratch_config, tmp_path):
    scratch_config(
        """
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]

[image_generation.openrouter]
default_model = "original-model"
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        model_input = panel.query_one(
            "#settings-imagegen-field-openrouter-default_model", Input
        )
        model_input.value = "typed-but-not-saved"
        await pilot.pause()

        rail_button = screen.query_one("#settings-category-image_generation", Button)
        assert "*" in str(rail_button.label)

        await _click_scrolled_settings_button(
            screen, pilot, "#settings-imagegen-revert"
        )
        await pilot.pause()
        await _wait_for_image_gen_loaded(pilot)

        rail_button = screen.query_one("#settings-category-image_generation", Button)
        assert "*" not in str(rail_button.label)

        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)
        model_input = panel.query_one(
            "#settings-imagegen-field-openrouter-default_model", Input
        )
        assert model_input.value == "original-model"

    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    with open(config_path, "rb") as f:
        saved = tomllib.load(f)
    assert saved["image_generation"]["openrouter"]["default_model"] == "original-model"


@private_profile_test
@pytest.mark.asyncio
async def test_clear_key_deletes_not_blanks(request, tmp_path, monkeypatch):
    for var in _ALL_SECRET_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    _seed_selected_image_config("""
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]

[image_generation.openrouter]
api_key = "sk-saved-key"
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        source_line = panel.query_one(
            "#settings-imagegen-key-source-openrouter", Static
        )
        assert str(source_line.renderable) == "local config key saved"

        # `.press()` (not a coordinate pilot.click) -- this DestinationHarness
        # has no CSS_PATH, so the Clear button's compact-width TCSS classes
        # never load and it renders at Textual's raw default (min-width 16,
        # height 3), which can visually overlap the neighboring Impact pane
        # column at this terminal size. Posting Button.Pressed directly is
        # the same real message a click sends, without depending on pixel
        # geometry this harness doesn't style.
        panel.query_one("#settings-imagegen-clear-openrouter-api_key", Button).press()
        await pilot.pause()

        source_line = screen.query_one(
            "#settings-imagegen-key-source-openrouter", Static
        )
        assert str(source_line.renderable) == "missing"

        panel.query_one("#settings-imagegen-save", Button).scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click("#settings-imagegen-save")
        await _wait_for_settings_text(screen, pilot, "Image Gen defaults saved.")

    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    with open(config_path, "rb") as f:
        saved = tomllib.load(f)
    assert "api_key" not in saved["image_generation"].get("openrouter", {})


@pytest.mark.asyncio
@private_profile_test
async def test_clear_swarmui_token_also_deletes_legacy_api_key(
    request, scratch_config, tmp_path, monkeypatch
):
    """Clear on swarmui's token must delete BOTH spellings: the loader
    resolves legacy ``api_key`` as a back-compat fallback, so leaving it
    behind would silently resurrect the credential after Clear+Save with
    no in-UI recovery (final-review residual ruling)."""
    for var in _ALL_SECRET_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    scratch_config(
        """
[image_generation]
default_backend = "swarmui"
enabled_backends = ["swarmui"]

[image_generation.swarmui]
swarm_token = "fake-current-token"
api_key = "fake-stale-legacy-token"
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        panel.query_one("#settings-imagegen-clear-swarmui-swarm_token", Button).press()
        await pilot.pause()

        await _click_scrolled_settings_button(screen, pilot, "#settings-imagegen-save")
        await _wait_for_settings_text(screen, pilot, "Image Gen defaults saved.")

    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    with open(config_path, "rb") as f:
        saved = tomllib.load(f)
    swarmui_section = saved["image_generation"].get("swarmui", {})
    assert "swarm_token" not in swarmui_section
    assert "api_key" not in swarmui_section


@pytest.mark.asyncio
@private_profile_test
async def test_pasted_key_saves_and_input_resets(
    request, scratch_config, tmp_path, monkeypatch
):
    for var in _ALL_SECRET_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    scratch_config(
        """
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        key_input = panel.query_one(
            "#settings-imagegen-field-openrouter-api_key", Input
        )
        key_input.value = "sk-pasted-key"
        await pilot.pause()

        await _click_scrolled_settings_button(screen, pilot, "#settings-imagegen-save")
        await _wait_for_settings_text(screen, pilot, "Image Gen defaults saved.")

        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)
        key_input = panel.query_one(
            "#settings-imagegen-field-openrouter-api_key", Input
        )
        assert key_input.value == ""

        source_line = panel.query_one(
            "#settings-imagegen-key-source-openrouter", Static
        )
        assert str(source_line.renderable) == "local config key saved"

    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    with open(config_path, "rb") as f:
        saved = tomllib.load(f)
    assert saved["image_generation"]["openrouter"]["api_key"] == "sk-pasted-key"


@private_profile_test
@pytest.mark.asyncio
async def test_unedited_baked_field_produces_empty_diff_on_save(
    request, tmp_path, monkeypatch
):
    """Pin (carry-note 1): a FRESH config (no ``[image_generation]`` section
    at all -- every backend field is baked-default-only) must NOT write any
    unedited field when the user saves after editing exactly ONE unrelated
    field. Guards against a regression that builds the save draft by
    reading ALL input values wholesale instead of tracking real edit
    events -- that shape of bug would spuriously persist baked defaults
    (e.g. ``default_backend``/``enabled_backends``, or another backend's
    already-blank field rendered as an empty string) that the user never
    touched.
    """
    for var in _ALL_SECRET_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    _seed_selected_image_config("""
[general]
default_theme = "textual-dark"
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        model_input = panel.query_one(
            "#settings-imagegen-field-openrouter-default_model", Input
        )
        model_input.value = "openai/gpt-5-image-mini"
        await pilot.pause()

        panel.query_one("#settings-imagegen-save", Button).scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click("#settings-imagegen-save")
        await _wait_for_settings_text(screen, pilot, "Image Gen defaults saved.")

    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    with open(config_path, "rb") as f:
        saved = tomllib.load(f)

    image_gen_section = saved.get("image_generation", {})
    assert (
        image_gen_section.get("openrouter", {}).get("default_model")
        == "openai/gpt-5-image-mini"
    )
    # Nothing the user never touched gets written -- neither the
    # baked-default global keys nor any other backend section, and no
    # stray empty-string fields alongside the one real edit.
    assert "default_backend" not in image_gen_section
    assert "enabled_backends" not in image_gen_section
    assert set(image_gen_section.keys()) == {"openrouter"}
    assert set(image_gen_section["openrouter"].keys()) == {"default_model"}


# ---------------------------------------------------------------------------
# Fix Round 1 (coordinator review): revert-shortcut recompose, Select
# refire guard, global int/float inline-error feedback.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_revert_action_shortcut_recomposes_panel(
    request, scratch_config, tmp_path
):
    """IMPORTANT fix: the footer `r` shortcut calls
    ``action_settings_revert_category`` directly (not the panel's own
    Revert button) -- before the fix, IMAGE_GENERATION fell through to the
    generic draft-pop-only path, which cleared the dirty marker without
    ever recomposing the panel, leaving the Input stuck showing the
    discarded unsaved text.
    """
    scratch_config(
        """
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]

[image_generation.openrouter]
default_model = "original-model"
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        model_input = panel.query_one(
            "#settings-imagegen-field-openrouter-default_model", Input
        )
        model_input.value = "typed-but-not-saved"
        await pilot.pause()

        rail_button = screen.query_one("#settings-category-image_generation", Button)
        assert "*" in str(rail_button.label)

        # The same action the footer's `r` binding invokes -- NOT the
        # panel's own Revert button.
        screen.action_settings_revert_category()
        await pilot.pause()
        await _wait_for_image_gen_loaded(pilot)

        rail_button = screen.query_one("#settings-category-image_generation", Button)
        assert "*" not in str(rail_button.label)

        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)
        model_input = panel.query_one(
            "#settings-imagegen-field-openrouter-default_model", Input
        )
        assert model_input.value == "original-model"

    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    with open(config_path, "rb") as f:
        saved = tomllib.load(f)
    assert saved["image_generation"]["openrouter"]["default_model"] == "original-model"


@pytest.mark.asyncio
@private_profile_test
async def test_default_backend_select_mount_refire_is_suppressed(
    request, scratch_config
):
    """MINOR 1 fix: constructing the default-backend Select with its own
    current (non-blank) value fires a Select.Changed the moment it mounts
    (verified empirically -- a fresh Select's reactive default IS blank,
    so any non-blank initial value is a real change from Select's own
    point of view). `_queue_image_gen_select_suppression` records the
    exact value the about-to-(re)compose Select will mount with; the
    handler must consume-and-ignore exactly that one arrival. A queue
    entry left over after the mount settles would mean the refired
    message either never arrived as expected or was staged into the
    draft instead of being suppressed (and would incorrectly swallow a
    LATER, genuine user selection that happens to land on that same
    value).
    """
    scratch_config(
        """
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        await pilot.pause()

        assert screen._image_gen_select_suppress_queue == []
        rail_button = screen.query_one("#settings-category-image_generation", Button)
        assert "*" not in str(rail_button.label)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)
        assert panel.query_one("#settings-imagegen-save", Button).disabled


@pytest.mark.asyncio
@private_profile_test
async def test_invalid_global_int_field_blocks_save_with_inline_error(
    request, scratch_config, tmp_path
):
    """MINOR 2 fix: typing non-numeric text into a global int field (e.g.
    ``default_batch``) must behave like the per-backend int fields --
    inline error + no write -- instead of the edit silently vanishing with
    no feedback and (were it to reach diff_to_sections unguarded) writing
    the raw string into config.toml.
    """
    scratch_config(
        """
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]
"""
    )
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    before = config_path.read_text(encoding="utf-8")

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        batch_input = panel.query_one("#settings-imagegen-default_batch", Input)
        batch_input.value = "not-a-number"
        await pilot.pause()

        # Staged as dirty (feedback that something changed) rather than
        # silently dropped.
        rail_button = screen.query_one("#settings-category-image_generation", Button)
        assert "*" in str(rail_button.label)

        await _click_scrolled_settings_button(screen, pilot, "#settings-imagegen-save")
        await pilot.pause()
        await pilot.pause()

        assert "Default batch must be a whole number" in _visible_text(screen)

    after = config_path.read_text(encoding="utf-8")
    assert after == before


# ---------------------------------------------------------------------------
# Task 6: Test button probe wiring.
#
# Every test here monkeypatches `probe_backend` at its settings_screen.py
# import site (`tldw_chatbook.UI.Screens.settings_screen.image_gen_probe_backend`
# -- the module-level name that module binds it to), never the real network/
# filesystem probe -- Task 3's probe_backend contract is covered by
# ``Tests/UI/test_settings_image_gen_defaults.py`` instead.
# ---------------------------------------------------------------------------

_PROBE_BACKEND_PATCH_TARGET = (
    "tldw_chatbook.UI.Screens.settings_screen.image_gen_probe_backend"
)

# The real BACKEND_IDS -- aliased here (rather than a hand-copied tuple) so
# this file can't silently under-cover a future backend addition the way it
# did for fal/gemini (task-7 fix: this used to be a hardcoded six-entry
# tuple that never grew when the schema did).
_ALL_BACKEND_IDS = BACKEND_IDS


@pytest.mark.asyncio
@private_profile_test
async def test_probe_uses_current_form_values(request, scratch_config, monkeypatch):
    """Test gathers the CURRENT form values: an edited-but-unsaved Input
    wins over the saved config value, and a field the user never touched
    (timeout_seconds) falls back to the resolved effective value rather
    than an empty string."""
    scratch_config(
        """
[image_generation]
default_backend = "swarmui"
enabled_backends = ["swarmui"]

[image_generation.swarmui]
base_url = "http://original-host:7801"
"""
    )
    captured: dict[str, object] = {}

    def fake_probe_backend(backend_id, form_values, secret):
        captured["backend_id"] = backend_id
        captured["form_values"] = dict(form_values)
        captured["secret"] = secret
        return ImageGenProbeResult(ok=True, badge="Reachable")

    monkeypatch.setattr(_PROBE_BACKEND_PATCH_TARGET, fake_probe_backend)

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        base_url_input = panel.query_one(
            "#settings-imagegen-field-swarmui-base_url", Input
        )
        base_url_input.value = "http://edited-not-saved:9999"
        await pilot.pause()

        # `.press()` (not a coordinate `pilot.click`) -- this
        # DestinationHarness has no CSS_PATH, so the Test button can land
        # outside the (unstyled, default-sized) scroll viewport at this
        # terminal size. Posting Button.Pressed directly is the same real
        # message a click sends, without depending on pixel geometry this
        # harness doesn't style (see test_clear_key_deletes_not_blanks for
        # the established precedent).
        screen.query_one("#settings-imagegen-test-swarmui", Button).press()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

    assert captured["backend_id"] == "swarmui"
    assert captured["form_values"]["base_url"] == "http://edited-not-saved:9999"
    # Untouched this session -- falls back to the resolved effective value,
    # never a blank string.
    assert captured["form_values"]["timeout_seconds"] == str(
        DEFAULT_SWARMUI_TIMEOUT_SECONDS
    )


@pytest.mark.asyncio
@private_profile_test
async def test_probe_secret_uses_pasted_unsaved_key(
    request, scratch_config, monkeypatch
):
    for var in _ALL_SECRET_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    scratch_config(
        """
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]

[image_generation.openrouter]
api_key = "sk-saved-key"
"""
    )
    captured: dict[str, object] = {}

    def fake_probe_backend(backend_id, form_values, secret):
        captured["secret"] = secret
        return ImageGenProbeResult(ok=True, badge="Reachable")

    monkeypatch.setattr(_PROBE_BACKEND_PATCH_TARGET, fake_probe_backend)

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        key_input = panel.query_one(
            "#settings-imagegen-field-openrouter-api_key", Input
        )
        key_input.value = "sk-pasted-this-session"
        await pilot.pause()

        screen.query_one("#settings-imagegen-test-openrouter", Button).press()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

    # The pasted-but-unsaved value wins over the saved "sk-saved-key".
    assert captured["secret"] == "sk-pasted-this-session"


@pytest.mark.asyncio
@private_profile_test
async def test_probe_secret_falls_back_to_effective_when_nothing_pasted(
    request, scratch_config, monkeypatch
):
    for var in _ALL_SECRET_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    scratch_config(
        """
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]

[image_generation.openrouter]
api_key = "sk-saved-key"
"""
    )
    captured: dict[str, object] = {}

    def fake_probe_backend(backend_id, form_values, secret):
        captured["secret"] = secret
        return ImageGenProbeResult(ok=True, badge="Reachable")

    monkeypatch.setattr(_PROBE_BACKEND_PATCH_TARGET, fake_probe_backend)

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)

        screen.query_one("#settings-imagegen-test-openrouter", Button).press()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

    assert captured["secret"] == "sk-saved-key"


@pytest.mark.asyncio
@private_profile_test
async def test_probe_renders_badge_and_reenables_buttons(
    request, scratch_config, monkeypatch
):
    """All eight Test buttons disable for the duration of one probe (gated
    via a real `threading.Event` on the probe's own worker thread) and
    re-enable once it completes; the result badge lands on the right
    backend's status Static."""
    scratch_config(
        """
[image_generation]
default_backend = "swarmui"
enabled_backends = ["swarmui"]

[image_generation.swarmui]
base_url = "http://localhost:7801"
"""
    )
    gate = threading.Event()
    entered = threading.Event()

    def fake_probe_backend(backend_id, form_values, secret):
        entered.set()
        gate.wait(timeout=10.0)
        return ImageGenProbeResult(ok=True, badge="Reachable")

    monkeypatch.setattr(_PROBE_BACKEND_PATCH_TARGET, fake_probe_backend)

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        screen.query_one("#settings-imagegen-test-swarmui", Button).press()

        for _ in range(100):
            await pilot.pause(0.02)
            if entered.is_set():
                break
        else:
            raise AssertionError("Probe worker never started.")

        for backend_id in _ALL_BACKEND_IDS:
            assert screen.query_one(
                f"#settings-imagegen-test-{backend_id}", Button
            ).disabled, f"{backend_id} Test button should be disabled mid-probe"

        gate.set()

        for _ in range(150):
            await pilot.pause(0.02)
            if not screen._image_gen_probe_in_flight:
                break
        else:
            raise AssertionError("Probe never completed after gate release.")
        await pilot.pause()

        for backend_id in _ALL_BACKEND_IDS:
            assert not screen.query_one(
                f"#settings-imagegen-test-{backend_id}", Button
            ).disabled, f"{backend_id} Test button should re-enable after the probe"

        badge = panel.query_one("#settings-imagegen-status-swarmui", Static)
        assert str(badge.renderable) == "Reachable"


@pytest.mark.asyncio
@private_profile_test
async def test_probe_escaped_exception_renders_probe_error_badge(
    request, scratch_config, monkeypatch, caplog
):
    """Any exception `probe_backend` fails to catch itself must degrade to
    the closed-set "Unreachable: probe error" badge -- never propagate
    exception text into the badge, a notify(), OR the debug log (Qodo PR
    #901 fix 2: this probe path constructs Authorization headers from a
    pasted-or-effective secret, so the spec's keys-never-enter-logs
    contract applies here too) -- and buttons must still re-enable via
    the worker's `finally`."""
    scratch_config(
        """
[image_generation]
default_backend = "swarmui"
enabled_backends = ["swarmui"]

[image_generation.swarmui]
base_url = "http://localhost:7801"
"""
    )

    def fake_probe_backend(backend_id, form_values, secret):
        raise RuntimeError("leaked-exception-text-must-never-render")

    monkeypatch.setattr(_PROBE_BACKEND_PATCH_TARGET, fake_probe_backend)

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    with caplog.at_level("DEBUG", logger="tldw_chatbook.UI.Screens.settings_screen"):
        async with host.run_test(size=(190, 55)) as pilot:
            screen = _active_destination_screen(host)
            await _open_image_gen(pilot)
            panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

            screen.query_one("#settings-imagegen-test-swarmui", Button).press()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            badge = panel.query_one("#settings-imagegen-status-swarmui", Static)
            assert str(badge.renderable) == "Unreachable: probe error"
            assert "leaked-exception-text-must-never-render" not in _visible_text(
                screen
            )
            assert not screen.query_one(
                "#settings-imagegen-test-swarmui", Button
            ).disabled

    assert "leaked-exception-text-must-never-render" not in caplog.text
    assert "RuntimeError" in caplog.text
    assert "swarmui" in caplog.text


@pytest.mark.asyncio
@private_profile_test
async def test_probe_badge_resets_on_category_reopen(
    request, scratch_config, monkeypatch
):
    """Probe state is ephemeral -- leaving Image Gen and coming back must
    show the normal Configured/Not-configured badge again, never a probe
    result from the prior visit."""
    scratch_config(
        """
[image_generation]
default_backend = "swarmui"
enabled_backends = ["swarmui"]

[image_generation.swarmui]
base_url = "http://localhost:7801"
"""
    )

    def fake_probe_backend(backend_id, form_values, secret):
        return ImageGenProbeResult(ok=True, badge="Reachable")

    monkeypatch.setattr(_PROBE_BACKEND_PATCH_TARGET, fake_probe_backend)

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        screen.query_one("#settings-imagegen-test-swarmui", Button).press()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        badge = panel.query_one("#settings-imagegen-status-swarmui", Static)
        assert str(badge.renderable) == "Reachable"

        await _open_settings_category(pilot, "#settings-category-appearance")
        await _open_image_gen(pilot)

        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)
        badge = panel.query_one("#settings-imagegen-status-swarmui", Static)
        assert str(badge.renderable) == "Configured"


# ---------------------------------------------------------------------------
# Final review fix round: swarmui token config key, empty-value deletion
# semantics, stale Task-4 copy, enabled_backends order, global min-clamps.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_emptying_a_saved_field_deletes_not_blanks(
    request, scratch_config, tmp_path
):
    """Important 1, end-to-end: selecting-all-and-deleting a saved field's
    text (not the dedicated Clear button, which only exists for secrets)
    must delete the key from config.toml, never write "" over it.
    """
    scratch_config(
        """
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]

[image_generation.openrouter]
default_model = "old-model"
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        model_input = panel.query_one(
            "#settings-imagegen-field-openrouter-default_model", Input
        )
        model_input.value = ""
        await pilot.pause()

        rail_button = screen.query_one("#settings-category-image_generation", Button)
        assert "*" in str(rail_button.label)

        await _click_scrolled_settings_button(screen, pilot, "#settings-imagegen-save")
        await _wait_for_settings_text(screen, pilot, "Image Gen defaults saved.")

    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    with open(config_path, "rb") as f:
        saved = tomllib.load(f)
    assert "default_model" not in saved["image_generation"].get("openrouter", {})


@pytest.mark.asyncio
@private_profile_test
async def test_swarmui_token_saves_and_resolves_end_to_end(
    request, scratch_config, tmp_path, monkeypatch
):
    """CRITICAL fix, end-to-end: a pasted swarmui token must both persist
    to config.toml AND actually resolve (key_sources == "config", input
    resets, source line updates) through the real save -> cache-reset ->
    recompose path -- not just at the loader-unit-test level.
    """
    for var in _ALL_SECRET_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    scratch_config(
        """
[image_generation]
default_backend = "swarmui"
enabled_backends = ["swarmui"]
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        token_input = panel.query_one(
            "#settings-imagegen-field-swarmui-swarm_token", Input
        )
        token_input.value = "fake-swarm-token"
        await pilot.pause()

        await _click_scrolled_settings_button(screen, pilot, "#settings-imagegen-save")
        await _wait_for_settings_text(screen, pilot, "Image Gen defaults saved.")

        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)
        token_input = panel.query_one(
            "#settings-imagegen-field-swarmui-swarm_token", Input
        )
        assert token_input.value == ""

        source_line = panel.query_one("#settings-imagegen-key-source-swarmui", Static)
        assert str(source_line.renderable) == "local config key saved"

    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    with open(config_path, "rb") as f:
        saved = tomllib.load(f)
    assert saved["image_generation"]["swarmui"]["swarm_token"] == "fake-swarm-token"

    cfg = get_image_generation_config(reload=True)
    assert cfg.swarmui_swarm_token == "fake-swarm-token"
    assert cfg.key_sources["swarmui"] == "config"


# ---------------------------------------------------------------------------
# Live-CSS layout regression (whole-branch review): the plain
# DestinationHarness most tests here use has no CSS_PATH (the
# _SettingsCssHarness tests further down, TASK-33641.3, load the full
# stylesheet). When this was written it had never caught that a
# bare `Checkbox { width: 100%; height: 2; }` type selector living in
# _conversations.tcss (unscoped, app-wide) was stretching every Enabled
# checkbox to its row's full width, clipping the default marker + Test
# button off the visible/clickable area entirely, or that the whole panel's
# implicit `height: 1fr` (Vertical's own default, uncontested by any
# `#settings-imagegen-panel` rule) starved its nested backend-editor
# VerticalScroll down to ~1 row, hiding Backend settings/Generation
# defaults/Save/Revert below the fold with nothing able to scroll them into
# view. This test (both sizes) runs the REAL `TldwCli` app directly (the
# same pattern `test_screen_navigation.py`'s real-app tests use) so the real
# app, not a harness, is exercised -- confirmed live via a tmux capture
# at 235 and 120 columns before writing this pin (see task-5-report.md).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", [(235, 52), (120, 45)])
@pytest.mark.asyncio
@private_profile_test
async def test_backend_row_controls_visible_and_clickable_under_real_css(request, size):
    """The backend rows' controls stay inside their rows under the app CSS.

    TASK-33002.17 (ledger R11): ``scratch_config`` re-pointed
    ``TLDW_CONFIG_PATH`` after the config module had bound its source, which
    the ADR-126 admission refuses at setup (``raw_source_selection_changed``),
    so this guard has not run since that admission landed (TASK-32628,
    2026-09-16). The real writer now stores the backends in this case's
    private profile.

    Args:
        request: Pytest request; ``private_profile_test`` runs this case in a
            child pytest on a fresh HOME, XDG dirs and TLDW_CONFIG_PATH.
        size: Terminal size of the app.
    """
    from tldw_chatbook import config

    assert config.apply_settings_mutation_to_cli_config(
        {
            "image_generation": {
                "default_backend": "openrouter",
                "enabled_backends": ["openrouter", "swarmui"],
            }
        }
    ).file_replaced
    app = _build_test_app()
    # The private profile's config enables the splash, which outlasts the
    # wait for the initial screen; compose() runs after the factory patches.
    app._cli_no_splash = True
    async with app.run_test(size=size) as pilot:
        screen = await _open_real_settings_destination(app, pilot)

        for backend_id in BACKEND_IDS:
            row = screen.query_one(f"#settings-imagegen-backend-{backend_id}")
            test_btn = screen.query_one(f"#settings-imagegen-test-{backend_id}", Button)
            cb = screen.query_one(f"#settings-imagegen-enabled-{backend_id}", Checkbox)
            # task-7: eight rows (was six) no longer all fit within these
            # small terminal sizes without scrolling -- scroll each row into
            # view first (same pattern already used below for save_btn)
            # before checking its click target, so a row pushed off-screen
            # by the two new backends isn't mistaken for "something else
            # intercepts the click."
            row.scroll_visible(animate=False)
            await pilot.pause(0.1)
            row_right = row.region.x + row.region.width
            test_right = test_btn.region.x + test_btn.region.width
            assert test_right <= row_right, (
                f"{backend_id} @ {size}: Test button's right edge "
                f"({test_right}) is past its row's right edge ({row_right})"
            )
            assert cb.region.width < row.region.width, (
                f"{backend_id} @ {size}: Enabled checkbox claimed the "
                "row's full width (width:100% leaking in from elsewhere)"
            )
            widget, _offset = screen.screen.get_widget_at(*test_btn.region.center)
            assert widget is test_btn, (
                f"{backend_id} @ {size}: something else intercepts a click "
                f"at Test's own center point (got {widget!r} instead)"
            )

        editor = screen.query_one("#settings-imagegen-editor")
        assert editor.region.height == editor.virtual_size.height, (
            f"@ {size}: Backend settings editor region "
            f"({editor.region.height}) is shorter than its content "
            f"({editor.virtual_size.height}) -- starved by a competing "
            "1fr sibling"
        )

        save_btn = screen.query_one("#settings-imagegen-save", Button)
        save_btn.scroll_visible(animate=False)
        await pilot.pause(0.2)
        widget, _offset = screen.screen.get_widget_at(*save_btn.region.center)
        assert widget is save_btn, (
            f"@ {size}: Save button not reachable/clickable via scroll"
        )


# ---------------------------------------------------------------------------
# TASK-33641.3: the backend names. A 12-cell label column cut
# "ComfyUI (H3 image edit)" to "ComfyUI (H3" and ran "SD.cpp video" into
# "Not configured" with no gap. Image Gen and Video Gen share the row class,
# so one test covers every label of both panels, under the real stylesheet.
# The wider column needs the app's wide tier, so the host carries the mixin
# TldwCli does; 150 columns is where that tier starts. Below it the column
# stays 12 cells, and the 120 and 149 column sizes are what pin that rule:
# without it the shared 24-cell label pushes Test off the default row.
# ---------------------------------------------------------------------------


class _WideTierSettingsHarness(WideViewportTierMixin, _SettingsCssHarness):
    """The Settings CSS harness with the app's ``-wide-viewport`` class."""


async def _open_backends_panel(pilot, host, category, panel):
    await _settle(pilot)
    screen = _active_destination_screen(host)
    screen._select_category(category.value)
    deadline = time.monotonic() + 5.0
    while not screen.query(f"#settings-{panel}-default_backend"):
        assert time.monotonic() < deadline, f"the {panel} panel never loaded"
        await pilot.pause(0.02)
    return screen


def _painted_before_status(screen, label, status) -> str:
    """The cells painted on the name's line, from its column to the status."""
    return (
        screen._compositor.render_strips()[label.region.y]
        .crop(label.region.x, status.region.x)
        .text
    )


async def _wait_until_the_name_line_can_be_read(
    pilot, screen, label, status, subject, status_width=None
):
    """Wait for the row's layout and for its scroll into view to land.

    ``_painted_before_status`` reads the line at the name's row. The lower
    rows start outside the scroll clip, and until ``scroll_visible`` lands
    their label still has a region there: the line read at it is another
    widget's (a rule, or blank). A fixed pause does not bound that on a
    loaded machine. ``status_width`` also waits for a status text just
    written.
    """
    deadline = time.monotonic() + 5.0
    while not (
        label.region.width
        and status.region.width
        and status_width in (None, status.region.width)
        and screen.find_widget(label).clip.contains_region(label.region)
    ):
        assert time.monotonic() < deadline, (
            f"{subject}: the name's line was never laid out and scrolled into view"
        )
        await pilot.pause(0.02)


@pytest.mark.parametrize(
    "size", [(120, 45), (149, 45), (150, 45), (211, 44), (235, 52)]
)
@pytest.mark.parametrize("panel", ["imagegen", "videogen"])
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_backend_rows_paint_each_name_whole_before_one_status_column(size, panel):
    category, backend_ids, labels = (
        (SettingsCategoryId.IMAGE_GENERATION, BACKEND_IDS, BACKEND_LABELS)
        if panel == "imagegen"
        else (
            SettingsCategoryId.VIDEO_GENERATION,
            video_defaults.BACKEND_IDS,
            video_defaults.BACKEND_LABELS,
        )
    )
    host = _WideTierSettingsHarness(_build_test_app(), "settings")
    async with host.run_test(size=size) as pilot:
        screen = await _open_backends_panel(pilot, host, category, panel)

        status_columns = {}
        for backend_id in backend_ids:
            row = screen.query_one(f"#settings-{panel}-backend-{backend_id}")
            label = row.query_one(".settings-input-label", Static)
            status = row.query_one(".settings-imagegen-badge", Static)
            row.scroll_visible(animate=False)
            await _wait_until_the_name_line_can_be_read(
                pilot, screen, label, status, f"{backend_id} @ {size}"
            )
            painted = _painted_before_status(screen, label, status)
            name = labels[backend_id]
            if size[0] < host.WIDE_VIEWPORT_COLUMNS:
                assert label.region.width == 12, (
                    f"{backend_id} @ {size}: the name column is "
                    f"{label.region.width} cells below the wide tier, not 12"
                )
                # The column cuts the name, so only its start can be asked
                # for; that still tells the name's line from any other line.
                assert painted.strip() and name.startswith(painted.rstrip()), (
                    f"{backend_id} @ {size}: {painted!r} is painted before the "
                    f"status, not the start of the name {name!r}"
                )
            else:
                assert painted.startswith(f"{name} "), (
                    f"{backend_id} @ {size}: {painted!r} is painted before the "
                    f"status, not the whole name {name!r} and a blank cell"
                )
            # A cut name needs the gap too: the 12-cell column painted
            # "SD.cpp video" for "SD.cpp video (local)", flush to its status.
            assert painted.endswith(" "), (
                f"{backend_id} @ {size}: {painted!r} is painted right up to "
                "the status, with no blank cell"
            )
            # The default backend's row is the widest: it carries "★ Default".
            assert row.children[-1].region.right <= row.region.right, (
                f"{backend_id} @ {size}: the row's last control ends at "
                f"{row.children[-1].region.right}, past the row's right edge "
                f"({row.region.right})"
            )
            status_columns[backend_id] = status.region.x
        assert len(set(status_columns.values())) == 1, (
            f"@ {size}: the statuses start at different columns: {status_columns}"
        )


@pytest.mark.parametrize("size", [(211, 44), (235, 52)], ids=["211x44", "235x52"])
@pytest.mark.parametrize("panel", ["imagegen", "videogen"])
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_the_backend_editor_is_whole_and_save_reachable(size, panel):
    """Capture phase (TASK-33641.3): nothing sized Video Gen's panel or its
    backend editor, so both kept ``height: 1fr`` and the editor collapsed
    to one row, cutting Save off. Image Gen's 2026-07-25 fix (3058f378c1)
    sized its own two ids only; the same pin now holds for both panels."""
    category = (
        SettingsCategoryId.IMAGE_GENERATION
        if panel == "imagegen"
        else SettingsCategoryId.VIDEO_GENERATION
    )
    host = _WideTierSettingsHarness(_build_test_app(), "settings")
    async with host.run_test(size=size) as pilot:
        screen = await _open_backends_panel(pilot, host, category, panel)

        editor = screen.query_one(f"#settings-{panel}-editor")
        deadline = time.monotonic() + 5.0
        while not editor.region.height:  # the panel loaded; wait for its layout
            assert time.monotonic() < deadline, f"{panel} @ {size}: never laid out"
            await pilot.pause(0.02)
        assert editor.region.height == editor.virtual_size.height, (
            f"{panel} @ {size}: Backend settings editor region "
            f"({editor.region.height}) is shorter than its content "
            f"({editor.virtual_size.height})"
        )
        save_btn = screen.query_one(f"#settings-{panel}-save", Button)
        save_btn.scroll_visible(animate=False)
        deadline = time.monotonic() + 5.0
        while not screen.find_widget(save_btn).clip.contains_region(save_btn.region):
            assert time.monotonic() < deadline, (
                f"{panel} @ {size}: scrolling never brought Save into view "
                f"(Save {save_btn.region}, editor {editor.region})"
            )
            await pilot.pause(0.02)
        widget, _offset = screen.screen.get_widget_at(*save_btn.region.center)
        assert widget is save_btn, f"{panel} @ {size}: Save is not reachable"


@pytest.mark.parametrize("size", [(150, 45), (151, 45)])
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_a_long_probe_result_shortens_the_name_and_keeps_test_in_the_row(size):
    """A probe writes its result into the status in place, and it can be long.

    At 150 columns the row is 67 cells. With a fixed 24-cell name column
    "Reachable (auth unverified)" put Test outside the default backend's row
    and "Unreachable: connection refused" clipped it on every other row.

    The shortened name keeps a blank cell before the status. At 151 columns
    that second result leaves the default SwarmUI row 15 cells for the name,
    and a column with no padding painted "SwarmUI (local)Unreachable:
    connection refused".
    """
    host = _WideTierSettingsHarness(_build_test_app(), "settings")
    async with host.run_test(size=size) as pilot:
        screen = await _open_backends_panel(
            pilot, host, SettingsCategoryId.IMAGE_GENERATION, "imagegen"
        )
        default_rows = 0
        for badge in ("Reachable (auth unverified)", "Unreachable: connection refused"):
            for backend_id in BACKEND_IDS:
                row = screen.query_one(f"#settings-imagegen-backend-{backend_id}")
                label = row.query_one(".settings-input-label", Static)
                status = row.query_one(".settings-imagegen-badge", Static)
                marker = row.query_one(".settings-imagegen-default-marker", Static)
                test_btn = row.query_one(Button)
                screen._apply_image_gen_probe_result(
                    backend_id, badge, screen._image_gen_probe_session
                )
                row.scroll_visible(animate=False)
                await _wait_until_the_name_line_can_be_read(
                    pilot,
                    screen,
                    label,
                    status,
                    f"{backend_id} @ {size} with {badge!r}",
                    status_width=len(badge),
                )
                default_rows += bool(marker.region.width)
                assert test_btn.region.right <= row.region.right, (
                    f"{backend_id} @ {size} with {badge!r}: Test ends at "
                    f"{test_btn.region.right}, past the row's right edge "
                    f"({row.region.right})"
                )
                painted = _painted_before_status(screen, label, status)
                assert painted.endswith(" "), (
                    f"{backend_id} @ {size} with {badge!r}: {painted!r} is "
                    "painted right up to the status, with no blank cell"
                )
        assert default_rows, "no row carried the default marker"


# ---------------------------------------------------------------------------
# Qodo review of PR #901: stale default marker on Select clear, cached
# raw-section baseline.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_clearing_default_backend_select_clears_all_row_markers(
    request,
    scratch_config,
):
    """Fix 1: clearing the default-backend Select to Select.NULL must
    clear every row's "★ Default" marker too -- left unrefreshed, the OLD
    default's marker kept showing, inconsistent with the Select itself
    now showing nothing selected."""
    scratch_config(
        """
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        default_marker = panel.query_one(
            "#settings-imagegen-default-marker-openrouter", Static
        )
        assert "Default" in str(default_marker.renderable)

        select = panel.query_one("#settings-imagegen-default_backend", Select)
        select.value = Select.NULL
        await pilot.pause()

        for backend_id in BACKEND_IDS:
            marker = panel.query_one(
                f"#settings-imagegen-default-marker-{backend_id}", Static
            )
            assert str(marker.renderable) == "", (
                f"{backend_id}'s default marker should be cleared, got "
                f"{marker.renderable!r}"
            )


@pytest.mark.asyncio
@private_profile_test
async def test_raw_section_cache_reused_and_invalidated_at_exactly_three_points(
    request, scratch_config, monkeypatch
):
    """Fix 3: `_image_gen_raw_section()` must load the merged config ONCE
    per category session (lazily, on first access), never once per
    keystroke -- `SettingsConfigAdapter().load()` deepcopies the entire
    merged app config, and every `Input.Changed` staging handler reaches
    it for the "original" comparison value. Also verifies the cache is
    invalidated at exactly the three moments the on-disk truth can
    change: entering the category, after a successful Save, and after
    Revert -- via direct cache-state inspection (rather than counting
    load() calls through those specific transitions), since a field
    whose value happens to already be non-empty at (re)compose time fires
    its own spurious `Input.Changed` on mount (Task 5's established,
    verified behavior) and would otherwise confound a call-count
    assertion right at those same transitions.
    """
    scratch_config(
        """
[image_generation]
default_backend = "openrouter"
enabled_backends = ["openrouter"]
"""
    )
    load_calls: list[int] = []
    original_load = settings_screen_module.SettingsConfigAdapter.load

    def counting_load(self, *args, **kwargs):
        load_calls.append(1)
        return original_load(self, *args, **kwargs)

    monkeypatch.setattr(
        settings_screen_module.SettingsConfigAdapter, "load", counting_load
    )

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        assert screen._image_gen_raw_section_cache is None, (
            "opening the category must not itself trigger a load -- "
            "populated lazily, on the first REAL edit"
        )
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        model_input = panel.query_one(
            "#settings-imagegen-field-openrouter-default_model", Input
        )
        load_calls.clear()

        for value in ("o", "op", "ope", "open", "openr", "openro"):
            model_input.value = value
            await pilot.pause()

        assert len(load_calls) == 1, (
            f"expected exactly 1 SettingsConfigAdapter.load() call across "
            f"6 keystrokes, got {len(load_calls)}"
        )

        # A DIFFERENT field in the same session must still reuse the cache
        # -- this isn't a per-field cache, it's per category session.
        timeout_input = panel.query_one(
            "#settings-imagegen-field-openrouter-timeout_seconds", Input
        )
        timeout_input.value = "45"
        await pilot.pause()
        assert len(load_calls) == 1

        # Save is the second invalidation point. A post-save `recompose()`
        # legitimately repopulates the cache right away whenever a field's
        # newly-saved value is non-empty (that field's fresh `Input(value=
        # ...)` refires `Changed` on mount -- Task 5's established, verified
        # behavior), so asserting the cache stays `None` after Save doesn't
        # hold. Instead, poison the cache with a sentinel immediately before
        # the click: `_image_gen_raw_section()`'s lazy check is `if ... is
        # None`, so a non-None sentinel would be returned as-is (leaking
        # straight through) if the invalidation line were missing --
        # asserting the sentinel is gone afterwards pins the invalidation
        # line itself, independent of whatever happens to repopulate it.
        sentinel = {"__sentinel__": True}
        screen._image_gen_raw_section_cache = sentinel
        await _click_scrolled_settings_button(screen, pilot, "#settings-imagegen-save")
        await _wait_for_settings_text(screen, pilot, "Image Gen defaults saved.")
        assert screen._image_gen_raw_section_cache != sentinel, (
            "a successful Save must invalidate the cache"
        )

        # Stage a fresh edit, then Revert -- the third invalidation point,
        # verified the same sentinel way.
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)
        model_input = panel.query_one(
            "#settings-imagegen-field-openrouter-default_model", Input
        )
        model_input.value = "yet-another-model"
        await pilot.pause()
        screen._image_gen_raw_section_cache = sentinel
        await _click_scrolled_settings_button(
            screen, pilot, "#settings-imagegen-revert"
        )
        await pilot.pause()
        await _wait_for_image_gen_loaded(pilot)
        assert screen._image_gen_raw_section_cache != sentinel, (
            "Revert must invalidate the cache"
        )

        # Leaving and re-entering the category is the first invalidation
        # point -- must never linger warm from the visit above. Poisoned
        # the same sentinel way, right before the re-entry: by now the
        # saved config has non-empty per-backend field values, so the
        # panel's post-entry recompose would legitimately repopulate a
        # correctly-cleared cache via mount refire, the same as Save/
        # Revert above -- the sentinel isolates the entry invalidation
        # line itself from that noise.
        await _open_settings_category(pilot, "#settings-category-appearance")
        screen._image_gen_raw_section_cache = sentinel
        await _open_image_gen(pilot)
        assert screen._image_gen_raw_section_cache != sentinel, (
            "re-entering the category must invalidate the cache"
        )


# ---------------------------------------------------------------------------
# TASK-3402: ComfyUI H3 image settings and runtime refresh.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_comfyui_panel_fields_disclosure_and_narrow_geometry(
    request, scratch_config
):
    scratch_config("")
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(90, 24)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        await pilot.pause()
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)

        assert "ComfyUI (image edit)" in _visible_text(screen)
        for toml_key in (
            "base_url",
            "request_timeout_seconds",
            "connect_timeout_seconds",
            "poll_interval_seconds",
            "total_deadline_seconds",
            "default_seed",
            "default_steps",
            "default_sampler",
        ):
            panel.query_one(f"#settings-imagegen-field-comfyui-{toml_key}", Input)
        assert not list(panel.query("#settings-imagegen-field-comfyui-workflow"))
        assert not list(panel.query("#settings-imagegen-field-comfyui-model"))

        comfyui_section = panel.query_one("#settings-imagegen-editor-comfyui")
        disclosure = comfyui_section.query_one(
            "#settings-imagegen-comfyui-disclosure", Static
        )
        disclosure_text = str(disclosure.renderable)
        assert "source image and instruction" in disclosure_text
        assert "retains inputs and saved outputs" in disclosure_text
        comfyui_section.collapsed = False
        await pilot.pause()
        disclosure.scroll_visible(animate=False)
        await pilot.pause()
        assert disclosure.display and disclosure.region.height > 0

        title = screen.query_one(".settings-column-title", Static)
        for widget in (title, disclosure):
            assert widget.region.x >= 0
            assert widget.region.x + widget.region.width <= 90
            assert widget.region.y >= 0
            assert widget.region.y + widget.region.height <= 24


@pytest.mark.asyncio
@private_profile_test
async def test_comfyui_optional_fields_render_packaged_placeholder_and_clear_on_save(
    request, scratch_config, tmp_path
):
    scratch_config(
        """
[image_generation]
default_backend = "comfyui"
enabled_backends = ["comfyui"]

[image_generation.comfyui]
default_seed = 4
default_steps = 30
default_sampler = "euler"
"""
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)
        for key in ("default_seed", "default_steps", "default_sampler"):
            field = panel.query_one(f"#settings-imagegen-field-comfyui-{key}", Input)
            field.value = ""
        await pilot.pause()

        await _click_scrolled_settings_button(screen, pilot, "#settings-imagegen-save")
        await _wait_for_settings_text(screen, pilot, "Image Gen defaults saved.")

        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)
        for key in ("default_seed", "default_steps", "default_sampler"):
            field = panel.query_one(f"#settings-imagegen-field-comfyui-{key}", Input)
            assert field.value == ""
            assert field.placeholder == "Use packaged workflow"

    with open(Path(os.environ["TLDW_CONFIG_PATH"]), "rb") as stream:
        saved = tomllib.load(stream)
    comfyui = saved["image_generation"].get("comfyui", {})
    assert "default_seed" not in comfyui
    assert "default_steps" not in comfyui
    assert "default_sampler" not in comfyui


@pytest.mark.asyncio
@private_profile_test
async def test_failed_image_gen_persistence_does_not_reset_runtime(
    request, scratch_config, monkeypatch
):
    scratch_config("")
    resets: list[None] = []
    monkeypatch.setattr(
        settings_screen_module,
        "reset_image_generation_runtime",
        lambda: resets.append(None),
        raising=False,
    )
    monkeypatch.setattr(
        settings_screen_module,
        "apply_settings_mutation_to_cli_config",
        lambda section_values, *, delete_keys=None: ConfigMutationResult(
            False, False, "before_replace"
        ),
        raising=False,
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        field = screen.query_one("#settings-imagegen-field-comfyui-base_url", Input)
        field.value = "http://127.0.0.1:8288"
        await pilot.pause()
        await _click_scrolled_settings_button(screen, pilot, "#settings-imagegen-save")
        await _wait_for_settings_text(
            screen, pilot, "Failed to save Image Gen defaults."
        )

    assert resets == []


@pytest.mark.asyncio
@private_profile_test
async def test_mixed_image_gen_write_delete_failure_is_atomic_and_does_not_reset(
    request, scratch_config, monkeypatch, tmp_path
):
    scratch_config(
        """
[image_generation]
default_backend = "comfyui"
enabled_backends = ["comfyui"]

[image_generation.comfyui]
base_url = "http://127.0.0.1:8188"
default_seed = 7
"""
    )
    resets: list[None] = []
    atomic_calls = []
    from tldw_chatbook.config import save_settings_to_cli_config as real_atomic_save

    def fail_atomic_mutation(section_values, *, delete_keys=None):
        atomic_calls.append((section_values, delete_keys))
        return ConfigMutationResult(False, False, "before_replace")

    def old_split_write(_self, section_values):
        return real_atomic_save(section_values)

    monkeypatch.setattr(
        settings_screen_module,
        "reset_image_generation_runtime",
        lambda: resets.append(None),
        raising=False,
    )
    monkeypatch.setattr(
        settings_screen_module.SettingsConfigAdapter,
        "save_sections",
        old_split_write,
    )
    monkeypatch.setattr(
        settings_screen_module.SettingsConfigAdapter,
        "delete_values",
        lambda _self, _section, _keys: False,
    )
    monkeypatch.setattr(
        settings_screen_module,
        "apply_settings_mutation_to_cli_config",
        fail_atomic_mutation,
        raising=False,
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        panel = screen.query_one("#settings-imagegen-panel", ImageGenSettingsPanel)
        panel.query_one(
            "#settings-imagegen-field-comfyui-base_url", Input
        ).value = "http://127.0.0.1:8288"
        panel.query_one(
            "#settings-imagegen-field-comfyui-default_seed", Input
        ).value = ""
        await pilot.pause()
        await _click_scrolled_settings_button(screen, pilot, "#settings-imagegen-save")
        await _wait_for_settings_text(
            screen, pilot, "Failed to save Image Gen defaults."
        )

    with open(Path(os.environ["TLDW_CONFIG_PATH"]), "rb") as stream:
        saved = tomllib.load(stream)
    comfyui = saved["image_generation"]["comfyui"]
    assert comfyui == {
        "base_url": "http://127.0.0.1:8188",
        "default_seed": 7,
    }
    assert atomic_calls == [
        (
            {"image_generation.comfyui": {"base_url": "http://127.0.0.1:8288"}},
            {"image_generation.comfyui": ["default_seed"]},
        )
    ]
    assert resets == []


@pytest.mark.asyncio
@private_profile_test
async def test_post_replace_cache_failure_refreshes_image_runtime_and_reports_failure(
    request, scratch_config, monkeypatch, tmp_path
):
    import tldw_chatbook.config as app_config

    scratch_config(
        """
[image_generation]
default_backend = "comfyui"
enabled_backends = ["comfyui"]

[image_generation.comfyui]
base_url = "http://127.0.0.1:8188"
"""
    )
    before = get_image_generation_config(reload=True)

    def fail_cache_publication():
        raise RuntimeError("synthetic cache publication failure")

    monkeypatch.setattr(
        app_config, "_publish_runtime_config_unlocked", fail_cache_publication
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        screen.query_one(
            "#settings-imagegen-field-comfyui-base_url", Input
        ).value = "http://127.0.0.1:8288"
        await pilot.pause()
        await _click_scrolled_settings_button(screen, pilot, "#settings-imagegen-save")
        await _wait_for_settings_text(
            screen, pilot, "Failed to save Image Gen defaults."
        )
        after = get_image_generation_config()
        assert after is not before
        assert after.comfyui_image_base_url == "http://127.0.0.1:8288"

    with open(Path(os.environ["TLDW_CONFIG_PATH"]), "rb") as stream:
        saved = tomllib.load(stream)
    assert saved["image_generation"]["comfyui"]["base_url"] == ("http://127.0.0.1:8288")


@pytest.mark.asyncio
@private_profile_test
async def test_successful_image_gen_persistence_resets_runtime_exactly_once(
    request, scratch_config, monkeypatch
):
    scratch_config("")
    resets: list[None] = []
    monkeypatch.setattr(
        settings_screen_module,
        "reset_image_generation_runtime",
        lambda: resets.append(None),
        raising=False,
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _open_image_gen(pilot)
        field = screen.query_one("#settings-imagegen-field-comfyui-base_url", Input)
        field.value = "http://127.0.0.1:8288"
        await pilot.pause()
        await _click_scrolled_settings_button(screen, pilot, "#settings-imagegen-save")
        await _wait_for_settings_text(screen, pilot, "Image Gen defaults saved.")

    assert resets == [None]
