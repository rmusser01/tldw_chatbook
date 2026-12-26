"""Regression tests for Tier 4 Workflow #17 (Media Generation UX fixes)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Button, Collapsible, Input, Label, Select, Static, TextArea

from Tests.UI.consolidated_css import ConsolidatedCSSApp
from Tests.UI.test_destination_shells import (
    DestinationHarness,
    _active_destination_screen,
    _build_test_app,
)
from Tests.UI.test_settings_narrow_layout import _SettingsCssHarness, _settle
from tldw_chatbook.Image_Generation.exceptions import (
    ImageGenerationError,
    friendly_image_generation_error,
)
from tldw_chatbook.UI.image_gen_command_provider import ImageGenCommandProvider
from tldw_chatbook.UI.Screens.image_gen_demo_screen import ImageGenDemoScreen
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Settings_Modules import (
    settings_image_gen_defaults as image_defaults,
    settings_video_gen_defaults as video_defaults,
)
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.Widgets.Console.console_generate_image_modal import (
    ConsoleGenerateImageModal,
)
from tldw_chatbook.Widgets.settings_image_gen_panel import _DEMO_HINT_TEXT
from tldw_chatbook.state.settings_config_models import SettingsCategoryId


# ---------------------------------------------------------------------------
# WF17-01: Palette hint alignment & backend row geometry
# ---------------------------------------------------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_wf17_01_palette_matches_both_dev_label_and_demo_alias():
    app = ConsolidatedCSSApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        provider = ImageGenCommandProvider(app.screen)

        dev_hits = [hit async for hit in provider.search("Image Gen (dev)")]
        short_hits = [hit async for hit in provider.search("Image Gen")]
        demo_hits = [hit async for hit in provider.search("Image Generation demo")]

        assert len(dev_hits) == 1
        assert len(short_hits) == 1
        assert len(demo_hits) == 1
        assert "Image Gen (dev)" in _DEMO_HINT_TEXT


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_wf17_01_image_gen_test_button_stays_in_viewport_after_long_probe(size):
    host = _SettingsCssHarness(_build_test_app(), "settings")
    async with host.run_test(size=size) as pilot:
        await _settle(pilot)
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.IMAGE_GENERATION.value)
        for _ in range(100):
            if screen.query("#settings-imagegen-test-swarmui"):
                break
            await pilot.pause(0.05)
        await pilot.pause()

        row = screen.query_one("#settings-imagegen-backend-swarmui")
        test_btn = screen.query_one("#settings-imagegen-test-swarmui", Button)
        row.scroll_visible(animate=False)
        await pilot.pause()

        assert test_btn.region.right <= row.region.right
        assert test_btn.region.right <= size[0]

        # Probe expands status to "Unreachable: connection refused": Test must
        # still remain inside both the row and the terminal viewport.
        screen._apply_image_gen_probe_result(
            "swarmui",
            "Unreachable: connection refused",
            screen._image_gen_probe_session,
        )
        await pilot.pause()
        row.scroll_visible(animate=False)
        await pilot.pause()

        status = screen.query_one("#settings-imagegen-status-swarmui", Static)
        assert str(status.renderable) == "Unreachable: connection refused"
        assert test_btn.region.right <= row.region.right
        assert test_btn.region.right <= size[0]


# ---------------------------------------------------------------------------
# WF17-02: ImageGenDemoScreen usability & friendly socket error recovery
# ---------------------------------------------------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_wf17_02_demo_screen_scroll_labels_focus_error_and_escape(monkeypatch):
    import tldw_chatbook.UI.Screens.image_gen_demo_screen as scr

    monkeypatch.setattr(
        scr,
        "list_image_models_for_catalog",
        lambda: [{"name": "swarmui", "is_configured": True}],
    )

    def fail_conn(_req):
        raise ImageGenerationError(
            "SwarmUI request failed: [Errno 61] Connection refused"
        )

    monkeypatch.setattr(scr, "run_generation", fail_conn)

    app = ConsolidatedCSSApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        base_screen = app.screen
        await app.push_screen(ImageGenDemoScreen(app))
        await pilot.pause()

        demo = app.screen
        assert isinstance(demo, ImageGenDemoScreen)
        assert isinstance(demo.query_one("#imagegen-demo"), VerticalScroll)

        prompt_input = demo.query_one("#imagegen-prompt", TextArea)
        neg_input = demo.query_one("#imagegen-negative", TextArea)
        assert app.focused is prompt_input
        assert prompt_input.placeholder
        assert neg_input.placeholder

        label_texts = [str(lbl.renderable) for lbl in demo.query(Label)]
        assert "Prompt" in label_texts
        assert "Negative prompt (optional)" in label_texts

        image_box = demo.query_one("#imagegen-image", Static)
        assert image_box.region.height >= 10

        footer = demo.query_one(AppFooterStatus)
        assert "close" in footer.shortcut_text.lower()

        # F6 pane cycling moves focus cleanly.
        demo.action_focus_next_workbench_pane()
        await pilot.pause()
        assert app.focused is neg_input

        # Trigger connection-refused error -> friendly recovery copy.
        prompt_input.text = "a lighthouse"
        await pilot.click("#imagegen-generate")
        status = demo.query_one("#imagegen-status", Static)
        for _ in range(80):
            await pilot.pause(0.05)
            text = str(status.renderable)
            if "Could not reach" in text:
                break
        rendered = str(status.renderable)
        assert "Could not reach swarmui" in rendered
        assert "Settings ▸ Image Generation (F4)" in rendered
        assert "[Errno 61]" not in rendered

        # Escape pops the screen cleanly even when TextArea has focus.
        prompt_input.focus()
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is base_screen


def test_wf17_02_friendly_image_generation_error_translates_socket_errors():
    cfg = SimpleNamespace(swarmui_base_url="http://127.0.0.1:7801")
    translated = friendly_image_generation_error(
        "swarmui",
        ImageGenerationError("SwarmUI request failed: [Errno 61] Connection refused"),
        cfg=cfg,
    )
    assert translated == (
        "Could not reach swarmui at http://127.0.0.1:7801. Start the local server "
        "or pick another backend in Settings ▸ Image Generation (F4)."
    )
    assert friendly_image_generation_error("swarmui", RuntimeError("bad prompt")) is None


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_wf17_02_console_image_controller_translates_connection_refused(
    monkeypatch,
):
    from tldw_chatbook.Chat.console_command_grammar import CommandParse
    from tldw_chatbook.Chat.console_generate_image import BatchResult
    from tldw_chatbook.UI.Console_Modules import image as image_mod

    system_messages: list[str] = []

    async def append_system(text: str, **_kwargs):
        system_messages.append(text)

    fake_cfg = SimpleNamespace(
        default_backend="swarmui",
        default_batch=1,
        max_variants_per_message=4,
        context_llm_enabled=False,
        context_llm_turns=4,
        context_llm_timeout_seconds=10.0,
        swarmui_base_url="http://127.0.0.1:7801",
    )
    monkeypatch.setattr(image_mod, "get_image_generation_config", lambda: fake_cfg)
    monkeypatch.setattr(
        image_mod,
        "list_image_models_for_catalog",
        lambda: [{"name": "swarmui", "is_configured": True}],
    )
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_generate_image.run_generation_batch",
        lambda **_kwargs: BatchResult(
            successes=[],
            errors=["SwarmUI request failed: [Errno 61] Connection refused"],
        ),
    )

    fake_session = SimpleNamespace(id="sess-1")
    fake_store = SimpleNamespace(
        workspace_context=SimpleNamespace(active_workspace_id="default"),
        ensure_session=lambda **_kw: fake_session,
        messages_for_session=lambda _sid: [],
    )
    controller = image_mod.ConsoleImageController(
        screen=SimpleNamespace(is_mounted=True),
        app_instance=SimpleNamespace(notify=lambda *_a, **_kw: None),
        ensure_console_image_view=lambda: (None, None),
        recent_console_image_messages=lambda _m: [],
        console_image_default_mode=lambda: "pixels",
        console_generation_browse=lambda: {},
        sync_native_console_chat_ui=lambda: asyncio.sleep(0),
        ensure_console_chat_store=lambda: fake_store,
        build_console_provider_selection=lambda: None,
        ensure_console_provider_gateway=lambda: None,
        console_image_preparing=lambda: set(),
        current_console_chat_store=lambda: fake_store,
        console_composer_or_none=lambda: None,
        console_visible_draft_session_id=lambda: "sess-1",
        append_native_console_system_message=append_system,
        request_console_control_bar_sync=lambda: None,
        default_console_session_settings=lambda: None,
        clear_console_composer_draft=lambda: None,
    )

    await controller._console_command_generate_image(
        CommandParse(kind="command", name="generate-image", args="a sunny meadow")
    )
    assert len(system_messages) == 1
    assert "Could not reach swarmui at http://127.0.0.1:7801" in system_messages[0]
    assert "Settings ▸ Image Generation (F4)" in system_messages[0]
    assert "[Errno 61]" not in system_messages[0]


# ---------------------------------------------------------------------------
# WF17-03 & WF17-04: Labels, ComfyUI disclosure, s/r footer, Video Gen Test, Modal
# ---------------------------------------------------------------------------


def test_wf17_03_no_h3_jargon_in_media_gen_backend_labels():
    for label in image_defaults.BACKEND_LABELS.values():
        assert "H3" not in label, label
    for label in video_defaults.BACKEND_LABELS.values():
        assert "H3" not in label, label
    assert image_defaults.BACKEND_LABELS["comfyui"] == "ComfyUI (image edit)"
    assert video_defaults.BACKEND_LABELS["minimax"] == "MiniMax (cloud)"


def test_wf17_03_image_and_video_gen_advertise_save_and_revert_shortcuts():
    screen = SettingsScreen(SimpleNamespace(unified_mcp_service=None))
    for category in (
        SettingsCategoryId.IMAGE_GENERATION,
        SettingsCategoryId.VIDEO_GENERATION,
    ):
        shortcuts = screen._category_footer_shortcuts(category)
        assert ("s", "save category") in shortcuts
        assert ("r", "revert category") in shortcuts


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_wf17_03_comfyui_disclosure_lives_inside_comfyui_collapsible():
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(140, 45)) as pilot:
        await _settle(pilot)
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.IMAGE_GENERATION.value)
        for _ in range(100):
            if screen.query("#settings-imagegen-editor-comfyui"):
                break
            await pilot.pause(0.05)
        await pilot.pause()

        comfyui_section = screen.query_one(
            "#settings-imagegen-editor-comfyui", Collapsible
        )
        disclosure = screen.query_one("#settings-imagegen-comfyui-disclosure", Static)
        assert comfyui_section in disclosure.ancestors


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_wf17_04_video_gen_panel_has_test_buttons_and_honest_local_status(
    monkeypatch,
):
    host = _SettingsCssHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 40)) as pilot:
        await _settle(pilot)
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.VIDEO_GENERATION.value)
        for _ in range(100):
            if screen.query("#settings-videogen-test-comfyui"):
                break
            await pilot.pause(0.05)
        await pilot.pause()

        comfyui_status = screen.query_one("#settings-videogen-status-comfyui", Static)
        assert str(comfyui_status.renderable) == "Local (unverified)"

        for backend_id in video_defaults.BACKEND_IDS:
            row = screen.query_one(f"#settings-videogen-backend-{backend_id}")
            btn = screen.query_one(f"#settings-videogen-test-{backend_id}", Button)
            assert btn.region.right <= row.region.right

        # Probe result updates badge in place and keeps Test button inside row.
        screen._apply_video_gen_probe_result(
            "comfyui",
            "Unreachable: connection refused",
            screen._video_gen_probe_session,
        )
        await pilot.pause()
        assert str(comfyui_status.renderable) == "Unreachable: connection refused"
        comfyui_row = screen.query_one("#settings-videogen-backend-comfyui")
        comfyui_btn = screen.query_one("#settings-videogen-test-comfyui", Button)
        assert comfyui_btn.region.right <= comfyui_row.region.right


def test_wf17_04_video_gen_probe_backend_sd_cpp_and_comfyui(tmp_path, monkeypatch):
    res = video_defaults.probe_backend("stable_diffusion_cpp", {}, None)
    assert res == video_defaults.VideoGenProbeResult(
        ok=False, badge="Binary missing or not executable"
    )

    monkeypatch.setattr(
        image_defaults,
        "_guarded_get",
        lambda _url, headers=None: (None, "Unreachable: connection refused"),
    )
    res_comfy = video_defaults.probe_backend(
        "comfyui", {"base_url": "http://127.0.0.1:8188"}, None
    )
    assert res_comfy == video_defaults.VideoGenProbeResult(
        ok=False, badge="Unreachable: connection refused"
    )


@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_wf17_04_console_generate_image_modal_height_budget_and_labels(size):
    app = ConsolidatedCSSApp()
    async with app.run_test(size=size) as pilot:
        modal = ConsoleGenerateImageModal(
            backends=("swarmui", "openrouter"),
            styles={"anime": "Anime", "photo": "Photoreal"},
            backend_labels={
                "swarmui": "SwarmUI (local) · local (unverified)",
                "openrouter": "OpenRouter · not configured",
            },
        )
        await app.push_screen(modal)
        await pilot.pause()

        root = modal.query_one("#console-generate-image-modal")
        body = modal.query_one("#console-generate-image-body", VerticalScroll)
        style_select = modal.query_one("#console-generate-image-style", Select)
        preview = modal.query_one("#console-generate-image-preview", Static)
        cancel_btn = modal.query_one("#console-generate-image-cancel", Button)
        accept_btn = modal.query_one("#console-generate-image-accept", Button)

        # Action buttons stay completely inside modal and screen at both sizes.
        for btn in (cancel_btn, accept_btn):
            assert root.content_region.contains_region(btn.region)
            assert app.screen.region.contains_region(btn.region)

        # At 120x40, Style selector and preview fit cleanly without clipping.
        if size == (120, 40):
            assert body.content_region.contains_region(style_select.region)
            assert body.content_region.contains_region(preview.region)

        # Readiness labels appear in Select options while command uses raw backend id.
        backend_select = modal.query_one("#console-generate-image-backend", Select)
        backend_select.value = "swarmui"
        modal.query_one("#console-generate-image-prompt", Input).value = "red fox"
        await pilot.pause()
        assert modal._current_command() == "/generate-image :swarmui red fox"


def test_wf17_04_video_gen_comfyui_rejects_query_and_subpath_urls(monkeypatch):
    """ComfyUI video probe normalizes origin and refuses query/subpath URLs without probing."""
    called: list[str] = []

    def fail_if_called(url, headers=None):
        called.append(url)
        return 200, None

    monkeypatch.setattr(image_defaults, "_guarded_get", fail_if_called)
    for bad_url in (
        "http://127.0.0.1:8188/api/v1",
        "http://127.0.0.1:8188?token=secret",
        "http://user:pass@127.0.0.1:8188",
    ):
        res = video_defaults.probe_backend("comfyui", {"base_url": bad_url}, None)
        assert res == video_defaults.VideoGenProbeResult(
            ok=False, badge="Unreachable: invalid origin"
        )
    assert called == []


def test_wf17_02_friendly_image_generation_error_sanitizes_url_and_zero_addr():
    """friendly_image_generation_error strips userinfo/path/query/fragment and treats 0.0.0.0 as non-loopback."""
    from tldw_chatbook.Image_Generation.exceptions import _is_loopback_url

    assert _is_loopback_url("http://0.0.0.0:7801") is False

    cfg = SimpleNamespace(
        swarmui_base_url="http://user:secret@127.0.0.1:7801/api?token=xyz#frag"
    )
    translated = friendly_image_generation_error(
        "swarmui",
        ImageGenerationError("SwarmUI request failed: [Errno 61] Connection refused"),
        cfg=cfg,
    )
    assert translated is not None
    assert "http://127.0.0.1:7801" in translated
    for leak in ("user", "secret", "/api", "token", "xyz", "frag"):
        assert leak not in translated


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_wf17_02_demo_screen_renders_rich_markup_brackets_literally(monkeypatch):
    """Rich markup brackets in ImageGenDemoScreen prompt/error render safely with markup=False."""
    import tldw_chatbook.UI.Screens.image_gen_demo_screen as scr

    monkeypatch.setattr(
        scr,
        "list_image_models_for_catalog",
        lambda: [{"name": "swarmui", "is_configured": True}],
    )

    def fail_markup(_req):
        raise RuntimeError("broken [/bold][red] bracket error")

    monkeypatch.setattr(scr, "run_generation", fail_markup)

    app = ConsolidatedCSSApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await app.push_screen(ImageGenDemoScreen(app))
        await pilot.pause()
        demo = app.screen
        assert isinstance(demo, ImageGenDemoScreen)

        status = demo.query_one("#imagegen-status", Static)
        meta = demo.query_one("#imagegen-meta", Static)
        assert status._render_markup is False
        assert meta._render_markup is False

        demo.query_one("#imagegen-prompt", TextArea).text = "[bold red]a fox[/bold red]"
        await pilot.click("#imagegen-generate")
        for _ in range(80):
            await pilot.pause(0.05)
            if "broken [/bold][red]" in str(status.renderable):
                break
        assert "broken [/bold][red] bracket error" in str(status.renderable)

        demo._apply_result("ok-pixels", "prompt='[bold red]a fox[/bold red]'")
        await pilot.pause()
        assert "[bold red]a fox[/bold red]" in str(meta.renderable)

