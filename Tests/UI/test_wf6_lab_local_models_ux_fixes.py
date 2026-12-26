"""Regression tests for Tier 2 · Workflow #6 (Local Model Setup & Server Lifecycle in Lab)."""

from __future__ import annotations

import sys

import pytest
from textual.widgets import Button, Input, Label, Static

from Tests.app_module_patches import set_app_global
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.Constants import TAB_CHAT, TAB_SETTINGS
from tldw_chatbook.config import get_cli_setting as _real_get_cli_setting
from tldw_chatbook.UI.Lab_Modules.lab_rail_layout import (
    LAB_RAIL_INSPECTOR,
    LAB_RAIL_LEFT,
)
from tldw_chatbook.UI.Lab_Modules.lab_server_status import (
    LAB_SERVER_SOURCES,
    read_server_rows,
    server_row_id,
)
from tldw_chatbook.UI.LLM_Management.vllm_profiles import (
    default_vllm_profile,
    default_vllm_python_environment,
)
from tldw_chatbook.UI.LLM_Management.vllm_setup import (
    VllmIssue,
    VllmLaunchDraft,
    VllmMode,
    VllmModelSource,
    VllmPreflightResult,
    VllmReadinessState,
    semantic_fingerprint,
)
from tldw_chatbook.UI.LLM_Management.vllm_setup_view import VllmSetupView
from tldw_chatbook.UI.LLM_Management_Window import (
    LLMManagementWindow,
    _normalize_local_handoff_endpoint,
    _parse_ollama_probe_target,
)
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Screens import lab_frame as lab_frame_module
from tldw_chatbook.UI.Screens import llm_screen as llm_screen_module
from tldw_chatbook.UI.Screens.llm_screen import LLMScreen

pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture(autouse=True)
def _deterministic_models_mount(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get_cli_setting(section, key=None, default=None):
        if section == "splash_screen" and key == "enabled":
            return False
        return _real_get_cli_setting(section, key, default)

    async def fake_probe(host: str = "127.0.0.1", port: int = 11434) -> bool:
        return False

    set_app_global(monkeypatch, "get_cli_setting", fake_get_cli_setting)
    monkeypatch.setattr(llm_screen_module, "_probe_local_server", fake_probe)


async def _wait_for(predicate, pilot, *, attempts: int = 80) -> bool:
    for _ in range(attempts):
        if predicate():
            return True
        await pilot.pause(0.02)
    return bool(predicate())


async def _push_models(app, pilot) -> tuple[LLMScreen, LLMManagementWindow]:
    screen = LLMScreen(app)
    await app.push_screen(screen)
    assert await _wait_for(
        lambda: (
            bool(screen.query(LLMManagementWindow))
            and screen.query_one(LLMManagementWindow).active_view == "llama-cpp"
        ),
        pilot,
    ), "Models screen did not finish deferred mount"
    await pilot.pause()
    return screen, screen.query_one(LLMManagementWindow)


class _RecordingLLMScreen(LLMScreen):
    """Capture NavigateToScreen messages instead of switching screens."""

    def __init__(self, app_instance) -> None:
        super().__init__(app_instance)
        self.navigations: list[tuple[str, dict | None]] = []

    def on_navigate_to_screen(self, message: NavigateToScreen) -> None:
        self.navigations.append((message.screen_name, message.screen_context))
        message.stop()


# --- WF6-01: F6 pane cycling & initial focus off #nav-* --------------------


@pytest.mark.asyncio
async def test_wf6_01_f6_cycles_visible_panes_and_initial_focus_leaves_nav():
    app = _build_test_app()
    notices: list[str] = []
    original_notify = app.notify

    def record_notify(message, *args, **kwargs):
        notices.append(str(message))
        return original_notify(message, *args, **kwargs)

    app.notify = record_notify  # type: ignore[method-assign]

    async with app.run_test(size=(120, 40)) as pilot:
        screen, _window = await _push_models(app, pilot)
        assert await _wait_for(
            lambda: (
                app.focused is not None
                and not (getattr(app.focused, "id", None) or "").startswith("nav-")
            ),
            pilot,
        ), f"initial focus stayed stranded on {app.focused!r}"

        # Initial focus lands on the active rail row when rail is visible.
        assert getattr(app.focused, "id", None) == "lab-models-row-llama-cpp"

        rail = screen.query_one("#lab-rail")
        body = screen.query_one("#lab-body")
        inspector_handle = screen.query_one("#lab-inspector-handle")

        # F6 #1: rail -> body
        await pilot.press("f6")
        await pilot.pause()
        assert app.focused is not None
        assert body in app.focused.ancestors, f"expected body focus, got {app.focused!r}"

        # F6 #2: body -> inspector handle (collapsed on first run)
        await pilot.press("f6")
        await pilot.pause()
        assert app.focused is not None
        assert inspector_handle in app.focused.ancestors_with_self, (
            f"expected inspector handle focus, got {app.focused!r}"
        )

        # F6 #3: inspector handle -> back to rail
        await pilot.press("f6")
        await pilot.pause()
        assert app.focused is not None
        assert rail in app.focused.ancestors, f"expected rail focus, got {app.focused!r}"

        assert not any(
            "No workbench pane focus target is available." in msg for msg in notices
        )


# --- WF6-02: 80x24 unclipped Browse buttons, wrapping descriptions, ephemeral rail ---


@pytest.mark.asyncio
async def test_wf6_02_narrow_80x24_keeps_browse_unclipped_and_rail_ephemeral(
    monkeypatch: pytest.MonkeyPatch,
):
    saved_layouts: list[object] = []
    monkeypatch.setattr(lab_frame_module, "save_rail_layout", saved_layouts.append)

    app = _build_test_app()
    async with app.run_test(size=(80, 24)) as pilot:
        screen, window = await _push_models(app, pilot)
        assert await _wait_for(
            lambda: screen.query_one("#lab-rail").display is False, pilot
        ), "LAB_RAIL_LEFT should auto-collapse ephemerally at 80x24"
        assert screen.query_one("#lab-rail-handle").display is True
        assert screen.rail_layout.is_collapsed(LAB_RAIL_LEFT) is False
        assert saved_layouts == [], "narrow auto-collapse must never persist rail layout"

        # Llama.cpp Browse button must be inside viewport and not clipped.
        llama_pane = window.query_one("#llm-view-llama-cpp")
        llama_browse = window.query_one("#llamacpp-browse-exec-button", Button)
        llama_browse.scroll_visible(animate=False)
        await pilot.pause()
        assert llama_browse.region.width > 0
        assert llama_browse.region.right <= llama_pane.content_region.right
        assert llama_browse.region.right <= app.size.width

        # Description wraps instead of clipping mid-word.
        desc = llama_pane.query_one(".description", Label)
        assert desc.region.width <= llama_pane.content_region.width
        assert desc.region.height >= 1

        # Ollama Browse button must also be inside viewport at 80x24.
        window.active_view = "ollama"
        assert await _wait_for(
            lambda: bool(window.query("#ollama-browse-exec-button")), pilot
        )
        await pilot.pause()
        ollama_pane = window.query_one("#llm-view-ollama")
        ollama_browse = window.query_one("#ollama-browse-exec-button", Button)
        ollama_browse.scroll_visible(animate=False)
        await pilot.pause()
        assert ollama_browse.region.width > 0
        assert ollama_browse.region.right <= ollama_pane.content_region.right
        assert ollama_browse.region.right <= app.size.width

        # Visiting vLLM must never call save_rail_layout either.
        window.active_view = "vllm"
        assert await _wait_for(lambda: bool(window.query(VllmSetupView)), pilot)
        await pilot.pause()
        assert saved_layouts == [], "vLLM rail adaptation must stay ephemeral"

        # Reopening Inspector while narrow must not trigger an infinite refresh loop.
        screen._ephemeral_rail_overrides.add(LAB_RAIL_INSPECTOR)
        assert screen.set_ephemeral_rail_collapsed(LAB_RAIL_INSPECTOR, True) is False
        screen._adapt_vllm_rails()
        await pilot.pause()


# --- WF6-03: Ollama custom URL parsing + Ollama/MLX-LM Console/Default handoff ---


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("", ("127.0.0.1", 11434)),
        ("http://localhost:11434", ("127.0.0.1", 11434)),
        ("http://127.0.0.1:11435", ("127.0.0.1", 11435)),
        ("http://192.168.1.50:11434", ("192.168.1.50", 11434)),
        ("https://ollama.lan.example", ("ollama.lan.example", 443)),
        ("https://ollama.lan.example:8443/v1", ("ollama.lan.example", 8443)),
        ("10.0.0.7:11436", ("10.0.0.7", 11436)),
        ("http://bad:notaport", None),
        ("not a url at all", None),
    ],
)
def test_wf6_03_parse_ollama_probe_target(
    raw_url: str, expected: tuple[str, int] | None
):
    assert _parse_ollama_probe_target(raw_url) == expected


@pytest.mark.asyncio
async def test_wf6_03_ollama_probes_custom_url_and_exposes_console_default_handoffs(
    monkeypatch: pytest.MonkeyPatch,
):
    probed: list[tuple[str, int]] = []

    async def recording_probe(host: str = "127.0.0.1", port: int = 11434) -> bool:
        probed.append((host, port))
        return (host, port) == ("192.168.1.50", 11435)

    monkeypatch.setattr(llm_screen_module, "_probe_local_server", recording_probe)

    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = _RecordingLLMScreen(app)
        await app.push_screen(screen)
        assert await _wait_for(
            lambda: (
                bool(screen.query(LLMManagementWindow))
                and screen.query_one(LLMManagementWindow).active_view == "llama-cpp"
            ),
            pilot,
        )
        window = screen.query_one(LLMManagementWindow)
        window.active_view = "ollama"
        assert await _wait_for(
            lambda: bool(window.query("#ollama-server-url")), pilot
        )
        await pilot.pause()

        # Default localhost:11434 is down -> buttons disabled.
        assert window.query_one("#ollama-use-console-button", Button).disabled is True
        assert window.query_one("#ollama-make-default-button", Button).disabled is True

        # Malformed non-empty URL must return False without silently probing localhost.
        probed.clear()
        url_input = window.query_one("#ollama-server-url", Input)
        url_input.value = "http://bad:notaport"
        assert await window._ollama_api_available() is False
        assert probed == []

        # Switch to custom LAN URL -> probe hits (192.168.1.50, 11435) and enables buttons.
        url_input.value = "http://192.168.1.50:11435"
        await window._update_ollama_api_state()
        await pilot.pause()

        assert ("192.168.1.50", 11435) in probed
        use_console = window.query_one("#ollama-use-console-button", Button)
        make_default = window.query_one("#ollama-make-default-button", Button)
        assert use_console.disabled is False
        assert make_default.disabled is False

        window.query_one("#ollama-show-model-name", Input).value = "llama3.2"
        use_console.press()
        await pilot.pause()
        make_default.press()
        await pilot.pause()

        assert screen.navigations == [
            (TAB_CHAT, {}),
            (
                TAB_SETTINGS,
                {
                    "category": "providers-models",
                    "provider": "ollama",
                    "model": "llama3.2",
                },
            ),
        ]


@pytest.mark.asyncio
async def test_wf6_03_and_05_mlx_above_fold_placeholder_prereq_and_handoffs():
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = _RecordingLLMScreen(app)
        await app.push_screen(screen)
        assert await _wait_for(
            lambda: (
                bool(screen.query(LLMManagementWindow))
                and screen.query_one(LLMManagementWindow).active_view == "llama-cpp"
            ),
            pilot,
        )
        window = screen.query_one(LLMManagementWindow)
        window.active_view = "mlx-lm"
        assert await _wait_for(
            lambda: bool(window.query("#mlx-start-server-button")), pilot
        )
        await pilot.pause()

        mlx_pane = window.query_one("#llm-view-mlx-lm")
        start_btn = window.query_one("#mlx-start-server-button", Button)
        use_console = window.query_one("#mlx-use-console-button", Button)
        make_default = window.query_one("#mlx-make-default-button", Button)
        model_input = window.query_one("#mlx-model-path", Input)
        prereq = window.query_one("#mlx-prereq-hint", Static)

        # WF6-05: Start button visible above the fold at 120x40.
        assert start_btn.is_on_screen
        assert start_btn.region.bottom <= mlx_pane.content_region.bottom
        # Clean placeholder without "e.g., " leading wrap trigger.
        assert model_input.placeholder == "mlx-community/Mistral-7B-4bit"
        assert "mlx-lm" in str(prereq.renderable)

        model_input.value = "mlx-community/Mistral-7B-4bit"
        window.query_one("#mlx-host", Input).value = "::1"
        use_console.press()
        await pilot.pause()
        make_default.press()
        await pilot.pause()

        assert screen.navigations == [
            (TAB_CHAT, {}),
            (
                TAB_SETTINGS,
                {
                    "category": "providers-models",
                    "provider": "mlx_lm",
                    "model": "mlx-community/Mistral-7B-4bit",
                },
            ),
        ]


# --- WF6-04: Scope Left/Right mode-strip bindings to #lab-mode-strip -------


@pytest.mark.asyncio
async def test_wf6_04_arrow_keys_do_not_hijack_body_buttons():
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        screen, window = await _push_models(app, pilot)
        browse = window.query_one("#llamacpp-browse-exec-button", Button)
        browse.focus()
        await pilot.pause()
        assert app.focused is browse

        await pilot.press("right")
        await pilot.pause()
        assert app.focused is browse, (
            f"pressing right on body button hijacked focus to {app.focused!r}"
        )

        # Global `]` still reaches the mode strip from the body.
        await pilot.press("right_square_bracket")
        await pilot.pause()
        assert getattr(app.focused, "id", None) == "lab-mode-speech"

        # Inside `#lab-mode-strip`, Left/Right walk the chips.
        await pilot.press("left")
        await pilot.pause()
        assert getattr(app.focused, "id", None) == "lab-mode-models"


# --- WF6-05 (vLLM defaults & copy) & WF6-06 (Transformers inspector row) ---


def test_wf6_05_vllm_default_python_environment_uses_real_interpreter():
    expected = default_vllm_python_environment()
    if sys.executable:
        assert expected == sys.executable
    assert default_vllm_profile().python_environment == expected


@pytest.mark.asyncio
async def test_wf6_05_vllm_fresh_profile_copy_clarifies_preset_vs_verified():
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        screen, window = await _push_models(app, pilot)
        window.active_view = "vllm"
        assert await _wait_for(lambda: bool(window.query(VllmSetupView)), pilot)
        # Wait for the initial profile load worker so it does not overwrite our state.
        assert await _wait_for(lambda: screen._vllm_profiles_loaded, pilot)
        await pilot.pause()
        view = window.query_one(VllmSetupView)

        # Fresh profile loaded by LLMScreen (repair_only=True) must not show a
        # contradictory checkmark on Model alongside "Setup incomplete".
        fresh_model_label = str(view.query_one("#vllm-check-model", Label).renderable)
        assert "✓" not in fresh_model_label
        assert "preset" in fresh_model_label.lower()

        draft = VllmLaunchDraft(
            mode=VllmMode.LOCAL,
            python_environment=default_vllm_python_environment(),
            model_source=VllmModelSource.HUGGING_FACE,
            model_value="Qwen/Qwen2.5-0.5B-Instruct",
        )
        # Failed preflight on vLLM installation: model still must not claim "✓ Model · selected".
        failed_preflight = VllmPreflightResult(
            generation=1,
            fingerprint=semantic_fingerprint(draft),
            issues=(VllmIssue("vllm_cli_unavailable", "python_environment"),),
        )
        view.apply_state(
            draft=draft,
            state=VllmReadinessState.NEEDS_ATTENTION,
            preflight=failed_preflight,
            connection=None,
            profiles_ready=True,
        )
        await pilot.pause()
        failed_model_label = str(view.query_one("#vllm-check-model", Label).renderable)
        assert "✓ Model · selected" not in failed_model_label
        assert "not verified" in failed_model_label.lower()


@pytest.mark.asyncio
async def test_wf6_06_inspector_lists_transformers_alongside_all_seven_servers():
    assert len(LAB_SERVER_SOURCES) == 6

    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        screen, _window = await _push_models(app, pilot)
        row = screen.query_one(f"#{server_row_id('Transformers')}", Static)
        assert "Transformers" in str(row.renderable)
        rows = read_server_rows(app)
        assert len(rows) == 7
        assert any(r.name == "Transformers" and r.running is False for r in rows)


# --- Final review regression tests (hysteresis, debounce/submit, endpoint validation) ---


@pytest.mark.asyncio
async def test_wf6_vllm_inspector_hysteresis_does_not_flip_flop_at_120x40():
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        screen, window = await _push_models(app, pilot)
        # Expand Inspector before entering vLLM so body starts <= 70 columns.
        screen.query_one("#lab-inspector-open", Button).press()
        await pilot.pause()
        assert screen.query_one("#lab-inspector").display is True

        window.active_view = "vllm"
        assert await _wait_for(lambda: bool(window.query(VllmSetupView)), pilot)
        # Let multiple refresh frames settle; inspector must stay collapsed without oscillating.
        for _ in range(5):
            await pilot.pause(0.05)

        assert LAB_RAIL_INSPECTOR in screen._ephemeral_collapsed_rails
        assert screen.query_one("#lab-inspector").display is False
        # Re-invoking adaptation at ~85 cols must not reopen inspector (restore threshold > 89).
        screen._adapt_vllm_rails()
        await pilot.pause(0.05)
        assert LAB_RAIL_INSPECTOR in screen._ephemeral_collapsed_rails
        assert screen.query_one("#lab-inspector").display is False


@pytest.mark.asyncio
async def test_wf6_ollama_url_changed_debounces_and_submitted_probes_immediately(
    monkeypatch: pytest.MonkeyPatch,
):
    probed: list[tuple[str, int]] = []

    async def recording_probe(host: str = "127.0.0.1", port: int = 11434) -> bool:
        probed.append((host, port))
        return True

    monkeypatch.setattr(llm_screen_module, "_probe_local_server", recording_probe)

    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        _screen, window = await _push_models(app, pilot)
        window.active_view = "ollama"
        assert await _wait_for(lambda: bool(window.query("#ollama-server-url")), pilot)
        await pilot.pause(0.1)
        probed.clear()

        url_input = window.query_one("#ollama-server-url", Input)
        url_input.value = "http://10.0.0.8:11435"
        await pilot.pause(0.05)
        # Debounce timer armed after Input.Changed.
        assert window._ollama_url_probe_timer is not None
        assert await _wait_for(
            lambda: ("10.0.0.8", 11435) in probed, pilot, attempts=80
        )

        # Input.Submitted cancels any pending timer and probes immediately.
        probed.clear()
        url_input.focus()
        url_input.value = "http://10.0.0.9:11436"
        await pilot.press("enter")
        assert await _wait_for(
            lambda: ("10.0.0.9", 11436) in probed, pilot, attempts=40
        )


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "http://@127.0.0.1:11434",
        "http://:@127.0.0.1:11434",
        "http://user:pass@127.0.0.1:11434",
        "http://127.0.0.1:0",
        "http://127.0.0.1:70000",
        "http://127.0.0.1:11434/a b",
        "http://bad host:11434",
        "http://127.0.0.1:11434?x=1",
        "http://127.0.0.1:11434#frag",
        "ftp://127.0.0.1:11434",
    ],
)
def test_wf6_normalize_local_handoff_endpoint_rejects_malformed_inputs(bad_url: str):
    assert _normalize_local_handoff_endpoint(bad_url) is None


@pytest.mark.asyncio
async def test_wf6_mlx_host_validation_rejects_scheme_path_and_credentials():
    app = _build_test_app()
    notices: list[str] = []
    original_notify = app.notify

    def record_notify(message, *args, **kwargs):
        notices.append(str(message))
        return original_notify(message, *args, **kwargs)

    app.notify = record_notify  # type: ignore[method-assign]

    async with app.run_test(size=(120, 40)) as pilot:
        screen = _RecordingLLMScreen(app)
        await app.push_screen(screen)
        assert await _wait_for(
            lambda: (
                bool(screen.query(LLMManagementWindow))
                and screen.query_one(LLMManagementWindow).active_view == "llama-cpp"
            ),
            pilot,
        )
        window = screen.query_one(LLMManagementWindow)
        window.active_view = "mlx-lm"
        assert await _wait_for(lambda: bool(window.query("#mlx-host")), pilot)
        await pilot.pause()

        host_input = window.query_one("#mlx-host", Input)
        use_console = window.query_one("#mlx-use-console-button", Button)
        for bad_host in (
            "http://127.0.0.1",
            "127.0.0.1/path",
            "127.0.0.1?a=1",
            "127.0.0.1#frag",
            "user@127.0.0.1",
            "127.0.0.1 extra",
        ):
            host_input.value = bad_host
            notices.clear()
            use_console.press()
            await pilot.pause()
            assert screen.navigations == []
            assert any("valid MLX-LM host" in msg for msg in notices)

        # Valid host posts navigation and shows honest Console handoff copy.
        host_input.value = "127.0.0.1"
        notices.clear()
        use_console.press()
        await pilot.pause()
        assert screen.navigations == [(TAB_CHAT, {})]
        assert any("model switcher" in msg for msg in notices)
