"""Settings ▸ Agents: preset routing, sub-agent defaults, override policy,
and the "Test routing" dry-run (ADR-344, TASK-32477 task 9).

Harness conventions follow Tests/UI/test_settings_agents_category.py
(PanelHarness + runs_db fixture); config isolation follows
Tests/Widgets/test_console_endpoint_template_modal.py (TLDW_CONFIG_PATH at a
tmp path + force reloads), plus the TLDW_AGENTS_* env tier pinned off so the
loader's env-first precedence (Agents/run_log.py ``_setting``) cannot leak
the developer machine's environment into the assertions.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
from textual.app import App
from textual.widgets import Button, Input, Select, Static, TextArea

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.UI.consolidated_css import APP_STYLESHEETS
from Tests.UI.test_destination_shells import _static_text
from tldw_chatbook import config as config_module
from tldw_chatbook.Agents.agent_models import AgentDefinition, definition_from_row
from tldw_chatbook.Agents.agent_routing import load_agents_routing_config
from tldw_chatbook.Widgets.settings_agents_panel import AgentsSettingsPanel

pytestmark = pytest.mark.bootstrap_profile


#: A registry entry (llama.cpp family is keyless) plus a configured built-in
#: model, shaped like Tests/Agents/test_agent_routing.py's APP_CFG.
APP_CONFIG = {
    "custom_endpoints": {
        "qwen-local": {
            "display_name": "Qwen Local",
            "family": "llama_cpp",
            "base_url": "http://127.0.0.1:8080",
        }
    },
    "api_settings": {"llama_cpp": {"model": "llama-3-8b"}},
}

_AGENTS_ENV_KEYS = (
    "TLDW_AGENTS_SUBAGENT_DEFAULT_PROVIDER",
    "TLDW_AGENTS_SUBAGENT_DEFAULT_MODEL",
    "TLDW_AGENTS_SPAWN_OVERRIDE_ENABLED",
    "TLDW_AGENTS_SPAWN_OVERRIDE_ALLOWLIST",
    "TLDW_AGENTS_MAX_LIVE_SUBAGENTS",
    "TLDW_AGENTS_CHILD_MAX_WALL_SECONDS",
)

#: Readiness fake: every provider resolves as ready (the resolver's own
#: ``readiness=`` seam, mirrored from Tests/Agents/test_agent_routing.py).
READY = lambda _cfg, _provider: None  # noqa: E731


@pytest.fixture()
def runs_db(tmp_path):
    return owned_agent_runs_db(tmp_path / "agent_runs.db", client_id="test")


@pytest.fixture()
def isolated_config(tmp_path, monkeypatch):
    """Route the atomic config writer/loader at a tmp file; pin env tier off."""
    for env_key in _AGENTS_ENV_KEYS:
        monkeypatch.delenv(env_key, raising=False)
    # Keep the source-bound profile selected before config import.
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    original = config_path.read_bytes()
    config_module.load_settings(force_reload=True)
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    try:
        yield config_path
    finally:
        config_path.write_bytes(original)
        config_module.load_settings(force_reload=True)
        config_module.load_cli_config_and_ensure_existence(force_reload=True)


class PanelHarness(App):
    """Use the actual scrollable Settings form and control geometry."""

    CSS_PATH: ClassVar[list[str]] = [str(path) for path in APP_STYLESHEETS]

    def __init__(self, panel):
        super().__init__()
        self._panel = panel

    def compose(self):
        yield self._panel


def _make_panel(runs_db, app_config=None, **kwargs) -> AgentsSettingsPanel:
    return AgentsSettingsPanel(
        app_instance=SimpleNamespace(
            app_config=APP_CONFIG if app_config is None else app_config
        ),
        runs_db=runs_db,
        **kwargs,
    )


def _fill_valid_preset_form(panel) -> None:
    panel.query_one("#agents-name-input", Input).value = "researcher"
    panel.query_one("#agents-instructions-area", TextArea).text = "Cite sources."


async def _click_save(panel, pilot) -> None:
    panel.query_one("#agents-save-button", Button).scroll_visible(animate=False)
    await pilot.pause()
    assert await pilot.click("#agents-save-button")


@pytest.mark.asyncio
async def test_panel_saves_preset_routing(runs_db, isolated_config):
    panel = _make_panel(runs_db)
    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        _fill_valid_preset_form(panel)
        panel.query_one(
            "#agents-provider-select", Select
        ).value = "custom-ep:qwen-local"
        panel.query_one("#agents-model-input", Input).value = "qwen3.8-27b"
        panel.query_one(
            "#agents-params-area", TextArea
        ).text = "temperature = 0.2"
        panel.query_one("#agents-fallback-models-area", TextArea).text = (
            "llama_cpp/backup\ncustom-ep:qwen-local/alternate"
        )
        await _click_save(panel, pilot)
        await pilot.pause()
    rows = runs_db.list_agent_definitions()
    assert len(rows) == 1
    loaded = definition_from_row(rows[0])
    assert loaded.provider == "custom-ep:qwen-local"
    assert loaded.model == "qwen3.8-27b"
    assert loaded.params == (("temperature", 0.2),)
    assert loaded.fallback_models == (
        ("llama_cpp", "backup"),
        ("custom-ep:qwen-local", "alternate"),
    )


@pytest.mark.asyncio
async def test_panel_rejects_bad_param_key_on_save(runs_db, isolated_config):
    panel = _make_panel(runs_db)
    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        _fill_valid_preset_form(panel)
        panel.query_one(
            "#agents-params-area", TextArea
        ).text = "temprature = 0.2"
        await _click_save(panel, pilot)
        await pilot.pause()
        status = panel.query_one("#agents-status", Static)
        assert "temprature" in _static_text(status)
    # Save is gated: neither the preset row nor the [agents] keys persist
    # (the ensured config file may carry an [agents] section from defaults,
    # so assert on the routing keys themselves, not the section).
    assert runs_db.list_agent_definitions() == []
    raw = (
        tomllib.loads(isolated_config.read_text())
        if isolated_config.exists()
        else {}
    )
    assert "subagent_default_provider" not in raw.get("agents", {})


@pytest.mark.asyncio
async def test_panel_flags_stale_allowlist_slug(runs_db, isolated_config):
    isolated_config.write_text(
        '[agents]\nspawn_override_allowlist = ["custom-ep:deleted-slug"]\n'
    )
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    panel = _make_panel(runs_db)
    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        # The stale entry loads into the editor for the user to see.
        assert "custom-ep:deleted-slug" in panel.query_one(
            "#agents-override-allowlist-area", TextArea
        ).text
        _fill_valid_preset_form(panel)
        panel.query_one(
            "#agents-default-model-input", Input
        ).value = "qwen3.8-27b"
        await _click_save(panel, pilot)
        await pilot.pause()
        warning = panel.query_one("#agents-allowlist-warning", Static)
        assert "custom-ep:deleted-slug" in _static_text(warning)
    raw = tomllib.loads(isolated_config.read_text())
    # The stale allowlist value is left UNTOUCHED — never silently rewritten —
    # while the unaffected keys still save.
    assert raw["agents"]["spawn_override_allowlist"] == ["custom-ep:deleted-slug"]
    assert raw["agents"]["subagent_default_model"] == "qwen3.8-27b"


@pytest.mark.asyncio
async def test_test_routing_reports_readiness(runs_db, isolated_config):
    runs_db.create_agent_definition(
        AgentDefinition(
            name="alpha",
            instructions="A.",
            provider="custom-ep:qwen-local",
            model="qwen3.8-27b",
        )
    )
    runs_db.create_agent_definition(
        AgentDefinition(
            name="beta",
            instructions="B.",
            provider="custom-ep:deleted-slug",
        )
    )
    panel = _make_panel(runs_db, routing_readiness=READY)
    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        # The routing block sits at the bottom of the form's VerticalScroll;
        # pilot.click refuses out-of-view targets, so scroll it in first.
        # animate=False: the default animated scroll races the click — the
        # pilot can compute target coordinates mid-animation and miss.
        panel.query_one("#agents-test-routing-button", Button).scroll_visible(
            animate=False
        )
        await pilot.pause()
        await pilot.click("#agents-test-routing-button")
        await pilot.pause()
        report = _static_text(panel.query_one("#agents-routing-report", Static))
    lines = report.splitlines()
    alpha_line = next(line for line in lines if line.startswith("alpha"))
    assert alpha_line == "alpha -> custom-ep:qwen-local / qwen3.8-27b — configured (unverified)"
    beta_line = next(line for line in lines if line.startswith("beta"))
    assert "[unknown_endpoint_slug] (preset)" in beta_line
    # The configured default is always reported too (nothing configured here).
    assert any(line.startswith("(default)") for line in lines)


@pytest.mark.asyncio
async def test_allowlist_model_glob_entries_round_trip(runs_db, isolated_config):
    panel = _make_panel(runs_db)
    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        _fill_valid_preset_form(panel)
        panel.query_one("#agents-override-allowlist-area", TextArea).text = (
            "llama_cpp/qwen3.8-*\ncustom-ep:qwen-local/qwen3.*"
        )
        await _click_save(panel, pilot)
        await pilot.pause()
    raw = tomllib.loads(isolated_config.read_text())
    assert raw["agents"]["spawn_override_allowlist"] == [
        "llama_cpp/qwen3.8-*",
        "custom-ep:qwen-local/qwen3.*",
    ]
    # And the loader the spawn path actually uses reads them back unchanged.
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    routing = load_agents_routing_config()
    assert routing.spawn_override_allowlist == (
        "llama_cpp/qwen3.8-*",
        "custom-ep:qwen-local/qwen3.*",
    )


@pytest.mark.parametrize("level", ["override", "preset", "default", "inherit"])
def test_routing_report_names_the_failing_level(monkeypatch, level):
    from tldw_chatbook.Agents.agent_routing import AgentsRoutingConfig, RoutingError
    from tldw_chatbook.Widgets import settings_agents_panel

    def refuse(*args, **kwargs):
        raise RoutingError("provider_not_ready", "provider is unavailable", level=level)

    monkeypatch.setattr(settings_agents_panel, "resolve_spawn_target", refuse)
    report = AgentsSettingsPanel._routing_report_line(
        SimpleNamespace(_routing_readiness=READY),
        "child", APP_CONFIG, AgentsRoutingConfig(), preset=None,
    )
    assert f"({level})" in report
    if level != "inherit":
        assert "[provider_not_ready]" in report


@pytest.mark.asyncio
async def test_save_routing_only_persists_without_preset_form(runs_db, isolated_config):
    """B1 regression: routing defaults save cleanly even when no preset form is filled."""
    panel = _make_panel(runs_db)
    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel.query_one("#agents-default-provider-select", Select).value = "llama_cpp"
        panel.query_one("#agents-default-model-input", Input).value = "qwen3-coder"
        panel.query_one("#agents-override-enabled-checkbox").value = True
        panel.query_one("#agents-override-allowlist-area", TextArea).text = (
            "llama_cpp\ncustom-ep:qwen-local"
        )
        btn = panel.query_one("#agents-save-routing-button", Button)
        btn.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click("#agents-save-routing-button")
        await pilot.pause()
        status = _static_text(panel.query_one("#agents-status", Static))
        assert "Saved routing settings." in status
    assert runs_db.list_agent_definitions() == []
    raw = tomllib.loads(isolated_config.read_text())
    assert raw["agents"]["subagent_default_provider"] == "llama_cpp"
    assert raw["agents"]["subagent_default_model"] == "qwen3-coder"
    assert raw["agents"]["spawn_override_enabled"] is True
    assert raw["agents"]["spawn_override_allowlist"] == [
        "llama_cpp",
        "custom-ep:qwen-local",
    ]


@pytest.mark.asyncio
async def test_test_routing_displays_inherit_not_blank_slashes(runs_db, isolated_config):
    """F3 regression: unset default renders (inherit) rather than blank '/ — ready'."""
    panel = _make_panel(runs_db, routing_readiness=READY)
    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        btn = panel.query_one("#agents-test-routing-button", Button)
        btn.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click("#agents-test-routing-button")
        await pilot.pause()
        report = _static_text(panel.query_one("#agents-routing-report", Static))
    default_line = next(
        line for line in report.splitlines() if line.startswith("(default)")
    )
    assert default_line == "(default) -> (inherit) parent's endpoint is resolved at spawn"


@pytest.mark.asyncio
async def test_full_agent_tools_toggle_persists_immediately(runs_db, isolated_config):
    """Prerequisites toggle enables [tools] full_agent_tools_enabled in place."""
    app_cfg = {**APP_CONFIG, "tools": {"full_agent_tools_enabled": False}}
    panel = _make_panel(runs_db, app_config=app_cfg)
    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        summary_before = _static_text(
            panel.query_one("#agents-prerequisites-summary", Static)
        )
        assert "Full agent tools: Off" in summary_before
        cb = panel.query_one("#agents-full-tools-checkbox")
        cb.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click("#agents-full-tools-checkbox")
        await pilot.pause()
        summary_after = _static_text(
            panel.query_one("#agents-prerequisites-summary", Static)
        )
        assert "Full agent tools: On" in summary_after
    raw = tomllib.loads(isolated_config.read_text())
    assert raw["tools"]["full_agent_tools_enabled"] is True


@pytest.mark.asyncio
async def test_quick_local_worker_setup_wires_routing_tools_and_implementer_preset(
    runs_db, isolated_config
):
    """One-click orchestrator + local worker setup configures routing, tools, and preset."""
    app_cfg = {
        **APP_CONFIG,
        "tools": {"full_agent_tools_enabled": False},
    }
    panel = _make_panel(runs_db, app_config=app_cfg, routing_readiness=READY)
    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel.query_one("#agents-quick-setup").collapsed = False
        await pilot.pause()
        panel.query_one("#agents-quick-local-provider", Select).value = "llama_cpp"
        await pilot.pause()
        # Auto-filled from api_settings.llama_cpp.model
        assert (
            panel.query_one("#agents-quick-local-model", Input).value == "llama-3-8b"
        )
        apply_btn = panel.query_one("#agents-quick-apply-button", Button)
        apply_btn.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click("#agents-quick-apply-button")
        await pilot.pause()
        quick_status = _static_text(panel.query_one("#agents-quick-status", Static))
        assert "llama_cpp / llama-3-8b" in quick_status
        assert "Full agent tools On" in quick_status
        report = _static_text(panel.query_one("#agents-routing-report", Static))
        assert "implementer -> llama_cpp / llama-3-8b — configured (unverified)" in report
    raw = tomllib.loads(isolated_config.read_text())
    assert raw["agents"]["subagent_default_provider"] == "llama_cpp"
    assert raw["agents"]["subagent_default_model"] == "llama-3-8b"
    assert raw["agents"]["spawn_override_enabled"] is True
    assert "llama_cpp" in raw["agents"]["spawn_override_allowlist"]
    assert raw["tools"]["full_agent_tools_enabled"] is True
    rows = runs_db.list_agent_definitions()
    assert len(rows) == 1
    loaded = definition_from_row(rows[0])
    assert loaded.name == "implementer"
    assert loaded.provider == "llama_cpp"
    assert loaded.model == "llama-3-8b"
    assert "fs_write" in loaded.tool_allowlist and "fs_edit" in loaded.tool_allowlist


@pytest.mark.asyncio
async def test_save_routing_persists_max_live_and_child_wall_seconds(
    runs_db, isolated_config
):
    """[agents] concurrency and wall-clock caps persist via Save routing."""
    panel = _make_panel(runs_db)
    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel.query_one("#agents-max-live-input", Input).value = "6"
        panel.query_one("#agents-child-wall-seconds-input", Input).value = "420"
        btn = panel.query_one("#agents-save-routing-button", Button)
        btn.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click("#agents-save-routing-button")
        await pilot.pause()
        status = _static_text(panel.query_one("#agents-status", Static))
        assert "Saved routing settings." in status
        prereqs = _static_text(panel.query_one("#agents-prerequisites-summary", Static))
        assert "Concurrent: 6" in prereqs
    raw = tomllib.loads(isolated_config.read_text())
    assert raw["agents"]["max_live_subagents"] == 6
    assert raw["agents"]["child_max_wall_seconds"] == 420.0


@pytest.mark.asyncio
async def test_preset_provider_select_uses_friendly_labels_and_updates_model_placeholder(
    runs_db, isolated_config
):
    """Provider dropdown groups local/cloud with friendly labels and updates Model placeholder."""
    panel = _make_panel(runs_db)
    options = panel._provider_select_options()
    labels_by_value = {value: label for label, value in options}
    values_in_order = [value for _label, value in options]
    assert labels_by_value["custom-ep:qwen-local"] == "Qwen Local (custom-ep:qwen-local)"
    assert labels_by_value["llama_cpp"] == "llama.cpp (llama_cpp)"
    assert labels_by_value["anthropic"] == "Anthropic"
    # Custom endpoints come before local providers, which come before cloud providers.
    assert values_in_order.index("custom-ep:qwen-local") < values_in_order.index("llama_cpp")
    assert values_in_order.index("llama_cpp") < values_in_order.index("anthropic")

    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        model_input = panel.query_one("#agents-model-input", Input)
        assert "configured model (or parent)" in model_input.placeholder

        provider_select = panel.query_one("#agents-provider-select", Select)
        provider_select.value = "llama_cpp"
        await pilot.pause()
        assert "llama-3-8b" in model_input.placeholder

        provider_select.value = "custom-ep:qwen-local"
        await pilot.pause()
        assert "custom endpoint" in model_input.placeholder


@pytest.mark.asyncio
async def test_check_live_endpoints_reports_ok_and_offline_local_targets(
    runs_db, isolated_config
):
    """Check live endpoints probes local targets via injectable prober."""
    probed: list[tuple[str, str]] = []

    def fake_prober(provider: str, url: str) -> tuple[bool, str]:
        probed.append((provider, url))
        if "8080" in url:
            return True, "HTTP 200"
        return False, "connection refused"

    runs_db.create_agent_definition(
        AgentDefinition(
            name="local-ok",
            instructions="Work.",
            provider="custom-ep:qwen-local",
            model="qwen3",
        )
    )
    panel = _make_panel(
        runs_db,
        routing_readiness=READY,
        endpoint_prober=fake_prober,
    )
    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel.query_one("#agents-default-provider-select", Select).value = "llama_cpp"
        panel.query_one("#agents-default-model-input", Input).value = "llama-3-8b"
        save_btn = panel.query_one("#agents-save-routing-button", Button)
        save_btn.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click("#agents-save-routing-button")
        await pilot.pause()
        btn = panel.query_one("#agents-probe-routing-button", Button)
        btn.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click("#agents-probe-routing-button")
        await panel.app.workers.wait_for_complete()
        await pilot.pause()
        report = _static_text(panel.query_one("#agents-routing-report", Static))
    assert any("local-ok" in line and "OK: HTTP 200" in line for line in report.splitlines())
    assert any(
        "(default)" in line and "OFFLINE: connection refused" in line
        for line in report.splitlines()
    )
    assert any(url == "http://127.0.0.1:8080" for _p, url in probed)


@pytest.mark.asyncio
async def test_agents_form_remains_usable_at_80x24(runs_db, isolated_config):
    """80x24 geometry regression: #agents-form keeps >= 5 rows instead of collapsing."""
    panel = _make_panel(runs_db)
    async with PanelHarness(panel).run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        form = panel.query_one("#agents-form")
        assert form.region.height >= 5


@pytest.mark.asyncio
async def test_nng_ux_layout_readiness_banner_field_order_and_inline_validation(
    runs_db, isolated_config
):
    """Verify NN/g UX upgrades: readiness banner, Routing above Presets, Provider above Model,
    example tools placeholder, inline routing validation, and two-step delete safeguard."""
    seeded_id = runs_db.create_agent_definition(
        AgentDefinition(name="helper", instructions="Help.")
    )
    app_cfg = {
        **APP_CONFIG,
        "chat_defaults": {"provider": "anthropic", "model": "claude-opus-5-5"},
        "api_settings": {
            **APP_CONFIG["api_settings"],
            "anthropic": {"api_key": "sk-ant-test-123456"},
        },
        "tools": {"full_agent_tools_enabled": False},
    }
    panel = _make_panel(runs_db, app_config=app_cfg, routing_readiness=READY)
    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        # 1. Readiness banner shows orchestrator, workers, and workspace status.
        banner = _static_text(panel.query_one("#agents-readiness-banner", Static))
        assert "anthropic/claude-opus-5-5" in banner
        assert "Workspace:" in banner

        # 2. Routing sits ABOVE Presets, and Provider sits ABOVE Model override.
        routing_h = panel.query_one("#agents-routing-heading")
        presets_h = panel.query_one("#agents-presets-heading")
        provider_sel = panel.query_one("#agents-provider-select", Select)
        model_inp = panel.query_one("#agents-model-input", Input)
        assert routing_h.region.y < presets_h.region.y
        assert provider_sel.region.y < model_inp.region.y

        # 3. Tools input has actionable example placeholder (Recognition over Recall).
        tools_inp = panel.query_one("#agents-tools-input", Input)
        assert "fs_read" in tools_inp.placeholder

        # 4. Inline routing validation error renders beside Routing buttons.
        panel.query_one("#agents-max-live-input", Input).value = "0"
        save_routing = panel.query_one("#agents-save-routing-button", Button)
        save_routing.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click("#agents-save-routing-button")
        await pilot.pause()
        inline_warn = _static_text(panel.query_one("#agents-allowlist-warning", Static))
        assert "integer >= 1" in inline_warn

        # 5. Two-step delete confirmation prevents accidental preset loss.
        lv = panel.query_one("#agents-definition-list")
        lv.index = 0
        lv.action_select_cursor()
        await pilot.pause()
        assert panel._selected_id == seeded_id
        del_btn = panel.query_one("#agents-delete-button", Button)
        del_btn.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click("#agents-delete-button")
        await pilot.pause()
        assert str(del_btn.label) == "Confirm delete"
        assert len(runs_db.list_agent_definitions()) == 1
        # Deliberate second click completes deletion and resets label.
        await pilot.pause(0.35)
        del_btn.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click("#agents-delete-button")
        await pilot.pause()
        assert str(del_btn.label) == "Delete"
        assert runs_db.list_agent_definitions() == []


@pytest.mark.asyncio
async def test_default_probe_enforces_egress_for_zero_addr_and_sanitizes_urls(
    monkeypatch,
):
    """0.0.0.0 is non-loopback (egress-checked); probe output drops userinfo/query/fragment."""
    import httpx
    from tldw_chatbook.Utils import egress

    assert AgentsSettingsPanel._is_loopback_url("http://0.0.0.0:8080") is False
    assert AgentsSettingsPanel._is_loopback_url("http://127.0.0.1:8080") is True

    egress_checked: list[str] = []

    async def fake_block(url: str):
        egress_checked.append(url)
        raise egress.EgressBlockedError(url, "unspecified address blocked")

    monkeypatch.setattr(egress, "check_url_or_raise_async", fake_block)
    ok, detail = await AgentsSettingsPanel._default_probe_endpoint(
        "llama_cpp", "http://user:secret@0.0.0.0:8080/v1?api_key=tok#frag"
    )
    assert ok is False
    assert egress_checked == ["http://user:secret@0.0.0.0:8080/v1/models"]
    assert "blocked by egress policy" in detail
    assert "http://0.0.0.0:8080" in detail
    for secret_part in ("user", "secret", "api_key", "tok", "frag"):
        assert secret_part not in detail

    client_kwargs: list[dict[str, object]] = []
    requested_urls: list[str] = []

    class _FakeAsyncClient:
        def __init__(self, **kwargs):
            client_kwargs.append(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, url: str):
            requested_urls.append(url)
            return SimpleNamespace(status_code=200)

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    ok, detail = await AgentsSettingsPanel._default_probe_endpoint(
        "llama_cpp", "http://user:secret@127.0.0.1:8080/v1?api_key=tok#frag"
    )
    assert ok is True
    assert client_kwargs and client_kwargs[-1]["trust_env"] is False
    assert requested_urls == ["http://user:secret@127.0.0.1:8080/v1/models"]
    assert detail == "reachable (http://127.0.0.1:8080, HTTP 200)"


@pytest.mark.asyncio
async def test_quick_setup_preserves_glob_surfaces_allowlist_warning_and_reloads_selected_implementer(
    runs_db, isolated_config
):
    """Quick setup keeps provider/glob allowlists, warns on invalid lines, and refreshes selected implementer."""
    existing_id = runs_db.create_agent_definition(
        AgentDefinition(
            name="implementer",
            instructions="Existing implementer.",
            provider="ollama",
            model="old-model",
        )
    )
    app_cfg = {
        **APP_CONFIG,
        "tools": {"full_agent_tools_enabled": False},
    }
    panel = _make_panel(runs_db, app_config=app_cfg, routing_readiness=READY)
    async with PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        await pilot.pause()

        # Select existing 'implementer' in the form before running Quick setup.
        lv = panel.query_one("#agents-definition-list")
        lv.index = 0
        lv.action_select_cursor()
        await pilot.pause()
        assert panel._selected_id == existing_id
        assert panel.query_one("#agents-model-input", Input).value == "old-model"

        # Seed a model-glob for llama_cpp plus a stale custom-ep entry.
        panel.query_one("#agents-override-allowlist-area", TextArea).text = (
            "llama_cpp/qwen3.8-*\ncustom-ep:deleted-slug"
        )
        panel.query_one("#agents-quick-setup").collapsed = False
        await pilot.pause()
        panel.query_one("#agents-quick-local-provider", Select).value = "llama_cpp"
        await pilot.pause()
        apply_btn = panel.query_one("#agents-quick-apply-button", Button)
        apply_btn.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click("#agents-quick-apply-button")
        await pilot.pause()

        # 1. Existing provider/glob preserved without appending bare provider.
        allowlist_lines = [
            line.strip()
            for line in panel.query_one(
                "#agents-override-allowlist-area", TextArea
            ).text.splitlines()
            if line.strip()
        ]
        assert "llama_cpp/qwen3.8-*" in allowlist_lines
        assert "llama_cpp" not in allowlist_lines

        # 2. Invalid allowlist surfaces warning instead of claiming "Applied: ...".
        quick_status = _static_text(panel.query_one("#agents-quick-status", Static))
        assert not quick_status.startswith("Applied:")
        assert "Warning:" in quick_status
        assert "custom-ep:deleted-slug" in quick_status

        # 3. Selected 'implementer' form reloaded so stale inputs cannot overwrite it.
        assert panel._selected_id == existing_id
        assert panel.query_one("#agents-provider-select", Select).value == "llama_cpp"
        assert panel.query_one("#agents-model-input", Input).value == "llama-3-8b"

