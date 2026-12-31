"""Regression tests for Tier 3 · Workflow #14 (Remote SSH Workspace Coding) UX fixes.

Covers:
- F-05 & F-18: 80x24 SSH add form geometry (#settings-workspace-ssh-python width,
  dedicated action row preventing Add SSH folder clipping, persistent field labels).
- F-12: Settings '/' search indexes SSH keywords under Workspaces; bound SSH rows
  display pinned destination fingerprint / [console_ssh] trust hint.
- F-13: Per-row Re-probe button re-invokes advisory probe off the UI thread;
  validation errors scroll #settings-workspace-ssh-result into view.
- F-14: Deduplicated cached_status_display() (no "unreachable (unreachable ...)"
  stutter), fs_*-only & SSH prerequisite disclosure copy, and Console effective
  access surfacing degraded SSH bindings instead of silently showing scratch only.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
from textual.widgets import Button, Input

from Tests.private_profile import private_profile_test
from Tests.UI.test_settings_configuration_hub import (
    _active_destination_screen,
    _open_settings_category,
    _visible_text,
)
from Tests.UI.test_settings_ssh_bindings import (
    _add_ssh_via_pane,
    _open_workspaces_ssh_pane,
    _wait_for_widget,
)
import tldw_chatbook.UI.Screens.settings_screen as settings_screen_module
from tldw_chatbook.Chat.console_effective_access import AccessRequest, read_access
from tldw_chatbook.Tools.remote_binding_status import (
    RemoteBindingStatusCache,
    cached_status_display,
    set_remote_binding_status_cache,
)
from tldw_chatbook.Tools.remote_workspace_transport import TransportFailureKind
from tldw_chatbook.UI.Screens.settings_search_index import FIELD_SEARCH_INDEX
from tldw_chatbook.state.settings_config_models import SettingsCategoryId


@pytest.fixture()
def fresh_status_cache():
    """Isolate the process-wide remote-binding status cache per test."""
    cache = RemoteBindingStatusCache()
    set_remote_binding_status_cache(cache)
    yield cache
    set_remote_binding_status_cache(None)


def test_settings_search_index_matches_ssh_keywords_to_workspaces() -> None:
    """F-12: SSH/remote keywords under Workspaces surface Workspaces in '/' search."""
    entries = FIELD_SEARCH_INDEX.get(SettingsCategoryId.WORKSPACES, ())
    labels_lower = [label.lower() for _fid, label in entries]
    for keyword in (
        "ssh",
        "remote",
        "remote folder",
        "sftp",
        "ssh-filesystem",
        "console_ssh",
    ):
        assert any(keyword in label for label in labels_lower), (
            f"Expected {keyword!r} to match SettingsCategoryId.WORKSPACES index: {entries}"
        )

    screen = settings_screen_module.SettingsScreen.__new__(
        settings_screen_module.SettingsScreen
    )
    assert (
        screen._field_match_rank_tier("ssh", SettingsCategoryId.WORKSPACES) == 3
    )
    assert (
        screen._field_match_rank_tier("remote folder", SettingsCategoryId.WORKSPACES)
        == 3
    )
    assert (
        screen._field_match_rank_tier("sftp", SettingsCategoryId.WORKSPACES) == 3
    )
    assert (
        screen._field_match_rank_tier("ssh-filesystem", SettingsCategoryId.WORKSPACES)
        == 3
    )
    assert (
        screen._field_match_rank_tier("console_ssh", SettingsCategoryId.WORKSPACES) == 3
    )


def test_cached_status_display_deduplicates_unreachable_stutter(
    fresh_status_cache,
) -> None:
    """F-14: BLOCKED reasons starting with 'unreachable' never double up."""
    cache = fresh_status_cache
    cache.record_transport_failure(
        "b-auth", TransportFailureKind.UNREACHABLE, "unreachable or auth failed"
    )
    assert cached_status_display("b-auth", cache) == "unreachable or auth failed"

    cache.record_transport_failure(
        "b-upper", TransportFailureKind.UNREACHABLE, "Unreachable: connection refused"
    )
    assert cached_status_display("b-upper", cache) == "Unreachable: connection refused"

    cache.record_transport_failure(
        "b-nopy", TransportFailureKind.INTERPRETER_MISSING, "host lacks python3"
    )
    assert cached_status_display("b-nopy", cache) == "unreachable (host lacks python3)"

    cache.record_transport_failure("b-blank", TransportFailureKind.UNREACHABLE, "   ")
    assert cached_status_display("b-blank", cache) == "unreachable"

    plain_cache = NS(status=lambda _bid: "BLOCKED")
    assert cached_status_display("b-plain", plain_cache) == "unreachable"


def test_console_effective_access_surfaces_degraded_ssh_without_leaking_paths(
    monkeypatch,
) -> None:
    """F-14: Degraded SSH bindings show in Console Access without leaking host/path."""
    import tldw_chatbook.Chat.console_chat_controller as controller

    cache = RemoteBindingStatusCache()
    cache.record_transport_failure(
        "ssh-1", TransportFailureKind.UNREACHABLE, "unreachable or auth failed"
    )
    monkeypatch.setattr(controller, "_app_remote_binding_status_cache", lambda: cache)
    monkeypatch.setattr(controller, "get_cli_setting", lambda *_: True)

    remote_1 = NS(
        binding_id="ssh-1",
        label="secret-build-host",
        locator="ssh://dev@127.0.0.1:2/srv/secret-project",
        workspace_id="ws-remote",
        status="ready",
        binding_kind="ssh-filesystem",
        metadata={"access": "ro"},
    )
    remote_2 = NS(
        binding_id="ssh-2",
        label="secret-db-host",
        locator="ssh://ops@127.0.0.1:2/var/secret-data",
        workspace_id="ws-remote",
        status="ready",
        binding_kind="ssh-filesystem",
        metadata={"access": "ro"},
    )
    rows = [remote_1]
    registry = NS(
        list_runtime_bindings=lambda _ws: rows,
        get_runtime_binding=lambda bid: next(
            (row for row in rows if row.binding_id == bid), None
        ),
        get_workspace=lambda _ws: NS(
            assistant_defaults=NS(tool_policy_profile_id="default")
        ),
    )
    service = NS(
        get_kill_switch=lambda: False,
        list_session_approvals=lambda *, profile_id: [],
    )
    app = NS(
        workspace_registry_service=registry,
        unified_mcp_service=service,
        raw_cli_runtime=NS(
            permitted=True, armed=False, model_session_granted=lambda _sid: False
        ),
    )
    state = NS(
        project_instructions_enabled=False,
        working_folder_binding_id=None,
        working_folder_locator_fingerprint=None,
    )
    request = AccessRequest("chat-1", "ws-remote", state)

    view = read_access(app, request)
    assert "SSH unreachable or auth failed" in view.summary
    assert "unreachable (unreachable" not in view.summary
    assert "SSH folders degraded · 1 binding (unreachable or auth failed)" in view.details
    assert "SSH degraded" in view.compact
    assert "secret-build-host" not in repr(view)
    assert "/srv/secret-project" not in repr(view)

    # Multiple degraded bindings summarize concisely.
    cache.record_missing("ssh-2", "root absent")
    rows.append(remote_2)
    multi = read_access(app, request)
    assert "2 SSH folders degraded" in multi.summary
    assert "SSH folders degraded · 2 bindings" in multi.details
    assert "missing on host" in multi.details
    assert "SSH 2 degraded" in multi.compact

    # Direct/agent-off sessions suppress degraded folder warnings.
    disabled = read_access(
        app, AccessRequest("chat-1", "ws-remote", state, agent_enabled=False)
    )
    assert "SSH" not in disabled.summary
    assert "SSH folders degraded" not in disabled.details


@pytest.mark.timeout(240)
@private_profile_test
@pytest.mark.asyncio
async def test_ssh_form_compact_80x24_labels_geometry_and_validation_scroll(
    request, tmp_path, fresh_status_cache
) -> None:
    """F-05/F-18/F-13/F-14: 80x24 SSH form keeps inputs wide, buttons unclipped,
    labels persistent, disclosure honest, and scrolls validation errors into view."""
    app, _registry, _fake_ssh, host = await _open_workspaces_ssh_pane(
        tmp_path, "ws-ssh-compact"
    )
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_destination_screen(host)
        await _open_settings_category(pilot, "#settings-category-workspaces")
        (
            await _wait_for_widget(
                pilot,
                screen,
                "#settings-workspace-row-ws-ssh-compact",
                expect_type=Button,
            )
        ).press()

        target_input = await _wait_for_widget(
            pilot, screen, "#settings-workspace-ssh-target", expect_type=Input
        )
        path_input = await _wait_for_widget(
            pilot, screen, "#settings-workspace-ssh-path", expect_type=Input
        )
        python_input = await _wait_for_widget(
            pilot, screen, "#settings-workspace-ssh-python", expect_type=Input
        )
        access_button = await _wait_for_widget(
            pilot, screen, "#settings-workspace-ssh-access", expect_type=Button
        )
        add_button = await _wait_for_widget(
            pilot, screen, "#settings-workspace-ssh-add", expect_type=Button
        )
        await pilot.pause(0.1)

        # Persistent labels + honest scope/prerequisite disclosure.
        text = _visible_text(screen)
        assert "Target" in text
        assert "Remote path" in text
        assert "Remote Python" in text
        assert "fs_* file tools only" in text
        assert "~/.ssh/config" in text
        assert "ssh-agent" in text
        assert "python3 ≥ 3.10" in text

        # 80x24 geometry: no 3-col crush on python input, unclipped action buttons.
        assert target_input.size.width >= 20
        assert path_input.size.width >= 20
        assert python_input.size.width >= 20
        assert add_button.size.width >= len("Add SSH folder")
        assert access_button.size.width >= len("Access: read-only")
        detail_pane = screen.query_one("#settings-detail-pane")
        assert add_button.region.right <= detail_pane.content_region.right

        # Empty submit surfaces validation error and scrolls result into view.
        add_button.press()
        await pilot.pause(0.2)
        result_widget = screen.query_one("#settings-workspace-ssh-result")
        assert "Enter a target" in str(result_widget.renderable)
        assert result_widget.region.y >= detail_pane.content_region.y
        assert result_widget.region.bottom <= detail_pane.content_region.bottom


@pytest.mark.timeout(240)
@private_profile_test
@pytest.mark.asyncio
async def test_bound_ssh_row_displays_pinned_fingerprint_and_reprobe_button(
    request, tmp_path, monkeypatch, fresh_status_cache
) -> None:
    """F-12/F-13/F-14: Bound SSH row surfaces pinned destination fingerprint,
    clean non-stuttering unreachable status, and working Re-probe button."""
    app, registry, fake_ssh, host = await _open_workspaces_ssh_pane(
        tmp_path, "ws-ssh-reprobe"
    )
    cache = fresh_status_cache
    probe_calls: list[tuple[str, str, str]] = []

    def staged_probe(binding_id, locator, python, metadata=None):
        probe_calls.append((binding_id, locator, python))
        if len(probe_calls) == 1:
            cache.record_transport_failure(
                binding_id,
                TransportFailureKind.UNREACHABLE,
                "unreachable or auth failed",
            )
        else:
            cache.record_success(binding_id)

    monkeypatch.setattr(
        settings_screen_module, "_settings_ssh_advisory_probe", staged_probe
    )
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_destination_screen(host)
        await _open_settings_category(pilot, "#settings-category-workspaces")
        (
            await _wait_for_widget(
                pilot,
                screen,
                "#settings-workspace-row-ws-ssh-reprobe",
                expect_type=Button,
            )
        ).press()

        await _add_ssh_via_pane(screen, pilot, registry, fake_ssh, "devbox", "/srv/app")
        (binding,) = registry.list_ssh_bindings("ws-ssh-reprobe")

        row = await _wait_for_widget(
            pilot,
            screen,
            f"#settings-workspace-ssh-{binding.binding_id}",
            contains="[ro] unreachable or auth failed",
        )
        assert "unreachable (unreachable" not in str(row.renderable)

        trust_row = await _wait_for_widget(
            pilot,
            screen,
            f"#settings-workspace-ssh-trust-{binding.binding_id}",
        )
        fp = str(binding.metadata.get("canonical_fingerprint") or "")
        assert fp and fp[:12] in str(trust_row.renderable)
        assert "[console_ssh]" in str(trust_row.renderable)

        reprobe_button = await _wait_for_widget(
            pilot,
            screen,
            f"#settings-workspace-ssh-reprobe-{binding.binding_id}",
            expect_type=Button,
        )
        assert str(reprobe_button.label) == "Re-probe"
        reprobe_button.press()

        recovered_row = await _wait_for_widget(
            pilot,
            screen,
            f"#settings-workspace-ssh-{binding.binding_id}",
            contains="[ro] ready",
        )
        assert "[ro] ready" in str(recovered_row.renderable)
        assert len(probe_calls) == 2
        assert "Probe: ready." in _visible_text(screen)


@pytest.mark.timeout(240)
@private_profile_test
@pytest.mark.asyncio
async def test_reprobe_handles_ssh_unavailable_and_concurrently_removed_binding(
    request, tmp_path, monkeypatch, fresh_status_cache
) -> None:
    """Re-probe reports SSH_UNAVAILABLE_MESSAGE when ssh is absent and no-ops if removed."""
    import tldw_chatbook.Tools.remote_workspace_transport as transport_mod

    app, registry, fake_ssh, host = await _open_workspaces_ssh_pane(
        tmp_path, "ws-ssh-edge"
    )
    probe_calls: list[str] = []

    def record_probe(binding_id, _locator, _python, _metadata=None):
        probe_calls.append(binding_id)
        fresh_status_cache.record_success(binding_id)

    monkeypatch.setattr(
        settings_screen_module, "_settings_ssh_advisory_probe", record_probe
    )
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_destination_screen(host)
        await _open_settings_category(pilot, "#settings-category-workspaces")
        (
            await _wait_for_widget(
                pilot,
                screen,
                "#settings-workspace-row-ws-ssh-edge",
                expect_type=Button,
            )
        ).press()

        await _add_ssh_via_pane(screen, pilot, registry, fake_ssh, "devbox", "/srv/app")
        (binding,) = registry.list_ssh_bindings("ws-ssh-edge")
        reprobe_btn = await _wait_for_widget(
            pilot,
            screen,
            f"#settings-workspace-ssh-reprobe-{binding.binding_id}",
            expect_type=Button,
        )
        initial_calls = len(probe_calls)

        # 1. ssh_available() == False -> surfaces unavailable message, no probe dispatched.
        monkeypatch.setattr(transport_mod, "ssh_available", lambda: False)
        reprobe_btn.press()
        await pilot.pause(0.1)
        assert len(probe_calls) == initial_calls
        assert reprobe_btn.disabled is False
        assert transport_mod.SSH_UNAVAILABLE_MESSAGE in _visible_text(screen)

        # 2. Binding concurrently removed before click -> clean no-op, no probe dispatched.
        monkeypatch.setattr(transport_mod, "ssh_available", lambda: True)
        registry.remove_runtime_binding(binding.binding_id)
        reprobe_btn.press()
        await pilot.pause(0.1)
        assert len(probe_calls) == initial_calls
        assert reprobe_btn.disabled is False

