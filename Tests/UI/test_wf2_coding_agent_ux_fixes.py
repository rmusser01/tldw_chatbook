"""Focused unit and UI regression tests for Tier 1 · Workflow #2 UX fixes."""

from __future__ import annotations

from types import SimpleNamespace as NS
from typing import ClassVar

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, Checkbox, Select, Static

from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.Chat.console_display_state import (
    ConsoleProjectInstructionSourceRow,
    ConsoleProjectInstructionState,
)
from tldw_chatbook.Chat.console_effective_access import (
    AccessRequest,
    AccessView,
    read_access,
)
from tldw_chatbook.Chat.console_tool_inventory import (
    _LIGHT_SURFACE_DETAIL,
    ConsoleToolGroup,
    ConsoleToolInventorySnapshot,
    ConsoleToolItem,
    ToolLockReason,
)
from tldw_chatbook.MCP.permission_store import MCPPermissionStore
from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import ChatApprovalCard
from tldw_chatbook.Widgets.Console.console_access import ConsoleAccessModal
from tldw_chatbook.Widgets.Console.console_project_instructions import (
    ConsoleProjectInstructionContextPanel,
    ConsoleProjectInstructionStatusRow,
)
from tldw_chatbook.Widgets.Console.console_tool_details_modal import (
    ConsoleToolDetailsModal,
)
from tldw_chatbook.Widgets.Console.console_tools_inspector_section import (
    ConsoleToolsInspectorSection,
    _snapshot_header_summary,
)
from tldw_chatbook.Widgets.Console.console_workspace_files_modal import (
    ConsoleWorkspaceFilesModal,
    WorkspaceFilesBinding,
)
from tldw_chatbook.Widgets.workspace_create_modal import (
    WorkspaceCreateModal,
    _elide_folder_locator,
)
from tldw_chatbook.Workspaces.file_inspector import (
    BindingScope,
    DirectoryEntry,
    DirectoryPage,
    DirectoryStatus,
    FileReadKind,
    FileReadResult,
    FilterResult,
    FilterStatus,
)


class _StyledHost(ConsolidatedCSSApp):
    CSS_PATH: ClassVar = list(APP_STYLESHEETS)


# ---------------------------------------------------------------------------
# WF2-01: Full agent tools honest readout & lock guidance
# ---------------------------------------------------------------------------


def test_wf2_01_access_surfaces_full_agent_tools_off_and_inventory_guidance(
    tmp_path, monkeypatch
):
    import tldw_chatbook.Chat.console_chat_controller as controller
    import tldw_chatbook.Chat.console_effective_access as access_mod

    monkeypatch.setattr(controller, "_app_remote_binding_status_cache", lambda: None)
    monkeypatch.setattr(controller, "get_cli_setting", lambda *_: True)
    monkeypatch.setattr(access_mod, "_full_agent_tools_enabled", lambda: False)

    store = MCPPermissionStore(tmp_path / "permissions.json")
    store.ensure_profile("ws-workspace-local-1")
    binding = NS(
        binding_id="b1",
        label="sample-repo",
        locator=str(tmp_path.resolve()),
        workspace_id="workspace-local-1",
        status="ready",
        binding_kind="local-filesystem",
        metadata={"access": "ro"},
    )
    registry = NS(
        list_runtime_bindings=lambda _ws: [binding],
        get_runtime_binding=lambda _bid: binding,
        get_workspace=lambda _ws: NS(
            assistant_defaults=NS(tool_policy_profile_id="ws-workspace-local-1")
        ),
    )
    service = NS(
        permission_store=store,
        get_kill_switch=lambda: False,
        list_session_approvals=lambda **_: [],
    )
    app = NS(
        workspace_registry_service=registry,
        unified_mcp_service=service,
        raw_cli_runtime=NS(
            permitted=True, armed=False, model_session_granted=lambda _: False
        ),
    )
    state = NS(
        project_instructions_enabled=False,
        working_folder_binding_id=None,
        working_folder_locator_fingerprint=None,
    )
    req = AccessRequest("chat-1", "workspace-local-1", state)
    view = read_access(app, req)

    assert (
        "Full agent tools · off (plain chat mode — workspace file/git tools locked)"
        in view.details
    )
    # WF2-05: raw auto-provisioned slug never leaks in summary, compact, or details
    assert "ws-workspace-local-1" not in view.summary
    assert "ws-workspace-local-1" not in view.details
    assert "workspace policy" in view.summary
    assert view.permissions_context()["tool_policy_profile_id"] == "ws-workspace-local-1"

    monkeypatch.setattr(access_mod, "_full_agent_tools_enabled", lambda: True)
    view_on = read_access(app, req)
    assert "Full agent tools · on" in view_on.details

    assert (
        "Settings ▸ Tools & MCP ▸ Servers ▸ built-in ▸ Tool gates"
        in _LIGHT_SURFACE_DETAIL
    )


@pytest.mark.asyncio
async def test_wf2_01_tool_details_no_raw_enum_and_inspector_summary_and_loading():
    locked_items = tuple(
        ConsoleToolItem(
            canonical_id=f"local:tool_{i}",
            display_name=f"tool_{i}",
            group_id="local",
            source_label="Local",
            lock_reason=ToolLockReason.LIGHT_SURFACE,
            lock_detail=_LIGHT_SURFACE_DETAIL,
        )
        for i in range(12)
    )
    active_items = tuple(
        ConsoleToolItem(
            canonical_id=f"builtin:act_{i}",
            display_name=f"act_{i}",
            group_id="builtin",
            source_label="Built-in",
        )
        for i in range(3)
    )
    snap = ConsoleToolInventorySnapshot(
        status="ready",
        surface_banner="Local: repo (ro) · Light",
        groups=(
            ConsoleToolGroup("local", "Workspace / Local", locked_items),
            ConsoleToolGroup("builtin", "Built-in", active_items),
        ),
        active_count=3,
        toggleable_count=3,
    )
    assert _snapshot_header_summary(snap, None) == "3/3 active · 12 locked"

    # Pending snapshot must not show "Loading tool inventory…" twice simultaneously
    class PendingHarness(App):
        def compose(self) -> ComposeResult:
            yield ConsoleToolsInspectorSection(
                ConsoleToolInventorySnapshot(status="pending", surface_banner=""),
                open=True,
                id="console-tools-section",
            )

    async with PendingHarness().run_test(size=(40, 24)) as pilot:
        section = pilot.app.query_one(ConsoleToolsInspectorSection)
        visible_loading = [
            w
            for w in section.query(Static)
            if w.display and "Loading tool inventory…" in str(w.content)
        ]
        assert len(visible_loading) == 1

    # ConsoleToolDetailsModal must not leak "Locked (light_surface):"
    class DetailsHarness(App):
        def on_mount(self) -> None:
            self.push_screen(ConsoleToolDetailsModal(locked_items[0]))

    async with DetailsHarness().run_test(size=(90, 30)) as pilot:
        modal = pilot.app.screen
        lock_text = str(
            modal.query_one("#console-tool-details-lock-detail", Static).content
        )
        assert "light_surface" not in lock_text
        assert lock_text.startswith("Locked: ")
        assert "Settings ▸ Tools & MCP ▸ Servers ▸ built-in ▸ Tool gates" in lock_text


# ---------------------------------------------------------------------------
# WF2-02: ChangeReviewScreen no CWD warning, wrapped empty copy, disabled btn
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wf2_02_change_review_no_cwd_warning_wraps_empty_and_disables_comment(
    tmp_path, monkeypatch
):
    from Tests.agent_runs_owner import owned_agent_runs_db
    from tldw_chatbook.UI.Screens.change_review_screen import ChangeReviewScreen
    from tldw_chatbook.Workspaces.change_review_provider import (
        AgentRunsChangeReviewProvider,
    )
    from tldw_chatbook.Workspaces.change_tracking import ShadowRepoService

    loose = tmp_path / "random_cwd"
    loose.mkdir()
    monkeypatch.chdir(loose)
    monkeypatch.setattr(
        "tldw_chatbook.config.get_cli_setting",
        lambda section, key, default=None: (
            "" if (section, key) == ("console", "workspace_root") else default
        ),
    )

    db = owned_agent_runs_db(tmp_path / "runs.db", client_id="wf2")
    service = ShadowRepoService(data_dir=tmp_path / "appdata")
    provider = AgentRunsChangeReviewProvider(
        db=db, service=service, conversation_id="conv-wf2"
    )
    try:
        app = _StyledHost()
        async with app.run_test(size=(80, 24)) as pilot:
            screen = ChangeReviewScreen(provider)
            await app.push_screen(screen)
            await pilot.pause()
            await pilot.pause()

            banner = str(screen.query_one("#change-review-banner", Static).content)
            assert "random_cwd" not in banner
            assert "not tracked here" not in banner

            diff_content = screen.query_one("#change-review-diff-content", Static)
            assert diff_content.has_class("-empty-copy")
            # Wrapped empty-history copy must span multiple lines at 80 cols
            assert diff_content.region.height > 1

            comment_btn = screen.query_one("#change-review-comment-file-btn", Button)
            assert comment_btn.disabled is True
    finally:
        db.close()


# ---------------------------------------------------------------------------
# WF2-03: ChatApprovalCard title, dedup action, clean summary, 80x24 signal
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wf2_03_approval_card_clean_copy_dedup_and_80x24_hidden_signal():
    class ApprovalHost(_StyledHost):
        def compose(self) -> ComposeResult:
            yield ChatApprovalCard(id="chat-approval-card")

    calls = [
        {
            "llm_name": "fs_write",
            "server_key": "local:__local__",
            "tool_name": "fs_write",
            "server_label": "Local",
            "arguments": {"path": "src/app.py", "content": "print(1)"},
            "reason": "ask",
            "call_id": "c1",
        },
        {
            "llm_name": "shell_exec",
            "server_key": "local:__local__",
            "tool_name": "shell_exec",
            "server_label": "Local",
            "arguments": {"command": "pytest -q"},
            "reason": "ask",
            "call_id": "c2",
        },
    ]

    app = ApprovalHost()
    async with app.run_test(size=(80, 24)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(calls, timeout_seconds=0, round_id="wf2-03")
        for _ in range(10):
            await pilot.pause()
            if card._information_ready:
                break

        title = str(card.query_one("#approval-title", Static).content)
        assert title == "Approval Required"

        more = card.query_one("#approval-more-options-batch", Button)
        review = card.query_one("#approval-approve-all", Button)
        deny_all = card.query_one("#approval-deny-all", Button)
        assert more.display is False
        assert review.display is True
        assert str(review.label) == "Review 2 calls"
        assert str(deny_all.label) == "Deny all 2"

        summary = str(card.query_one("#approval-count-scope-summary", Static).content)
        assert "This call only. This call only;" not in summary
        assert "Allow 1 · Deny 1" in summary

        # Hidden call indicator should surface the second call below the fold at 80x24
        hidden_hint = card.query_one("#approval-hidden-calls-hint", Static)
        assert hidden_hint.display is True
        assert "shell_exec" in str(hidden_hint.content)
        assert "below" in str(hidden_hint.content)

        # Actions must stay painted inside the 80x24 screen
        assert review.region.bottom <= 24
        assert deny_all.region.bottom <= 24

        # Scrolling to the bottom hides the sticky hint without dropping the
        # overflow reservation class (preventing a viewport jump).
        rows_area = card.query_one("#approval-batch-rows")
        assert card.has_class("approval-has-hidden-calls")
        rows_area.scroll_end(animate=False, immediate=True)
        await pilot.pause()
        assert hidden_hint.display is False
        assert card.has_class("approval-has-hidden-calls")


# ---------------------------------------------------------------------------
# WF2-04: WorkspaceCreateModal pinned footer at 80x24, elision, hidden memory
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_wf2_04_workspace_create_modal_80x24_pinned_footer_and_persona_memory(
    request, tmp_path
):
    from Tests.Workspaces.test_agent_provisioning import StubPersonaService, build

    class Personas(StubPersonaService):
        def list_persona_profiles(self, **_kwargs):
            return [{"id": "coder", "name": "Coder", "system_prompt": "Code."}]

        def get_persona_profile(self, persona_id):
            return next(
                (p for p in self.list_persona_profiles() if p["id"] == persona_id),
                None,
            )

    deep_repo = tmp_path / "very" / "deeply" / "nested" / "workspace" / "sample-repo"
    deep_repo.mkdir(parents=True)
    elided = _elide_folder_locator(str(deep_repo))
    assert elided.startswith("…/")
    assert elided.endswith("sample-repo")

    shallow_long = "/" + "a" * 60
    elided_shallow = _elide_folder_locator(shallow_long, max_len=44)
    assert len(elided_shallow) <= 44
    assert "…" in elided_shallow

    bracket_repo = tmp_path / "repo[v1]"
    bracket_repo.mkdir()

    personas = Personas()
    registry, _ = build(tmp_path, personas)
    app = _StyledHost()
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            modal = WorkspaceCreateModal(
                registry_service=registry, persona_service=personas
            )
            modal._folders.append(str(bracket_repo))
            await app.push_screen(modal)
            await pilot.pause()
            assert isinstance(app.screen, WorkspaceCreateModal)
            locator_widget = modal.query_one(".workspace-create-folder-locator", Static)
            assert locator_widget.tooltip == r"%s" % str(bracket_repo).replace("[", r"\[")

            # Persona memory controls hidden by default when AUTO is selected
            mem_select = modal.query_one("#workspace-default-memory", Select)
            mem_confirm = modal.query_one("#workspace-default-memory-confirm", Checkbox)
            assert mem_select.display is False
            assert mem_confirm.display is False

            # Switching to a saved persona reveals memory select (confirm stays hidden for read_only)
            modal.query_one("#workspace-default-persona", Select).value = "coder"
            await pilot.pause()
            assert mem_select.display is True
            assert mem_confirm.display is False

            # Switching to read_write reveals confirm checkbox
            mem_select.value = "read_write"
            await pilot.pause()
            assert mem_confirm.display is True

            # Pinned Create & Cancel buttons must be fully inside 80x24 viewport!
            create_btn = modal.query_one("#workspace-create-confirm", Button)
            cancel_btn = modal.query_one("#workspace-create-cancel", Button)
            assert create_btn.region.height > 0
            assert create_btn.region.bottom <= 24
            assert cancel_btn.region.bottom <= 24

        # On a tall terminal (120x44), modal hugs content instead of forcing 32 rows.
        class _StandaloneModalHost(App):
            CSS = (
                WorkspaceCreateModal.BUNDLED_CSS
                + "\nWorkspacePersonaPicker { height: auto; }"
            )

        app_tall = _StandaloneModalHost()
        async with app_tall.run_test(size=(120, 44)) as pilot:
            await app_tall.push_screen(
                WorkspaceCreateModal(registry_service=registry, persona_service=personas)
            )
            await pilot.pause()
            box = app_tall.screen.query_one("#workspace-create-modal")
            confirm = app_tall.screen.query_one("#workspace-create-confirm", Button)
            assert box.region.height < 32
            assert box.region.contains_region(confirm.region)
    finally:
        registry.db.close()


# ---------------------------------------------------------------------------
# WF2-05: ConsoleAccessModal Workspaces button at 80x24
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wf2_05_console_access_modal_has_workspaces_button_at_80x24():
    dismissed: list[str | None] = []

    class AccessModalHost(ConsolidatedCSSApp):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def on_mount(self) -> None:
            view = AccessView(
                summary="Access · workspace policy · sample-repo (read only)",
                details=(
                    "Permission profile · workspace policy (workspace default)\n"
                    "Full agent tools · off (plain chat mode — workspace file/git tools locked)"
                ),
            )
            self.push_screen(ConsoleAccessModal(view), dismissed.append)

    async with AccessModalHost().run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        modal = pilot.app.screen
        assert isinstance(modal, ConsoleAccessModal)
        ws_btn = modal.query_one("#access-workspaces", Button)
        assert str(ws_btn.label) == "Workspaces"
        assert ws_btn.region.width > 0
        assert ws_btn.region.right <= 80
        assert ws_btn.region.bottom <= 24
        await pilot.click("#access-workspaces")
        await pilot.pause()
    assert dismissed == ["workspaces"]


# ---------------------------------------------------------------------------
# WF2-06: AGENTS.md status button & Context panel copy
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wf2_06_project_instructions_status_and_panel_copy():
    choose_state = ConsoleProjectInstructionState(
        status="Choose folder",
        enabled=True,
        binding_label="",
        locator_match="not checked",
    )
    active_state = ConsoleProjectInstructionState(
        status="1 loaded",
        enabled=True,
        binding_label="sample-repo",
        locator_match="match",
        sources=(
            ConsoleProjectInstructionSourceRow("AGENTS.md", ".", 128, "active"),
        ),
    )

    class ProjectHarness(App):
        def compose(self) -> ComposeResult:
            yield ConsoleProjectInstructionStatusRow(choose_state)
            yield ConsoleProjectInstructionContextPanel(choose_state, id="panel")

    async with ProjectHarness().run_test(size=(80, 24)) as pilot:
        btn = pilot.app.query_one("#console-project-instruction-status-button", Button)
        assert str(btn.label) == "AGENTS.md: choose folder"

        panel = pilot.app.query_one("#panel", ConsoleProjectInstructionContextPanel)
        panel_text = "\n".join(str(s.content) for s in panel.query(Static))
        assert "Status: Needs folder selection" in panel_text
        assert "Enabled: yes" not in panel_text
        assert "Binding:" not in panel_text
        assert "Locator:" not in panel_text
        assert "Folder: not selected · AGENTS.md: not checked" in panel_text

        pilot.app.query_one(ConsoleProjectInstructionStatusRow).sync_state(active_state)
        panel.sync_state(active_state)
        await pilot.pause()
        assert str(btn.label) == "AGENTS.md: 1 active"
        active_text = "\n".join(str(s.content) for s in panel.query(Static))
        assert "Status: 1 active" in active_text
        assert "Folder: sample-repo · AGENTS.md: verified" in active_text


# ---------------------------------------------------------------------------
# WF2-07: ConsoleWorkspaceFilesModal alignment, Exclude label, conditional fold
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wf2_07_workspace_files_modal_alignment_exclude_label_and_fold():
    class FakeInspector:
        def __init__(self, entries: tuple[DirectoryEntry, ...]) -> None:
            self._entries = entries

        def list_directory(self, scope, directory_parts=(), *, continuation=None):
            return DirectoryPage(
                status=DirectoryStatus.COMPLETE,
                entries=self._entries,
                continuation=None,
            )

        def filter_paths(self, scope, query, *, is_cancelled=None, on_progress=None):
            return FilterResult(status=FilterStatus.COMPLETE, matches=())

        def read_file(self, scope, raw_parts, *, page_offset=None, expected_revision=None):
            return FileReadResult(kind=FileReadKind.TEXT, text="hello")

        def set_exclusion(self, binding_id, relative_path, excluded):
            pass

    scope = BindingScope(
        workspace_id="ws-1",
        binding_id="b-1",
        binding_fingerprint="fp",
        canonical_root="/tmp/repo",
        root_device=0,
        root_inode=0,
    )
    binding = WorkspaceFilesBinding(
        binding_id="b-1",
        label="sample-repo",
        scope=scope,
        access_label="Read-only",
        available=True,
    )

    few_entries = (
        DirectoryEntry(raw_parts=("README.md",), display_name="README.md", is_directory=False),
        DirectoryEntry(raw_parts=("src",), display_name="src", is_directory=True),
    )
    many_entries = tuple(
        DirectoryEntry(
            raw_parts=(f"file_{i:02d}.py",),
            display_name=f"file_{i:02d}.py",
            is_directory=False,
        )
        for i in range(30)
    )

    # 1. Few entries at 80x24: fold hidden, entries left-aligned, Exclude (x) unclipped
    modal_few = ConsoleWorkspaceFilesModal(
        inspector=FakeInspector(few_entries),
        inspected_workspace_id="ws-1",
        inspected_workspace_name="Sample",
        active_workspace_id="ws-1",
        active_workspace_name="Sample",
        bindings=(binding,),
    )
    app = _StyledHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(modal_few)
        for _ in range(10):
            await pilot.pause(0.05)
            if modal_few.query(".console-workspace-files-entry"):
                break
        await pilot.pause()

        entry_btn = modal_few.query(".console-workspace-files-entry").first(Button)
        assert entry_btn.styles.text_align == "left"

        exclude_btn = modal_few.query_one(
            "#console-workspace-files-toggle-exclusion", Button
        )
        assert str(exclude_btn.label) == "Exclude (x)"
        assert exclude_btn.region.width >= len("Exclude (x)")

        fold = modal_few.query_one("#console-workspace-files-fold", Static)
        assert not modal_few.has_class("-list-overflow")
        assert fold.region.height == 0

    # 2. Many entries at 80x24: list overflows -> fold indicator appears
    modal_many = ConsoleWorkspaceFilesModal(
        inspector=FakeInspector(many_entries),
        inspected_workspace_id="ws-1",
        inspected_workspace_name="Sample",
        active_workspace_id="ws-1",
        active_workspace_name="Sample",
        bindings=(binding,),
    )
    app2 = _StyledHost()
    async with app2.run_test(size=(80, 24)) as pilot:
        await app2.push_screen(modal_many)
        for _ in range(15):
            await pilot.pause(0.05)
            if (
                modal_many.query(".console-workspace-files-entry")
                and modal_many.has_class("-list-overflow")
            ):
                break
        await pilot.pause()

        fold = modal_many.query_one("#console-workspace-files-fold", Static)
        assert modal_many.has_class("-list-overflow")
        assert fold.region.height > 0


# ---------------------------------------------------------------------------
# WF2-05 (Settings): "1 folder" pluralization & active workspace auto-select
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_wf2_05_settings_workspaces_pluralization_and_auto_select(
    request, tmp_path
):
    from Tests.UI.test_settings_configuration_hub import (
        DestinationHarness,
        _active_destination_screen,
        _build_test_app,
        _open_settings_category,
    )

    repo = tmp_path / "sample-repo"
    repo.mkdir()
    app = _build_test_app()
    registry = app.workspace_registry_service
    record = registry.create_workspace(workspace_id="workspace-local-1", name="Sample")
    registry.add_folder_binding(record.workspace_id, str(repo))
    registry.set_active_workspace(record.workspace_id)

    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(160, 44)) as pilot:
        await _open_settings_category(pilot, "#settings-category-workspaces")
        screen = _active_destination_screen(host)
        row = screen.query_one(
            f"#settings-workspace-row-{record.workspace_id}", Button
        )
        assert "1 folder" in str(row.label)
        assert "1 folders" not in str(row.label)
        # Active named workspace should be auto-selected with its card rendered
        assert screen._settings_selected_workspace_id == record.workspace_id
        assert screen.query("#settings-workspace-card")


def test_effective_access_degraded_ssh_filters_import_review_fingerprint_and_dedups(
    monkeypatch,
) -> None:
    import tldw_chatbook.Chat.console_chat_controller as controller
    from tldw_chatbook.Chat.console_effective_access import (
        _degraded_ssh_details,
        _degraded_ssh_statuses,
    )
    from tldw_chatbook.Tools.remote_binding_status import (
        RemoteBindingStatusCache,
        TransportFailureKind,
    )

    cache = RemoteBindingStatusCache()
    for bid in ("ssh-pending", "ssh-a", "ssh-b"):
        cache.record_transport_failure(
            bid, TransportFailureKind.UNREACHABLE, "unreachable or auth failed"
        )
    monkeypatch.setattr(controller, "_app_remote_binding_status_cache", lambda: cache)

    rows = [
        NS(
            binding_id="ssh-pending",
            locator="ssh://dev@127.0.0.1:2/srv/a",
            binding_kind="ssh-filesystem",
            import_review_required=True,
            metadata={},
        ),
        NS(
            binding_id="ssh-a",
            locator="ssh://dev@127.0.0.1:2/srv/a",
            binding_kind="ssh-filesystem",
            import_review_required=False,
            metadata={},
        ),
        NS(
            binding_id="ssh-b",
            locator="ssh://dev@127.0.0.1:2/srv/b",
            binding_kind="ssh-filesystem",
            import_review_required=False,
            metadata={},
        ),
    ]
    registry = NS(list_runtime_bindings=lambda _ws: rows)
    state_all = NS(
        project_instructions_enabled=False,
        working_folder_binding_id=None,
        working_folder_locator_fingerprint=None,
    )
    statuses = _degraded_ssh_statuses(
        AccessRequest("chat-1", "ws-1", state_all), registry
    )
    assert len(statuses) == 2
    details = _degraded_ssh_details(statuses)
    assert details == "SSH folders degraded · 2 bindings (unreachable or auth failed)"

    # Selected working folder with mismatched fingerprint is excluded.
    state_mismatch = NS(
        project_instructions_enabled=True,
        working_folder_binding_id="ssh-a",
        working_folder_locator_fingerprint="wrong-fingerprint",
    )
    assert (
        _degraded_ssh_statuses(
            AccessRequest("chat-1", "ws-1", state_mismatch), registry
        )
        == ()
    )


def test_change_review_untracked_writable_skips_unapproved_and_non_ready_rw_bindings(
    tmp_path, monkeypatch
) -> None:
    """Important #2: blocked/import_review_required/missing rw bindings emit no banner."""
    from tldw_chatbook.UI.Screens.change_review_loading import (
        _collect_untracked_writable_banners,
    )

    unapproved_dir = tmp_path / "unapproved"
    missing_dir = tmp_path / "missing"
    blocked_dir = tmp_path / "blocked"
    ready_dir = tmp_path / "ready"
    for folder in (unapproved_dir, missing_dir, blocked_dir, ready_dir):
        folder.mkdir()

    monkeypatch.setattr(
        "tldw_chatbook.config.get_cli_setting",
        lambda section, key, default=None: (
            "" if (section, key) == ("console", "workspace_root") else default
        ),
    )

    bindings = [
        NS(
            binding_kind="local-filesystem",
            locator=str(unapproved_dir),
            status="ready",
            import_review_required=True,
            metadata={"access": "rw"},
        ),
        NS(
            binding_kind="local-filesystem",
            locator=str(missing_dir),
            status="missing",
            import_review_required=False,
            metadata={"access": "rw"},
        ),
        NS(
            binding_kind="local-filesystem",
            locator=str(blocked_dir),
            status=NS(value="blocked"),
            import_review_required=False,
            metadata={"access": "rw"},
        ),
        NS(
            binding_kind="local-filesystem",
            locator=str(ready_dir),
            status=NS(value="ready"),
            import_review_required=False,
            metadata={"access": "rw"},
        ),
    ]
    registry = NS(
        db=None,
        get_active_workspace=lambda: NS(workspace_id="ws-active"),
        list_folder_bindings=lambda _ws: bindings,
    )
    app = NS(workspace_registry_service=registry)

    banners = _collect_untracked_writable_banners(app, ())
    assert len(banners) == 1
    assert str(ready_dir.resolve()) in banners[0]
    assert "unapproved" not in banners[0]
    assert "missing" not in banners[0]
    assert "blocked" not in banners[0]


def test_degraded_ssh_statuses_no_toctou_ready_bleed_and_workspace_match(
    monkeypatch,
) -> None:
    """Important #5: cache flipping to READY mid-read never reports 'SSH ready'."""
    import tldw_chatbook.Chat.console_chat_controller as controller
    from tldw_chatbook.Chat.console_effective_access import (
        _degraded_ssh_statuses,
        _degraded_ssh_summary,
    )
    from tldw_chatbook.Tools.remote_binding_status import BindingState, CachedStatus

    calls = 0

    class _FlippingCache:
        def status(self, _binding_id: str) -> CachedStatus:
            nonlocal calls
            calls += 1
            if calls == 1:
                return CachedStatus(
                    state=BindingState.BLOCKED, reason="unreachable or auth failed"
                )
            return CachedStatus(state=BindingState.READY)

    monkeypatch.setattr(
        controller, "_app_remote_binding_status_cache", lambda: _FlippingCache()
    )
    rows = [
        NS(
            binding_id="ssh-other-ws",
            workspace_id="ws-other",
            locator="ssh://dev@127.0.0.1:2/srv/other",
            binding_kind="ssh-filesystem",
            import_review_required=False,
            metadata={},
        ),
        NS(
            binding_id="ssh-flip",
            workspace_id="ws-1",
            locator="ssh://dev@127.0.0.1:2/srv/a",
            binding_kind="ssh-filesystem",
            import_review_required=False,
            metadata={},
        ),
    ]
    registry = NS(list_runtime_bindings=lambda _ws: rows)
    state_all = NS(
        project_instructions_enabled=False,
        working_folder_binding_id=None,
        working_folder_locator_fingerprint=None,
    )
    statuses = _degraded_ssh_statuses(
        AccessRequest("chat-1", "ws-1", state_all), registry
    )
    assert calls == 1
    assert statuses == ("unreachable or auth failed",)
    assert _degraded_ssh_summary(statuses) != "SSH ready"


def test_elide_folder_locator_caps_single_overlong_basename_at_max_len() -> None:
    """Minor #11: >44-char single basename still fits within max_len=44."""
    overlong = "/Users/dev/projects/" + ("x" * 60)
    elided = _elide_folder_locator(overlong, max_len=44)
    assert len(elided) <= 44
    assert elided.startswith("…/")
    assert elided.count("…") == 2

