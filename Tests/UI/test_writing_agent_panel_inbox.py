from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, OptionList, Static

from Tests.UI.consolidated_css import APP_STYLESHEETS
from tldw_chatbook.UI.Writing_Modules.writing_helper_models import WritingHelperCounts
from tldw_chatbook.UI.Writing_Modules.writing_screen_helpers import (
    build_writing_commands,
    compute_leader_capabilities,
    footer_shortcuts_for_zone,
    format_status_strip,
)
from tldw_chatbook.Widgets.Writing.writing_agent_panel import WritingAgentPanel
from tldw_chatbook.Widgets.Writing.writing_leader_popup import WritingLeaderPopup


# ---------------------------------------------------------------------------
# Pure helper tests: badge, status strip, footer hints, capabilities, palette
# ---------------------------------------------------------------------------


def test_format_helper_badge_all_combinations() -> None:
    from tldw_chatbook.UI.Writing_Modules.writing_screen_helpers import (
        format_helper_badge,
    )

    assert format_helper_badge(None) is None
    assert format_helper_badge(WritingHelperCounts()) is None
    assert format_helper_badge(WritingHelperCounts(saved=3, cancelled=2)) is None

    assert (
        format_helper_badge(
            WritingHelperCounts(running=2, ready=3, failed=1, interrupted=1)
        )
        == "2 running · 3 ready"
    )
    assert format_helper_badge(WritingHelperCounts(running=1, failed=2)) == "1 running"
    assert format_helper_badge(WritingHelperCounts(ready=2, interrupted=1)) == "2 ready"
    assert (
        format_helper_badge(WritingHelperCounts(failed=1, interrupted=2))
        == "1 failed · 2 interrupted"
    )
    assert format_helper_badge(WritingHelperCounts(failed=3)) == "3 failed"
    assert format_helper_badge(WritingHelperCounts(interrupted=1)) == "1 interrupted"


def test_format_status_strip_appends_optional_helper_badge() -> None:
    base_kwargs: dict[str, Any] = {
        "mode": "quiet",
        "source": "local",
        "prose_measure": "focused",
        "save_status": "saved",
        "dirty": False,
        "word_count": 420,
        "target_word_count": None,
        "in_command_state": False,
        "fidelity_warning": None,
        "status_notice": None,
    }
    plain = format_status_strip(**base_kwargs)
    assert format_status_strip(**base_kwargs, helper_badge=None) == plain
    assert format_status_strip(**base_kwargs, helper_badge="   ") == plain

    with_badge = format_status_strip(
        **{
            **base_kwargs,
            "fidelity_warning": "Markdown fidelity: lossy",
            "status_notice": "Saved",
            "helper_badge": "1 running · 2 ready",
        }
    )
    assert with_badge.endswith(" | Markdown fidelity: lossy | 1 running · 2 ready")


def test_footer_shortcuts_for_inbox_zones() -> None:
    assert footer_shortcuts_for_zone("agent_inbox_list") == (
        ("Enter", "Open"),
        ("j/k", "Move"),
        ("Ctrl+J", "Toggle Agent"),
        ("Esc", "Editor"),
    )
    assert footer_shortcuts_for_zone("agent_inbox_detail") == (
        ("e", "Expand"),
        ("Ctrl+J", "Toggle Agent"),
        ("Esc", "Back"),
    )


def test_compute_leader_capabilities_includes_helpers_flag() -> None:
    no_scope_controller = SimpleNamespace(scope_service=None)
    caps_none = compute_leader_capabilities(
        no_scope_controller,  # type: ignore[arg-type]
        "local",
        project_id="proj-1",
        manuscript_id=None,
        chapter_id=None,
    )
    assert caps_none["helpers"] is False

    class _FakeController:
        scope_service = object()

        def get_capability(self, *_args: Any, **_kwargs: Any) -> Any:
            return SimpleNamespace(supported=True)

    caps_no_proj = compute_leader_capabilities(
        _FakeController(),  # type: ignore[arg-type]
        "local",
        project_id=None,
        manuscript_id=None,
        chapter_id=None,
    )
    assert caps_no_proj["helpers"] is False

    caps_with_proj = compute_leader_capabilities(
        _FakeController(),  # type: ignore[arg-type]
        "local",
        project_id="proj-1",
        manuscript_id=None,
        chapter_id=None,
    )
    assert caps_with_proj["helpers"] is True


def test_build_writing_commands_includes_five_helper_entries_when_enabled() -> None:
    class _FakeScreen:
        def __init__(self, *, helpers_enabled: bool) -> None:
            self.session_state = SimpleNamespace(scene_id="sc-1")
            self._caps = {
                "new_project": True,
                "new_manuscript": False,
                "new_chapter": False,
                "new_scene": False,
                "versions": False,
                "trash": False,
                "helpers": helpers_enabled,
            }

        def current_leader_capabilities(self) -> dict[str, bool]:
            return dict(self._caps)

        def run_leader_action(self, action_id: str) -> None:
            del action_id

        def action_toggle_workbench(self) -> None:
            pass

        def action_toggle_agent(self) -> None:
            pass

        def action_open_quick_jump(self) -> None:
            pass

        def action_open_leader(self) -> None:
            pass

        def action_helper_research(self) -> None:
            pass

        def action_helper_character(self) -> None:
            pass

        def action_helper_world_info(self) -> None:
            pass

        def action_helper_custom(self) -> None:
            pass

        def action_open_helper_inbox(self) -> None:
            pass

    screen_on = _FakeScreen(helpers_enabled=True)
    cmds_on = {label: cb for label, cb, _help in build_writing_commands(screen_on)}  # type: ignore[arg-type]
    assert cmds_on["Writing: Research Topic"] == screen_on.action_helper_research
    assert cmds_on["Writing: Draft Character"] == screen_on.action_helper_character
    assert cmds_on["Writing: Draft World-Info"] == screen_on.action_helper_world_info
    assert (
        cmds_on["Writing: Custom Background Task"] == screen_on.action_helper_custom
    )
    assert cmds_on["Writing: Open Helper Inbox"] == screen_on.action_open_helper_inbox

    screen_off = _FakeScreen(helpers_enabled=False)
    labels_off = {label for label, _cb, _help in build_writing_commands(screen_off)}  # type: ignore[arg-type]
    assert "Writing: Research Topic" not in labels_off
    assert "Writing: Open Helper Inbox" not in labels_off


# ---------------------------------------------------------------------------
# Leader Popup Pilot tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_leader_popup_helpers_submenu_inbox_and_capability_gate() -> None:
    actions: list[str] = []

    class _LeaderApp(App[None]):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield WritingLeaderPopup(id="leader")

        def on_writing_leader_popup_leader_action_selected(
            self, event: WritingLeaderPopup.LeaderActionSelected
        ) -> None:
            actions.append(event.action_id)

    app = _LeaderApp()
    async with app.run_test() as pilot:
        popup = app.query_one("#leader", WritingLeaderPopup)

        # Disabled when capabilities["helpers"] is False
        popup.open_root({"helpers": False}, has_active_scene=True)
        await pilot.pause()
        assert "h" not in popup.available_keys()
        assert "i" not in popup.available_keys()
        await pilot.press("h")
        await pilot.press("i")
        await pilot.pause()
        assert actions == []
        assert popup.is_open is True
        popup.close()

        # Root 'i' emits open_helper_inbox
        popup.open_root({"helpers": True}, has_active_scene=False)
        await pilot.pause()
        assert "h" in popup.available_keys()
        assert "i" in popup.available_keys()
        await pilot.press("i")
        await pilot.pause()
        assert actions == ["open_helper_inbox"]
        assert popup.is_open is False

        # 'h' opens helpers submenu with r/c/l/t/i
        expected_sub = [
            ("r", "helper_research"),
            ("c", "helper_character"),
            ("l", "helper_world_info"),
            ("t", "helper_custom"),
            ("i", "open_helper_inbox"),
        ]
        for key, expected_action in expected_sub:
            actions.clear()
            popup.open_root({"helpers": True}, has_active_scene=True)
            await pilot.pause()
            await pilot.press("h")
            await pilot.pause()
            header_text = str(
                popup.query_one("#writing-leader-header", Static).render()
            )
            assert "Leader › Helpers" in header_text
            assert set(popup.available_keys()) == {"r", "c", "l", "t", "i"}
            await pilot.press(key)
            await pilot.pause()
            assert actions == [expected_action]
            assert popup.is_open is False

        # Backspace returns from helpers submenu to root
        actions.clear()
        popup.open_root({"helpers": True}, has_active_scene=True)
        await pilot.pause()
        await pilot.press("h", "backspace", "i")
        await pilot.pause()
        assert actions == ["open_helper_inbox"]


# ---------------------------------------------------------------------------
# WritingAgentPanel Inbox UI Pilot tests
# ---------------------------------------------------------------------------


def _sample_jobs() -> list[dict[str, Any]]:
    return [
        {
            "id": "job-char-scene",
            "kind": "character",
            "status": "ready",
            "title": "Elena Vance [Draft]",
            "prompt": "Draft a smuggler captain",
            "origin_scene_id": "scene-1",
            "provider_label": "openai:gpt-4o",
            "result_markdown": "",
            "result_payload": {
                "structured_valid": True,
                "draft": {
                    "name": "Elena Vance",
                    "role": "supporting",
                    "personality": "Guarded [bold] [/red]",
                },
            },
        },
        {
            "id": "job-research-ready",
            "kind": "research",
            "status": "ready",
            "title": "Harbor tide tables",
            "prompt": "Check tide patterns",
            "origin_scene_id": "scene-1",
            "provider_label": "openai:gpt-4o",
            "result_markdown": "High tide arrives at dawn [S1].",
            "result_payload": {
                "citations": [
                    {
                        "tag": "S1",
                        "source_title": "Harbor Almanac",
                        "source_type": "library",
                        "url": "https://example.test",
                    }
                ]
            },
        },
        {
            "id": "job-custom-ready",
            "kind": "custom",
            "status": "ready",
            "title": "Pacing check",
            "prompt": "Audit pacing",
            "origin_scene_id": None,
            "provider_label": "openai:gpt-4o",
            "result_markdown": "Cut the middle beat.",
            "result_payload": {},
        },
        {
            "id": "job-running",
            "kind": "world_info",
            "status": "running",
            "title": "Salt Guild",
            "prompt": "Draft faction lore",
            "origin_scene_id": None,
            "provider_label": "openai:gpt-4o",
            "result_markdown": "",
            "result_payload": {},
        },
        {
            "id": "job-failed",
            "kind": "character",
            "status": "failed",
            "title": "Harbor Master",
            "prompt": "Draft harbor master",
            "origin_scene_id": None,
            "provider_label": "openai:gpt-4o",
            "error_message": "Provider timeout [504]",
            "result_markdown": "",
            "result_payload": {},
        },
        {
            "id": "job-saved",
            "kind": "world_info",
            "status": "saved",
            "title": "Old Lighthouse",
            "prompt": "Draft lighthouse lore",
            "origin_scene_id": "scene-1",
            "provider_label": "openai:gpt-4o",
            "result_payload": {
                "structured_valid": True,
                "draft": {"name": "Old Lighthouse", "kind": "location"},
            },
        },
    ]


class _InboxPanelApp(App[None]):
    CSS_PATH = [str(p) for p in APP_STYLESHEETS]

    def __init__(self) -> None:
        super().__init__()
        self.mode_events: list[tuple[str, str]] = []
        self.job_actions: list[tuple[str, str]] = []
        self.return_to_editor: int = 0
        self.prompts: list[str] = []
        self.copies: list[str] = []

    def compose(self) -> ComposeResult:
        yield WritingAgentPanel(id="agent")

    def on_writing_agent_panel_panel_mode_changed(
        self, event: WritingAgentPanel.PanelModeChanged
    ) -> None:
        self.mode_events.append((event.mode, event.sub_zone))

    def on_writing_agent_panel_inbox_job_action_requested(
        self, event: WritingAgentPanel.InboxJobActionRequested
    ) -> None:
        self.job_actions.append((event.job_id, event.action))

    def on_writing_agent_panel_return_to_editor_requested(
        self, _: WritingAgentPanel.ReturnToEditorRequested
    ) -> None:
        self.return_to_editor += 1

    def on_writing_agent_panel_prompt_submitted(
        self, event: WritingAgentPanel.PromptSubmitted
    ) -> None:
        self.prompts.append(event.prompt)

    def on_writing_agent_panel_copy_last_reply_requested(
        self, event: WritingAgentPanel.CopyLastReplyRequested
    ) -> None:
        self.copies.append(event.text)


@pytest.mark.asyncio
async def test_agent_panel_chat_inbox_tabs_badge_saved_toggle_and_navigation() -> None:
    app = _InboxPanelApp()
    async with app.run_test(size=(44, 30)) as pilot:
        panel = app.query_one("#agent", WritingAgentPanel)

        # Starts in Chat mode with existing Chat widgets intact
        assert panel.active_sub_zone() == "agent"
        assert panel.query_one("#writing-agent-chat-view").display is True
        assert panel.query_one("#writing-agent-inbox-view").display is False
        assert str(panel.query_one("#writing-agent-tab-inbox", Button).label) == "Inbox"

        # Typing j/k/e in Chat composer still types text and submits cleanly
        panel.focus_composer()
        await pilot.press("j", "k", "e", "enter")
        await pilot.pause()
        assert app.prompts == ["jke"]

        # Switch to Inbox tab when empty
        await pilot.click("#writing-agent-tab-inbox")
        await pilot.pause()
        assert panel.active_sub_zone() == "agent_inbox_list"
        assert ("inbox", "agent_inbox_list") in app.mode_events
        assert panel.query_one("#writing-agent-chat-view").display is False
        assert panel.query_one("#writing-agent-inbox-view").display is True
        assert panel.query_one("#writing-inbox-empty", Static).display is True
        assert panel.query_one("#writing-inbox-list", OptionList).display is False
        assert panel.query_one("#writing-inbox-toggle-saved", Button).display is False

        # Populate jobs (2 ready + 1 running + 1 failed + 1 saved -> Inbox (2))
        jobs = [j for j in _sample_jobs() if j["id"] != "job-custom-ready"]
        panel.set_inbox_jobs(
            jobs,
            target_labels={"job-char-scene": "Scene 1"},
            duplicate_warnings={"job-char-scene": "Duplicate name Elena Vance"},
        )
        await pilot.pause()

        inbox_tab = panel.query_one("#writing-agent-tab-inbox", Button)
        assert str(inbox_tab.label) == "Inbox (2)"

        opt_list = panel.query_one("#writing-inbox-list", OptionList)
        saved_btn = panel.query_one("#writing-inbox-toggle-saved", Button)
        assert opt_list.display is True
        assert panel.query_one("#writing-inbox-empty", Static).display is False
        assert opt_list.option_count == 4  # 4 active jobs; 1 saved collapsed
        assert saved_btn.display is True
        assert "Saved (1)" in str(saved_btn.label)

        # Active row labels contain expected status glyphs & kind tags
        first_prompt = str(opt_list.get_option_at_index(0).prompt)
        assert "●" in first_prompt
        assert "Character" in first_prompt
        third_prompt = str(opt_list.get_option_at_index(2).prompt)
        assert "◌" in third_prompt
        assert "Lore" in third_prompt
        fourth_prompt = str(opt_list.get_option_at_index(3).prompt)
        assert "!" in fourth_prompt

        # Expand Saved (1) -> 5 rows with ✓ glyph, then collapse back to 4
        await pilot.click("#writing-inbox-toggle-saved")
        await pilot.pause(0.25)
        assert opt_list.option_count == 5
        saved_prompt = str(opt_list.get_option_at_index(4).prompt)
        assert "✓" in saved_prompt
        assert "Old Lighthouse" in saved_prompt

        await pilot.click("#writing-inbox-toggle-saved")
        await pilot.pause()
        assert opt_list.option_count == 4

        # Keyboard navigation: j moves down, k moves back up, Enter opens detail
        opt_list.focus()
        opt_list.highlighted = 0
        await pilot.pause()
        await pilot.press("j")
        await pilot.pause()
        assert opt_list.highlighted == 1
        await pilot.press("k")
        await pilot.pause()
        assert opt_list.highlighted == 0

        await pilot.press("enter")
        await pilot.pause()
        assert panel.active_sub_zone() == "agent_inbox_detail"
        assert app.mode_events[-1] == ("inbox", "agent_inbox_detail")
        assert panel.query_one("#writing-inbox-detail-view").display is True
        assert panel.query_one("#writing-inbox-list-view").display is False

        # Markup safety in detail header, target, and body
        header = str(panel.query_one("#writing-inbox-detail-header", Static).render())
        target = str(panel.query_one("#writing-inbox-detail-target", Static).render())
        body = str(panel.query_one("#writing-inbox-detail-body", Static).render())
        assert "Elena Vance [Draft]" in header
        assert "Scene 1" in target
        assert "[bold]" in body
        assert "[/red]" in body
        assert "Duplicate name Elena Vance" in body

        # Pressing 'e' in detail emits expand action
        await pilot.press("e")
        await pilot.pause()
        assert app.job_actions[-1] == ("job-char-scene", "expand")

        # 2-step Esc: first Esc returns to Inbox list (NOT ReturnToEditorRequested)
        await pilot.press("escape")
        await pilot.pause()
        assert panel.active_sub_zone() == "agent_inbox_list"
        assert app.mode_events[-1] == ("inbox", "agent_inbox_list")
        assert app.return_to_editor == 0

        # Second Esc in Inbox list emits ReturnToEditorRequested
        await pilot.press("escape")
        await pilot.pause()
        assert app.return_to_editor == 1

        # Switch back to Chat tab preserves chat functionality
        await pilot.click("#writing-agent-tab-chat")
        await pilot.pause()
        assert panel.active_sub_zone() == "agent"
        assert app.mode_events[-1] == ("chat", "agent")
        panel.begin_assistant_stream()
        panel.append_stream_chunk("Tighten opening.")
        panel.finish_assistant_stream()
        await pilot.click("#writing-agent-copy")
        await pilot.pause()
        assert app.copies == ["Tighten opening."]


@pytest.mark.asyncio
async def test_agent_panel_inbox_detail_two_row_actions_per_status_and_kind() -> None:
    app = _InboxPanelApp()
    async with app.run_test(size=(44, 30)) as pilot:
        panel = app.query_one("#agent", WritingAgentPanel)
        jobs = _sample_jobs()
        # Also include a character job without origin_scene_id to check "Save" vs "Save & Link"
        jobs.append(
            {
                "id": "job-char-proj",
                "kind": "character",
                "status": "ready",
                "title": "Project-only NPC",
                "prompt": "Draft NPC",
                "origin_scene_id": None,
                "provider_label": "openai:gpt-4o",
                "result_payload": {
                    "structured_valid": True,
                    "draft": {"name": "Dockhand", "role": "minor"},
                },
            }
        )
        panel.set_inbox_jobs(
            jobs,
            save_disabled_reasons={
                "job-char-proj": "Structured draft invalid [check JSON]"
            },
        )
        panel.set_panel_mode("inbox")
        await pilot.pause()

        # Verify 2-row action containers exist
        row1 = panel.query_one("#writing-inbox-actions-primary", Horizontal)
        row2 = panel.query_one("#writing-inbox-actions-secondary", Horizontal)
        primary_btn = panel.query_one("#writing-inbox-action-primary", Button)
        expand_btn = panel.query_one("#writing-inbox-action-expand", Button)
        secondary_btn = panel.query_one("#writing-inbox-action-secondary", Button)
        danger_btn = panel.query_one("#writing-inbox-action-danger", Button)
        assert primary_btn.parent is row1
        assert expand_btn.parent is row1
        assert secondary_btn.parent is row2
        assert danger_btn.parent is row2

        # 1. Ready character with origin_scene_id -> Save & Link, Expand, Copy, Discard
        assert panel.open_inbox_detail("job-char-scene") is True
        await pilot.pause()
        assert str(primary_btn.label) == "Save & Link"
        assert primary_btn.disabled is False
        assert str(secondary_btn.label) == "Copy"
        assert secondary_btn.display is True
        assert str(danger_btn.label) == "Discard"
        assert danger_btn.display is True
        await pilot.click("#writing-inbox-action-primary")
        await pilot.click("#writing-inbox-action-secondary")
        await pilot.click("#writing-inbox-action-danger")
        await pilot.click("#writing-inbox-action-expand")
        await pilot.pause()
        assert app.job_actions[-4:] == [
            ("job-char-scene", "save"),
            ("job-char-scene", "copy"),
            ("job-char-scene", "discard"),
            ("job-char-scene", "expand"),
        ]

        # 2. Ready character without scene + save_disabled_reason -> "Save" disabled + notice
        assert panel.open_inbox_detail("job-char-proj") is True
        await pilot.pause()
        assert str(primary_btn.label) == "Save"
        assert primary_btn.disabled is True
        detail_notice = panel.query_one("#writing-inbox-detail-notice", Static)
        assert detail_notice.display is True
        assert "Structured draft invalid [check JSON]" in str(detail_notice.render())

        # 3. Ready research -> Save Citations, Copy Brief, Discard
        assert panel.open_inbox_detail("job-research-ready") is True
        await pilot.pause()
        assert str(primary_btn.label) == "Save Citations"
        assert str(secondary_btn.label) == "Copy Brief"
        assert str(danger_btn.label) == "Discard"
        await pilot.click("#writing-inbox-action-primary")
        await pilot.pause()
        assert app.job_actions[-1] == ("job-research-ready", "save")

        # 4. Ready custom -> Mark Done, Copy, Discard
        assert panel.open_inbox_detail("job-custom-ready") is True
        await pilot.pause()
        assert str(primary_btn.label) == "Mark Done"
        assert str(secondary_btn.label) == "Copy"
        await pilot.click("#writing-inbox-action-primary")
        await pilot.pause()
        assert app.job_actions[-1] == ("job-custom-ready", "mark_done")

        # 5. Running -> Cancel, Expand; secondary & danger hidden
        assert panel.open_inbox_detail("job-running") is True
        await pilot.pause()
        assert str(primary_btn.label) == "Cancel"
        assert primary_btn.disabled is False
        assert secondary_btn.display is False
        assert danger_btn.display is False
        await pilot.click("#writing-inbox-action-primary")
        await pilot.pause()
        assert app.job_actions[-1] == ("job-running", "cancel")

        # 6. Failed -> Retry, Expand, Discard
        assert panel.open_inbox_detail("job-failed") is True
        await pilot.pause()
        assert str(primary_btn.label) == "Retry"
        assert primary_btn.disabled is False
        assert str(danger_btn.label) == "Discard"
        assert danger_btn.display is True
        await pilot.click("#writing-inbox-action-primary")
        await pilot.pause()
        assert app.job_actions[-1] == ("job-failed", "retry")

        # 7. Saved -> Saved ✓ disabled, Expand, Copy, Delete
        assert panel.open_inbox_detail("job-saved") is True
        await pilot.pause()
        assert str(primary_btn.label) == "Saved ✓"
        assert primary_btn.disabled is True
        assert str(secondary_btn.label) == "Copy"
        assert secondary_btn.display is True
        assert str(danger_btn.label) == "Delete"
        assert danger_btn.display is True
        await pilot.click("#writing-inbox-action-danger")
        await pilot.pause()
        assert app.job_actions[-1] == ("job-saved", "delete")

        # Unknown job id returns False
        assert panel.open_inbox_detail("non-existent-id") is False


@pytest.mark.asyncio
async def test_set_inbox_jobs_removing_open_detail_restores_list_focus_without_stealing_external_focus() -> (
    None
):
    from textual.containers import VerticalScroll

    class _FocusApp(App[None]):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def __init__(self) -> None:
            super().__init__()
            self.mode_events: list[tuple[str, str]] = []
            self.return_to_editor: int = 0

        def compose(self) -> ComposeResult:
            yield Button("External Editor", id="external-editor")
            yield WritingAgentPanel(id="agent")

        def on_writing_agent_panel_panel_mode_changed(
            self, event: WritingAgentPanel.PanelModeChanged
        ) -> None:
            self.mode_events.append((event.mode, event.sub_zone))

        def on_writing_agent_panel_return_to_editor_requested(
            self, _: WritingAgentPanel.ReturnToEditorRequested
        ) -> None:
            self.return_to_editor += 1

    app = _FocusApp()
    async with app.run_test(size=(60, 30)) as pilot:
        panel = app.query_one("#agent", WritingAgentPanel)
        ext_btn = app.query_one("#external-editor", Button)
        jobs = _sample_jobs()
        panel.set_inbox_jobs(jobs)
        panel.set_panel_mode("inbox", focus=True)
        await pilot.pause()

        # Case 1: Focus is on hidden detail Discard button when open job is removed
        assert panel.open_inbox_detail("job-char-scene") is True
        await pilot.pause()
        danger_btn = panel.query_one("#writing-inbox-action-danger", Button)
        danger_btn.focus()
        await pilot.pause()
        assert app.focused is danger_btn

        remaining = [j for j in jobs if j["id"] != "job-char-scene"]
        panel.set_inbox_jobs(remaining)
        await pilot.pause()

        opt_list = panel.query_one("#writing-inbox-list", OptionList)
        assert panel.active_sub_zone() == "agent_inbox_list"
        assert app.mode_events[-1] == ("inbox", "agent_inbox_list")
        assert app.focused is opt_list

        # Keyboard navigation works immediately on the restored list
        await pilot.press("j")
        await pilot.pause()
        assert opt_list.highlighted == 1
        await pilot.press("escape")
        await pilot.pause()
        assert app.return_to_editor == 1

        # Case 2: Focus is outside the panel when open detail job disappears
        assert panel.open_inbox_detail("job-research-ready") is True
        await pilot.pause()
        assert app.focused is panel.query_one(
            "#writing-inbox-detail-scroll", VerticalScroll
        )
        ext_btn.focus()
        await pilot.pause()
        assert app.focused is ext_btn

        remaining_after = [j for j in remaining if j["id"] != "job-research-ready"]
        panel.set_inbox_jobs(remaining_after)
        await pilot.pause()
        assert panel.active_sub_zone() == "agent_inbox_list"
        assert app.focused is ext_btn


@pytest.mark.asyncio
async def test_set_inbox_jobs_preserves_detail_scroll_position_while_open_inbox_detail_resets() -> (
    None
):
    from textual.containers import VerticalScroll

    app = _InboxPanelApp()
    async with app.run_test(size=(44, 20)) as pilot:
        panel = app.query_one("#agent", WritingAgentPanel)
        long_markdown = "\n\n".join(
            f"Paragraph {idx}: detailed historical research notes on harbor tides."
            for idx in range(1, 45)
        )
        long_job: dict[str, Any] = {
            "id": "job-long-research",
            "kind": "research",
            "status": "ready",
            "title": "Long Harbor Study",
            "prompt": "Research harbor history",
            "origin_scene_id": "scene-1",
            "provider_label": "openai:gpt-4o",
            "result_markdown": long_markdown,
            "result_payload": {},
        }
        other_job: dict[str, Any] = {
            "id": "job-other-running",
            "kind": "custom",
            "status": "running",
            "title": "Background check",
            "prompt": "Check continuity",
            "origin_scene_id": None,
            "provider_label": "openai:gpt-4o",
            "result_markdown": "",
            "result_payload": {},
        }
        panel.set_inbox_jobs([long_job, other_job])
        assert panel.open_inbox_detail("job-long-research") is True
        await pilot.pause()

        scroller = panel.query_one("#writing-inbox-detail-scroll", VerticalScroll)
        scroller.scroll_to(y=15, animate=False)
        await pilot.pause()
        scrolled_y = scroller.scroll_y
        assert scrolled_y > 0

        # Background refresh updates another job without yanking detail scroll to top
        updated_other = {
            **other_job,
            "status": "ready",
            "result_markdown": "Continuity looks clean.",
        }
        panel.set_inbox_jobs([long_job, updated_other])
        await pilot.pause()
        assert scroller.scroll_y == scrolled_y

        # Explicitly opening another job (or reopening) resets scroll to top
        assert panel.open_inbox_detail("job-other-running") is True
        await pilot.pause()
        assert scroller.scroll_y == 0
        assert panel.open_inbox_detail("job-long-research") is True
        await pilot.pause()
        assert scroller.scroll_y == 0

