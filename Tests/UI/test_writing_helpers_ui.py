"""End-to-end Textual Pilot tests for WritingScreen background helper integration (ADR-414)."""

from __future__ import annotations

import asyncio
import gc
import json
from pathlib import Path
from typing import Any
import weakref

import pytest
from textual.widgets import Button, Checkbox, Input, OptionList, Static
from textual.widgets.text_area import Selection

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.UI.Screens.writing_screen import WritingScreen
from tldw_chatbook.UI.Writing_Modules.writing_helper_runtime import (
    WritingHelperRuntime,
)
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.Widgets.Writing.writing_agent_panel import WritingAgentPanel
from tldw_chatbook.Widgets.Writing.writing_helper_modals import (
    WritingHelperDispatchModal,
    WritingHelperReviewModal,
)
from tldw_chatbook.Widgets.Writing.writing_prose_editor import WritingProseEditor
from tldw_chatbook.Writing_Interop.local_writing_service import LocalWritingService
from tldw_chatbook.Writing_Interop.writing_scope_service import WritingScopeService


class _HelpersTestApp(ConsolidatedCSSApp):
    """Minimal real-CSS host app for WritingScreen background helper Pilot tests."""

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def __init__(
        self,
        scope: WritingScopeService,
        *,
        helper_runtime: WritingHelperRuntime | None = None,
        attach_runtime_to_app: bool = False,
    ) -> None:
        super().__init__()
        self.writing_scope_service = scope
        self.app_config: dict[str, Any] = {}
        self.clipboard_copies: list[str] = []
        self.recorded_notifications: list[str] = []
        self._writing_helper_runtime: WritingHelperRuntime | None = (
            helper_runtime if attach_runtime_to_app else None
        )
        self.writing_screen = WritingScreen(
            self,
            writing_scope_service=scope,
            helper_runtime=None if attach_runtime_to_app else helper_runtime,
        )

    def copy_to_clipboard(self, text: str) -> None:
        self.clipboard_copies.append(text)

    def notify(self, message: str, *args: Any, **kwargs: Any) -> None:  # type: ignore[override]
        self.recorded_notifications.append(str(message))
        super().notify(message, *args, **kwargs)

    def on_mount(self) -> None:
        self.push_screen(self.writing_screen)


@pytest.fixture(autouse=True)
def _bind_test_config_source(monkeypatch: pytest.MonkeyPatch) -> None:
    from Tests.Backup_Recovery.config_test_support import install_config_source

    install_config_source(monkeypatch)


def _build_scope(tmp_path: Path) -> tuple[LocalWritingService, WritingScopeService]:
    local_service = LocalWritingService(tmp_path / "writing_helpers.db")
    scope = WritingScopeService(local_service=local_service, server_service=None)
    return local_service, scope


def _seed_project(
    local_service: LocalWritingService,
    *,
    scene_a_title: str = "Harbor Dawn",
    scene_a_text: str = "Captain Vane stood at the lantern railing watching the fog.",
    scene_b_title: str | None = None,
    scene_b_text: str = "Inside the midnight vault, iron keys hung on pegs.",
) -> dict[str, Any]:
    proj = local_service.create_project(
        title="Lantern Chronicles",
        genre="Mystery",
        synopsis="A coastal noir mystery.",
    )
    ms = local_service.create_manuscript(proj["id"], title="Book I")
    ch = local_service.create_chapter(
        proj["id"], title="Chapter 1", manuscript_id=ms["id"]
    )
    sc1 = local_service.create_scene(
        ch["id"],
        title=scene_a_title,
        content_markdown=scene_a_text,
        synopsis="Opening harbor scene.",
    )
    sc2 = None
    if scene_b_title:
        sc2 = local_service.create_scene(
            ch["id"],
            title=scene_b_title,
            content_markdown=scene_b_text,
            synopsis="Second scene in the vault.",
        )
    return {
        "project": proj,
        "manuscript": ms,
        "chapter": ch,
        "scene1": sc1,
        "scene2": sc2,
    }


async def _settle(pilot: Any, screen: WritingScreen) -> None:
    await screen.workers.wait_for_complete()
    await pilot.pause()


async def _wait_for_status(
    pilot: Any,
    screen: WritingScreen,
    expected_substring: str,
    *,
    timeout_s: float = 4.0,
) -> str:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    last_text = ""
    while loop.time() < deadline:
        await pilot.pause(0.05)
        try:
            last_text = str(screen.query_one("#writing-status-strip", Static).render())
        except Exception:
            last_text = ""
        if expected_substring in last_text:
            return last_text
    raise AssertionError(
        f"Timed out waiting for {expected_substring!r} in status strip; last={last_text!r}"
    )


async def _wait_for_job_status(
    local_service: LocalWritingService,
    project_id: str,
    expected_status: str,
    *,
    timeout_s: float = 4.0,
) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while loop.time() < deadline:
        jobs = local_service.list_helper_jobs(
            source="local", project_id=project_id, include_discarded=False
        )
        for job in jobs:
            if job.get("status") == expected_status:
                return job
        await asyncio.sleep(0.03)
    raise AssertionError(f"Timed out waiting for helper job status {expected_status!r}")


@pytest.mark.asyncio
async def test_quiet_dispatch_preserves_quiet_mode_focus_and_zero_toasts(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    _seed_project(local_service)

    started_event = asyncio.Event()
    release_event = asyncio.Event()

    async def _slow_completion(messages: list[dict[str, str]], **kwargs: Any) -> tuple[str, str]:
        del messages, kwargs
        started_event.set()
        await release_event.wait()
        return (
            "TestAI / draft-1",
            json.dumps(
                {
                    "name": "Captain Vane",
                    "role": "supporting",
                    "appearance": "Weathered coat and brass compass.",
                }
            ),
        )

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_slow_completion,
        provider_label_resolver=lambda: ("TestAI / draft-1", None),
    )
    app = _HelpersTestApp(scope, helper_runtime=runtime)

    async with app.run_test(size=(130, 32)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)

        screen_notifications: list[str] = []
        orig_screen_notify = screen.notify

        def _spy_screen_notify(message: str, *args: Any, **kwargs: Any) -> None:
            screen_notifications.append(str(message))
            orig_screen_notify(message, *args, **kwargs)

        screen.notify = _spy_screen_notify  # type: ignore[method-assign]

        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)
        assert screen.has_class("-writing-quiet")

        # Select "Captain Vane" in editor and dispatch Character helper via ctrl+g h c
        editor.focus()
        editor.selection = Selection((0, 0), (0, 12))
        await pilot.pause()
        assert editor.selected_passage() == "Captain Vane"

        await pilot.press("ctrl+g", "h", "c")
        await pilot.pause()
        assert isinstance(app.screen, WritingHelperDispatchModal)
        prompt_input = app.screen.query_one("#writing-helper-prompt", Input)
        assert prompt_input.value == "Captain Vane"

        # Submit dispatch modal
        await pilot.click("#writing-helper-submit")
        await asyncio.wait_for(started_event.wait(), timeout=3.0)
        running_strip = await _wait_for_status(pilot, screen, "1 running")

        # Stays in Quiet mode, focus returns straight to editor, zero toasts
        assert screen.has_class("-writing-quiet")
        assert not screen.has_class("-writing-workbench")
        assert app.focused is editor
        assert "1 running" in running_strip
        assert app.recorded_notifications == []
        assert screen_notifications == []

        # Allow helper to finish and verify quiet transition to "1 ready"
        release_event.set()
        ready_strip = await _wait_for_status(pilot, screen, "1 ready")
        assert "1 ready" in ready_strip
        assert "1 running" not in ready_strip
        assert screen.has_class("-writing-quiet")
        assert app.recorded_notifications == []
        assert screen_notifications == []


@pytest.mark.asyncio
async def test_inbox_review_and_truthful_footer_zones(tmp_path: Path) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_project(local_service)

    async def _quick_completion(messages: list[dict[str, str]], **kwargs: Any) -> tuple[str, str]:
        del messages, kwargs
        return "TestAI / editor", "Check pacing on the lantern reveal."

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_quick_completion,
        provider_label_resolver=lambda: ("TestAI / editor", None),
    )
    app = _HelpersTestApp(scope, helper_runtime=runtime)

    async with app.run_test(size=(130, 32)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)

        # Dispatch a custom task first and wait for completion
        await pilot.press("ctrl+g", "h", "t")
        await pilot.pause()
        assert isinstance(app.screen, WritingHelperDispatchModal)
        app.screen.query_one("#writing-helper-prompt", Input).value = "Check pacing"
        await pilot.click("#writing-helper-submit")
        await _wait_for_job_status(local_service, seeded["project"]["id"], "ready")
        await _wait_for_status(pilot, screen, "1 ready")

        agent = screen.query_one("#writing-agent-panel", WritingAgentPanel)
        footer = screen.query_one(AppFooterStatus)

        # Open Inbox via ctrl+g i -> Workbench with Inbox list footer
        await pilot.press("ctrl+g", "i")
        await _settle(pilot, screen)
        assert screen.has_class("-writing-workbench")
        assert agent.active_sub_zone() == "agent_inbox_list"
        assert "Enter" in footer.shortcut_text
        assert "j/k" in footer.shortcut_text

        # Press Enter -> Detail view with agent_inbox_detail footer
        await pilot.press("enter")
        await pilot.pause()
        assert agent.active_sub_zone() == "agent_inbox_detail"
        assert "Expand" in footer.shortcut_text
        assert "Back" in footer.shortcut_text

        # Press 'e' -> opens WritingHelperReviewModal
        await pilot.press("e")
        await pilot.pause()
        assert isinstance(app.screen, WritingHelperReviewModal)

        # Press Esc -> closes modal cleanly back to Inbox detail
        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is screen
        assert agent.active_sub_zone() == "agent_inbox_detail"


@pytest.mark.asyncio
async def test_origin_scene_pinning_across_scene_switch(tmp_path: Path) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_project(
        local_service,
        scene_a_title="Harbor Dawn",
        scene_b_title="Midnight Vault",
    )
    scene_a = seeded["scene1"]
    scene_b = seeded["scene2"]
    project = seeded["project"]

    async def _char_completion(messages: list[dict[str, str]], **kwargs: Any) -> tuple[str, str]:
        del messages, kwargs
        return (
            "TestAI / char",
            json.dumps(
                {
                    "name": "Elara Vance",
                    "role": "protagonist",
                    "motivation": "Uncover the smuggling ledger.",
                }
            ),
        )

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_char_completion,
        provider_label_resolver=lambda: ("TestAI / char", None),
    )
    app = _HelpersTestApp(scope, helper_runtime=runtime)

    async with app.run_test(size=(130, 32)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        assert screen.session_state.scene_id == scene_a["id"]

        # Dispatch Character helper while in Scene A
        await pilot.press("ctrl+g", "h", "c")
        await pilot.pause()
        assert isinstance(app.screen, WritingHelperDispatchModal)
        app.screen.query_one("#writing-helper-prompt", Input).value = "Draft Elara Vance"
        await pilot.click("#writing-helper-submit")
        job = await _wait_for_job_status(local_service, project["id"], "ready")
        assert job["origin_scene_id"] == scene_a["id"]
        await _wait_for_status(pilot, screen, "1 ready")

        # Switch active editor to Scene B
        await screen._switch_to_scene(scene_b["id"])
        await _settle(pilot, screen)
        assert screen.session_state.scene_id == scene_b["id"]

        # Open Inbox, open detail, verify Target shows Scene A, and click Save & Link
        await pilot.press("ctrl+g", "i")
        await _settle(pilot, screen)
        await pilot.press("enter")
        await pilot.pause()

        target_text = str(
            screen.query_one("#writing-inbox-detail-target", Static).render()
        )
        assert "Harbor Dawn" in target_text

        await pilot.click("#writing-inbox-action-primary")
        await _settle(pilot, screen)

        # Verify character created AND linked strictly to Scene A (NOT Scene B)
        chars = local_service.list_characters(project["id"])
        assert [c["name"] for c in chars] == ["Elara Vance"]
        scene_a_chars = local_service.list_scene_characters(scene_a["id"])
        scene_b_chars = local_service.list_scene_characters(scene_b["id"])
        assert [c["name"] for c in scene_a_chars] == ["Elara Vance"]
        assert scene_b_chars == []

        saved_job = local_service.get_helper_job(job["id"])
        assert saved_job is not None
        assert saved_job["status"] == "saved"
        status_text = str(screen.query_one("#writing-status-strip", Static).render())
        assert "1 ready" not in status_text


@pytest.mark.asyncio
async def test_duplicate_name_guard_opens_review_modal_and_renames(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_project(local_service)
    project = seeded["project"]
    local_service.create_character(project["id"], name="Captain Vane", role="supporting")

    async def _dup_char_completion(messages: list[dict[str, str]], **kwargs: Any) -> tuple[str, str]:
        del messages, kwargs
        return (
            "TestAI / char",
            json.dumps(
                {
                    "name": "Captain Vane",
                    "role": "mentor",
                    "backstory": "Retired harbormaster.",
                }
            ),
        )

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_dup_char_completion,
        provider_label_resolver=lambda: ("TestAI / char", None),
    )
    app = _HelpersTestApp(scope, helper_runtime=runtime)

    async with app.run_test(size=(130, 32)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)

        await pilot.press("ctrl+g", "h", "c")
        await pilot.pause()
        app.screen.query_one("#writing-helper-prompt", Input).value = "Captain Vane"
        await pilot.click("#writing-helper-submit")
        job = await _wait_for_job_status(local_service, project["id"], "ready")
        await _wait_for_status(pilot, screen, "1 ready")

        # Open Inbox -> Detail -> click Save in slim rail -> opens ReviewModal with duplicate warning
        await pilot.press("ctrl+g", "i")
        await _settle(pilot, screen)
        await pilot.press("enter")
        await pilot.pause()
        await pilot.click("#writing-inbox-action-primary")
        await _settle(pilot, screen)

        assert isinstance(app.screen, WritingHelperReviewModal)
        warning_text = str(
            app.screen.query_one("#writing-helper-duplicate-warning", Static).render()
        )
        assert "Captain Vane" in warning_text
        rename_input = app.screen.query_one("#writing-helper-rename-input", Input)
        assert rename_input.value == "Captain Vane"

        # Rename to avoid collision and click Save
        rename_input.value = "Captain Vane (Elder)"
        await pilot.click("#writing-helper-review-save")
        await _settle(pilot, screen)

        names = sorted(c["name"] for c in local_service.list_characters(project["id"]))
        assert names == ["Captain Vane", "Captain Vane (Elder)"]
        saved_job = local_service.get_helper_job(job["id"])
        assert saved_job is not None
        assert saved_job["status"] == "saved"


@pytest.mark.asyncio
async def test_cross_screen_survival_preserves_running_job_and_rehydrates_on_remount(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_project(local_service)
    project = seeded["project"]

    started_event = asyncio.Event()
    release_event = asyncio.Event()

    async def _gated_completion(messages: list[dict[str, str]], **kwargs: Any) -> tuple[str, str]:
        del messages, kwargs
        started_event.set()
        await release_event.wait()
        return "TestAI / task", "Completed while away from WritingScreen."

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_gated_completion,
        provider_label_resolver=lambda: ("TestAI / task", None),
    )
    app = _HelpersTestApp(scope, helper_runtime=runtime, attach_runtime_to_app=True)

    async with app.run_test(size=(130, 32)) as pilot:
        screen1 = app.writing_screen
        await _settle(pilot, screen1)

        # Dispatch a slow custom job on Screen 1
        await pilot.press("ctrl+g", "h", "t")
        await pilot.pause()
        app.screen.query_one("#writing-helper-prompt", Input).value = "Check continuity"
        await pilot.click("#writing-helper-submit")
        await asyncio.wait_for(started_event.wait(), timeout=3.0)
        await _wait_for_status(pilot, screen1, "1 running")

        # Unmount Screen 1 while job is running
        await app.pop_screen()
        await pilot.pause()
        assert len(runtime._subscribers) == 0

        # Let job complete in background without WritingScreen mounted
        release_event.set()
        completed = await _wait_for_job_status(local_service, project["id"], "ready")
        assert completed["result_markdown"] == "Completed while away from WritingScreen."

        # Mount a fresh WritingScreen on the same app (sharing app._writing_helper_runtime)
        screen2 = WritingScreen(app, writing_scope_service=scope)
        await app.push_screen(screen2)
        await _settle(pilot, screen2)

        ready_strip = await _wait_for_status(pilot, screen2, "1 ready")
        assert "1 ready" in ready_strip

        await pilot.press("ctrl+g", "i")
        await _settle(pilot, screen2)
        inbox_list = screen2.query_one("#writing-inbox-list", OptionList)
        assert inbox_list.option_count == 1
        await pilot.press("enter")
        await pilot.pause()
        detail_body = str(
            screen2.query_one("#writing-inbox-detail-body", Static).render()
        )
        assert "Completed while away from WritingScreen." in detail_body


@pytest.mark.asyncio
async def test_research_helper_saves_grounded_citations_to_origin_scene(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_project(local_service)
    project = seeded["project"]
    scene1 = seeded["scene1"]

    async def _web_runner(query: str, limit: int) -> tuple[str, tuple[dict[str, str], ...]]:
        del query, limit
        return (
            "duckduckgo",
            (
                {
                    "title": "Harbor Lantern History",
                    "url": "https://example.test/lanterns",
                    "snippet": "Brass oil lanterns guided 1890s harbor pilots through fog.",
                },
            ),
        )

    async def _research_completion(messages: list[dict[str, str]], **kwargs: Any) -> tuple[str, str]:
        del messages, kwargs
        return (
            "TestAI / research",
            "Harbor pilots relied on brass oil lanterns during dense fog [S1].",
        )

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_research_completion,
        provider_label_resolver=lambda: ("TestAI / research", None),
        web_search_runner=_web_runner,
    )
    app = _HelpersTestApp(scope, helper_runtime=runtime)

    async with app.run_test(size=(130, 32)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)

        # Open Research dispatch modal via ctrl+g h r
        await pilot.press("ctrl+g", "h", "r")
        await pilot.pause()
        assert isinstance(app.screen, WritingHelperDispatchModal)
        app.screen.query_one("#writing-helper-prompt", Input).value = "1890s harbor lanterns"
        # Toggle off project & library so only web is selected (and verify persistence)
        app.screen.query_one("#writing-helper-src-project", Checkbox).value = False
        app.screen.query_one("#writing-helper-src-library", Checkbox).value = False
        await pilot.click("#writing-helper-submit")

        job = await _wait_for_job_status(local_service, project["id"], "ready")
        await _wait_for_status(pilot, screen, "1 ready")

        # Open Inbox -> Detail -> verify grounded [S1] brief -> Save Citations
        await pilot.press("ctrl+g", "i")
        await _settle(pilot, screen)
        await pilot.press("enter")
        await pilot.pause()

        body_text = str(screen.query_one("#writing-inbox-detail-body", Static).render())
        assert "[S1]" in body_text
        assert "Harbor Lantern History" in body_text

        await pilot.click("#writing-inbox-action-primary")
        await _settle(pilot, screen)

        citations = local_service.list_citations(scene1["id"])
        assert len(citations) == 1
        assert citations[0]["source_title"] == "Harbor Lantern History"
        assert citations[0]["source_id"] == "https://example.test/lanterns"

        saved_job = local_service.get_helper_job(job["id"])
        assert saved_job is not None
        assert saved_job["status"] == "saved"

        # Re-open Research dispatch modal and verify source toggle selection persisted
        await pilot.press("ctrl+g", "h", "r")
        await pilot.pause()
        assert isinstance(app.screen, WritingHelperDispatchModal)
        assert app.screen.query_one("#writing-helper-src-project", Checkbox).value is False
        assert app.screen.query_one("#writing-helper-src-library", Checkbox).value is False
        assert app.screen.query_one("#writing-helper-src-web", Checkbox).value is True
        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
async def test_inbox_copy_discard_and_unstructured_save_disabled(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_project(local_service)
    project = seeded["project"]

    async def _unstructured_completion(messages: list[dict[str, str]], **kwargs: Any) -> tuple[str, str]:
        del messages, kwargs
        return "TestAI / char", "Plain prose character sketch without JSON."

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_unstructured_completion,
        provider_label_resolver=lambda: ("TestAI / char", None),
    )
    app = _HelpersTestApp(scope, helper_runtime=runtime)

    async with app.run_test(size=(130, 32)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)

        await pilot.press("ctrl+g", "h", "c")
        await pilot.pause()
        app.screen.query_one("#writing-helper-prompt", Input).value = "Sketch dockmaster"
        await pilot.click("#writing-helper-submit")
        await _wait_for_job_status(local_service, project["id"], "ready")
        await _wait_for_status(pilot, screen, "1 ready")

        await pilot.press("ctrl+g", "i")
        await _settle(pilot, screen)
        await pilot.press("enter")
        await pilot.pause()

        # Save disabled for unstructured character draft
        save_btn = screen.query_one("#writing-inbox-action-primary", Button)
        assert save_btn.disabled is True
        notice = str(screen.query_one("#writing-inbox-detail-notice", Static).render())
        assert "Unstructured reply" in notice

        # Copy copies cleanly with zero toasts
        await pilot.click("#writing-inbox-action-secondary")
        await _settle(pilot, screen)
        assert app.clipboard_copies == ["Plain prose character sketch without JSON."]
        assert app.recorded_notifications == []

        # Discard removes job from Inbox
        await pilot.click("#writing-inbox-action-danger")
        await _settle(pilot, screen)
        inbox_list = screen.query_one("#writing-inbox-list", OptionList)
        assert inbox_list.option_count == 0


def test_helper_target_label_and_save_disabled_reason_contracts() -> None:
    from tldw_chatbook.UI.Writing_Modules.writing_screen_helpers import (
        compute_helper_save_disabled_reason,
        compute_helper_target_label,
    )

    # Character / world_info without origin_scene_id -> "Project only"
    char_no_scene = {
        "kind": "character",
        "status": "ready",
        "origin_scene_id": None,
        "result_payload": {"structured_valid": True, "draft": {"name": "Vane"}},
    }
    assert (
        compute_helper_target_label(
            char_no_scene, active_scene_id="sc-1", active_scene_title="Harbor"
        )
        == "Project only"
    )
    assert (
        compute_helper_save_disabled_reason(
            char_no_scene,
            active_scene_id="sc-1",
            can_create_character=True,
            can_create_world_info=True,
            can_create_citation=True,
        )
        is None
    )
    assert (
        compute_helper_save_disabled_reason(
            char_no_scene,
            active_scene_id="sc-1",
            can_create_character=False,
            can_create_world_info=True,
            can_create_citation=True,
        )
        == "Character save unavailable for this source"
    )

    # Research without origin_scene_id falls back to active scene, or disables save if none
    research_no_origin = {
        "kind": "research",
        "status": "ready",
        "origin_scene_id": None,
        "result_payload": {
            "ungrounded": False,
            "citations": [{"tag": "S1", "source_title": "Doc"}],
        },
    }
    assert (
        compute_helper_target_label(
            research_no_origin, active_scene_id="sc-2", active_scene_title="Vault"
        )
        == "Attach to current scene: Vault"
    )
    # Research whose origin_scene_id was deleted (absent from known_scene_ids)
    research_deleted_origin = {
        "kind": "research",
        "status": "ready",
        "origin_scene_id": "sc-deleted",
        "origin_scene_title": "Gone Scene",
        "result_payload": {
            "ungrounded": False,
            "citations": [{"tag": "S1", "source_title": "Doc"}],
        },
    }
    assert (
        compute_helper_target_label(
            research_deleted_origin,
            active_scene_id="sc-2",
            active_scene_title="Vault",
            known_scene_ids={"sc-2"},
        )
        == "Attach to current scene: Vault"
    )
    assert (
        compute_helper_save_disabled_reason(
            research_deleted_origin,
            active_scene_id="sc-2",
            can_create_character=True,
            can_create_world_info=True,
            can_create_citation=True,
            known_scene_ids={"sc-2"},
        )
        is None
    )
    assert (
        compute_helper_target_label(
            research_deleted_origin,
            active_scene_id=None,
            active_scene_title="",
            known_scene_ids={"sc-2"},
        )
        == "No scene open"
    )
    assert (
        compute_helper_save_disabled_reason(
            research_deleted_origin,
            active_scene_id=None,
            can_create_character=True,
            can_create_world_info=True,
            can_create_citation=True,
            known_scene_ids={"sc-2"},
        )
        == "Originating scene was deleted — open a scene to attach citations"
    )
    assert (
        compute_helper_target_label(
            research_no_origin, active_scene_id=None, active_scene_title=""
        )
        == "No scene open"
    )
    assert (
        compute_helper_save_disabled_reason(
            research_no_origin,
            active_scene_id=None,
            can_create_character=True,
            can_create_world_info=True,
            can_create_citation=True,
        )
        == "Open a scene to attach citations"
    )
    assert (
        compute_helper_save_disabled_reason(
            {
                "kind": "research",
                "status": "ready",
                "origin_scene_id": "sc-1",
                "result_payload": {"ungrounded": True, "citations": []},
            },
            active_scene_id="sc-1",
            can_create_character=True,
            can_create_world_info=True,
            can_create_citation=True,
        )
        == "No grounded citations to save"
    )
    assert (
        compute_helper_target_label(
            {"kind": "custom", "status": "ready"},
            active_scene_id="sc-1",
            active_scene_title="Harbor",
        )
        == "Brief only"
    )


@pytest.mark.asyncio
async def test_app_lived_runtime_config_provider_does_not_retain_screen_and_uses_owner(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    _seed_project(local_service)

    class _BareHostApp(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def __init__(self) -> None:
            super().__init__()
            self.writing_scope_service = scope
            self.app_config: dict[str, Any] = {
                "api_settings": {"openai": {"model": "gpt-4o-mini"}}
            }
            self._writing_helper_runtime: Any | None = None

    app = _BareHostApp()
    async with app.run_test(size=(130, 32)) as pilot:
        # Exercise the fallback branch where app_instance is None and owner resolves to self.app
        screen = WritingScreen(None, writing_scope_service=scope)  # type: ignore[arg-type]
        screen_ref = weakref.ref(screen)
        await app.push_screen(screen)
        await _settle(pilot, screen)

        runtime = app._writing_helper_runtime
        assert runtime is not None
        assert runtime._config_provider() == app.app_config

        # Closure/callable must not reference the WritingScreen instance
        closure_cells = getattr(runtime._config_provider, "__closure__", None) or ()
        closure_values = [cell.cell_contents for cell in closure_cells]
        assert screen not in closure_values
        assert screen not in gc.get_referents(runtime._config_provider)

        # Unmount and release local reference -> runtime must not pin the unmounted screen
        await app.pop_screen()
        await pilot.pause()
        del screen
        del closure_cells
        del closure_values
        gc.collect()
        assert screen_ref() is None


@pytest.mark.asyncio
async def test_inbox_action_failures_surface_quiet_status_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_project(local_service)
    project = seeded["project"]
    scene = seeded["scene1"]
    job = local_service.create_helper_job(
        source="local",
        project_id=project["id"],
        kind="character",
        title="Captain Vane",
        prompt="Draft Captain Vane",
        origin_scene_id=scene["id"],
        origin_scene_title=scene["title"],
        status="ready",
    )
    local_service.update_helper_job(
        job["id"],
        result_markdown="Captain Vane draft",
        result_payload={
            "structured_valid": True,
            "draft": {"name": "Captain Vane", "role": "supporting"},
        },
    )

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        provider_label_resolver=lambda: ("TestAI / model", None),
    )

    async def _boom_save(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("disk full")

    async def _boom_delete(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("delete locked")

    async def _boom_cancel(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("cancel boom")

    monkeypatch.setattr(runtime, "save_job", _boom_save)
    monkeypatch.setattr(runtime, "delete_saved", _boom_delete)
    monkeypatch.setattr(runtime, "cancel", _boom_cancel)

    app = _HelpersTestApp(scope, helper_runtime=runtime)
    async with app.run_test(size=(130, 32)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)

        await screen._handle_inbox_action(job["id"], "save", from_review_modal=True)
        await pilot.pause()
        assert screen._status_notice and "save failed" in screen._status_notice.lower()
        strip_save = str(screen.query_one("#writing-status-strip", Static).render())
        assert "Save failed" in strip_save

        await screen._handle_inbox_action(job["id"], "delete")
        await pilot.pause()
        assert screen._status_notice and "delete failed" in screen._status_notice.lower()
        strip_del = str(screen.query_one("#writing-status-strip", Static).render())
        assert "Delete failed" in strip_del

        await screen._handle_inbox_action(job["id"], "cancel")
        await pilot.pause()
        assert screen._status_notice and "cancel failed" in screen._status_notice.lower()
        strip_cancel = str(screen.query_one("#writing-status-strip", Static).render())
        assert "Cancel failed" in strip_cancel


@pytest.mark.asyncio
async def test_narrow_terminal_review_modal_dismiss_falls_back_to_editor_focus(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_project(local_service)
    project = seeded["project"]
    scene = seeded["scene1"]
    job = local_service.create_helper_job(
        source="local",
        project_id=project["id"],
        kind="custom",
        title="Pacing check",
        prompt="Check pacing",
        origin_scene_id=scene["id"],
        origin_scene_title=scene["title"],
        status="ready",
    )
    local_service.update_helper_job(
        job["id"],
        result_markdown="Trim opening paragraph.",
    )
    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        provider_label_resolver=lambda: ("TestAI / model", None),
    )
    app = _HelpersTestApp(scope, helper_runtime=runtime)

    # Narrow terminal (< NARROW_WORKBENCH_WIDTH=100) collapses rails unless overridden.
    async with app.run_test(size=(85, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)

        screen.session_state.mode = "workbench"
        screen.session_state.agent_visible = True
        screen.session_state.explicit_rail_override = False
        screen._apply_session_classes()
        agent = screen.query_one("#writing-agent-panel", WritingAgentPanel)
        agent.set_panel_mode("inbox", focus=False)
        await pilot.pause()

        assert screen.has_class("-agent-hidden")
        assert screen.session_state.effective_rails(85)[1] is False

        screen._on_helper_review_modal_dismissed(job["id"], None)
        await pilot.pause()

        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)
        assert app.focused is editor


@pytest.mark.asyncio
async def test_late_helper_runtime_creation_subscribes_for_live_events(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_project(local_service)
    project = seeded["project"]

    class _DelayedScopeApp(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def __init__(self) -> None:
            super().__init__()
            self.writing_scope_service: Any | None = None
            self.app_config: dict[str, Any] = {}
            self._writing_helper_runtime: Any | None = None
            self.writing_screen = WritingScreen(self, writing_scope_service=None)

        def on_mount(self) -> None:
            self.push_screen(self.writing_screen)

    app = _DelayedScopeApp()
    async with app.run_test(size=(130, 32)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        assert screen._helper_runtime is None
        assert screen._subscribed_helper_runtime is None

        # Attach scope service AFTER on_mount and ensure runtime lazily.
        app.writing_scope_service = scope
        screen.session_state.source = "local"
        screen.session_state.project_id = project["id"]
        runtime = screen._ensure_helper_runtime()
        assert runtime is not None
        assert screen._subscribed_helper_runtime is runtime

        # Create a ready job and notify -> subscribed screen refreshes automatically.
        late_job = local_service.create_helper_job(
            source="local",
            project_id=project["id"],
            kind="custom",
            title="Late job",
            prompt="Late prompt",
            status="ready",
        )
        local_service.update_helper_job(late_job["id"], result_markdown="Done")
        runtime._notify("ready", "local", project["id"])
        ready_strip = await _wait_for_status(pilot, screen, "1 ready")
        assert "1 ready" in ready_strip


@pytest.mark.asyncio
async def test_inbox_preview_detects_deleted_origin_scene_via_known_scene_ids(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_project(
        local_service,
        scene_a_title="Deleted Harbor",
        scene_b_title="Active Vault",
    )
    project = seeded["project"]
    scene_a = seeded["scene1"]
    scene_b = seeded["scene2"]

    job = local_service.create_helper_job(
        source="local",
        project_id=project["id"],
        kind="research",
        title="Harbor tides",
        prompt="Harbor tides",
        origin_scene_id=scene_a["id"],
        origin_scene_title=scene_a["title"],
        status="ready",
    )
    local_service.update_helper_job(
        job["id"],
        result_markdown="Tide facts [S1].",
        result_payload={
            "ungrounded": False,
            "citations": [
                {
                    "tag": "S1",
                    "source_type": "web",
                    "source_id": "https://example.org/tides",
                    "source_title": "Almanac",
                    "excerpt": "High tide at dusk.",
                }
            ],
        },
    )
    # Delete originating scene before loading WritingScreen -> scene_b becomes active.
    local_service.delete_scene(scene_a["id"])

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        provider_label_resolver=lambda: ("TestAI / model", None),
    )
    app = _HelpersTestApp(scope, helper_runtime=runtime)
    async with app.run_test(size=(130, 32)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        assert screen.session_state.scene_id == scene_b["id"]

        await pilot.press("ctrl+g", "i")
        await _settle(pilot, screen)
        assert (
            screen._helper_target_labels[job["id"]]
            == "Attach to current scene: Active Vault"
        )
        assert job["id"] not in screen._helper_save_disabled_reasons


