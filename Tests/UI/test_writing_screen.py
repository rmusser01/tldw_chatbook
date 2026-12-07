from __future__ import annotations

import asyncio
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any, AsyncIterator

import pytest
from textual.binding import Binding
from textual.command import DiscoveryHit, Hit
from textual.widgets import Button, Input, OptionList, Static
from textual.widgets.text_area import Selection

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.UI.Navigation.main_navigation import MainNavigationBar
from tldw_chatbook.UI.Screens.writing_screen import WritingScreen
from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
    WritingAssistantRequest,
)
from tldw_chatbook.UI.Writing_Modules.writing_session_state import (
    NARROW_WORKBENCH_WIDTH,
)
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.Widgets.Writing.writing_agent_panel import WritingAgentPanel
from tldw_chatbook.Widgets.Writing.writing_leader_popup import WritingLeaderPopup
from tldw_chatbook.Widgets.Writing.writing_modals import (
    WritingMetadataModal,
    WritingNameInputModal,
    WritingQuickJumpModal,
    WritingTrashModal,
    WritingVersionsModal,
)
from tldw_chatbook.Widgets.Writing.writing_outline_rail import WritingOutlineRail
from tldw_chatbook.Widgets.Writing.writing_prose_editor import WritingProseEditor
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Writing_Interop.local_writing_service import LocalWritingService
from tldw_chatbook.Writing_Interop.writing_scope_service import WritingScopeService


class _FakeAssistantBackend:
    """In-memory deterministic WritingAssistantBackend double for screen tests."""

    def __init__(
        self,
        *,
        provider_label: str = "OpenAI / gpt-4o-mini",
        block_reason: str | None = None,
        chunks: tuple[str, ...] = ("Tighten ", "the lead."),
    ) -> None:
        self.provider_label = provider_label
        self.block_reason = block_reason
        self.chunks = chunks
        self.requests: list[WritingAssistantRequest] = []
        self.cancelled = 0

    def resolve_provider_label(self) -> tuple[str, str | None]:
        return self.provider_label, self.block_reason

    async def stream_reply(
        self, request: WritingAssistantRequest
    ) -> AsyncIterator[str]:
        self.requests.append(request)
        for chunk in self.chunks:
            yield chunk

    def cancel(self) -> None:
        self.cancelled += 1


class _MockServerWritingService:
    """Minimal ServerWritingService stand-in for fidelity and capability tests."""

    def __init__(self, scene_record: dict[str, Any]) -> None:
        self._scene = dict(scene_record)

    def list_projects(
        self, limit: int = 200, offset: int = 0, **kwargs: Any
    ) -> list[dict[str, Any]]:
        del limit, offset, kwargs
        return [{"id": "srv-p1", "title": "Server Novel", "version": 1}]

    def get_structure(self, project_id: str) -> dict[str, Any]:
        return {
            "source": "server",
            "project_id": project_id,
            "manuscripts": [
                {
                    "manuscript": {"id": "srv-m1", "title": "Book I", "version": 1},
                    "chapters": [
                        {
                            "chapter": {"id": "srv-c1", "title": "Ch 1", "version": 1},
                            "scenes": [dict(self._scene)],
                        }
                    ],
                }
            ],
            "unassigned_chapters": [],
        }

    def get_scene(self, scene_id: str) -> dict[str, Any]:
        assert scene_id == self._scene["id"]
        return dict(self._scene)


class _WritingTestApp(ConsolidatedCSSApp):
    """Lightweight real-CSS app hosting a real WritingScreen(BaseAppScreen)."""

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]
    BINDINGS = [
        Binding("ctrl+shift+f", "toggle_focus_mode", "Focus", show=False),
    ]

    def __init__(
        self,
        scope: WritingScopeService | None,
        *,
        assistant_backend: _FakeAssistantBackend | None = None,
    ) -> None:
        super().__init__()
        self.writing_scope_service = scope
        self.app_config: dict[str, Any] = {}
        self.clipboard_copies: list[str] = []
        self.handoffs: list[tuple[Any, str]] = []
        self.focus_mode: bool = False
        self.writing_screen = WritingScreen(
            self,
            writing_scope_service=scope,
            assistant_backend=assistant_backend,
        )

    def copy_to_clipboard(self, text: str) -> None:
        self.clipboard_copies.append(text)

    def open_chat_with_handoff(
        self,
        payload: Any,
        *,
        action_label: str = "Use in Chat",
    ) -> bool:
        self.handoffs.append((payload, action_label))
        return True

    def action_toggle_focus_mode(self) -> None:
        local_toggle = getattr(self.screen, "handle_focus_toggle", None)
        if callable(local_toggle) and local_toggle():
            return
        self.focus_mode = not self.focus_mode

    def on_mount(self) -> None:
        self.push_screen(self.writing_screen)


def _build_scope(
    tmp_path: Path,
    *,
    server_service: Any = None,
) -> tuple[LocalWritingService, WritingScopeService]:
    local_service = LocalWritingService(tmp_path / "writing.db")
    scope = WritingScopeService(
        local_service=local_service,
        server_service=server_service,
    )
    return local_service, scope


@pytest.fixture(autouse=True)
def _bind_test_config_source(monkeypatch: pytest.MonkeyPatch) -> None:
    from Tests.Backup_Recovery.config_test_support import install_config_source

    install_config_source(monkeypatch)


async def _settle(pilot: Any, screen: WritingScreen) -> None:
    """Wait for screen workers to complete and flush follow-up UI messages."""
    await screen.workers.wait_for_complete()
    await pilot.pause()


def _seed_sample_novel(
    local_service: LocalWritingService,
    *,
    scene_text: str = "Opening scene prose.",
    extra_scene: bool = False,
) -> dict[str, Any]:
    proj = local_service.create_project(title="Sample Novel", synopsis="First draft")
    ms = local_service.create_manuscript(proj["id"], title="Manuscript I")
    ch = local_service.create_chapter(
        proj["id"], title="Chapter 1", manuscript_id=ms["id"]
    )
    sc1 = local_service.create_scene(
        ch["id"],
        title="Scene 1",
        content_markdown=scene_text,
        synopsis="Opening beat",
    )
    sc2 = None
    if extra_scene:
        sc2 = local_service.create_scene(
            ch["id"],
            title="Scene 2",
            content_markdown="Second scene prose.",
            synopsis="Follow-up beat",
        )
    return {
        "project": proj,
        "manuscript": ms,
        "chapter": ch,
        "scene1": sc1,
        "scene2": sc2,
    }


@pytest.mark.asyncio
async def test_empty_state_workbench_create_hierarchy_type_and_persist_to_sqlite(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    app = _WritingTestApp(scope)

    async with app.run_test(size=(130, 32)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        shell = screen.query_one("#writing-editor-shell")
        empty_state = screen.query_one("#writing-empty-state")
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)

        # Empty workspace lands in Workbench with empty state visible
        assert screen.has_class("-writing-workbench")
        assert shell.has_class("-writing-no-scene")
        assert empty_state.styles.display != "none"
        assert editor.styles.display == "none"

        # Create Project from empty-state CTA
        await pilot.click("#writing-empty-create-project")
        await pilot.pause()
        assert isinstance(app.screen, WritingNameInputModal)
        app.screen.query_one("#writing-name-input", Input).value = "My First Novel"
        await pilot.click("#writing-name-confirm")
        await _settle(pilot, screen)

        projects = local_service.list_projects()
        assert len(projects) == 1
        assert projects[0]["title"] == "My First Novel"

        # Create Manuscript -> Chapter -> Scene via Leader n m / n c / n s
        await pilot.press("ctrl+g", "n", "m")
        await pilot.pause()
        assert isinstance(app.screen, WritingNameInputModal)
        app.screen.query_one("#writing-name-input", Input).value = "Book One"
        await pilot.click("#writing-name-confirm")
        await _settle(pilot, screen)

        await pilot.press("ctrl+g", "n", "c")
        await pilot.pause()
        assert isinstance(app.screen, WritingNameInputModal)
        app.screen.query_one("#writing-name-input", Input).value = "Chapter One"
        await pilot.click("#writing-name-confirm")
        await _settle(pilot, screen)

        await pilot.press("ctrl+g", "n", "s")
        await pilot.pause()
        assert isinstance(app.screen, WritingNameInputModal)
        app.screen.query_one("#writing-name-input", Input).value = "Scene One"
        await pilot.click("#writing-name-confirm")
        await _settle(pilot, screen)

        # Editor reveals, focuses, and hides empty state
        assert not shell.has_class("-writing-no-scene")
        assert editor.styles.display != "none"
        assert app.focused is editor
        scene_id = screen.session_state.scene_id
        assert scene_id is not None

        # Type prose and save immediately via ctrl+s
        await pilot.press("h", "e", "l", "l", "o", "space", "s", "q", "l", "i", "t", "e")
        await pilot.pause()
        assert screen.session_state.dirty is True
        await pilot.press("ctrl+s")
        await _settle(pilot, screen)
        assert screen.session_state.dirty is False
        saved = local_service.get_scene(scene_id)
        assert saved is not None
        assert saved["content_markdown"] == "hello sqlite"

        # Edit again and verify 1.5s debounced autosave persists to SQLite
        await pilot.press("space", "a", "u", "t", "o")
        await pilot.pause()
        assert screen.session_state.dirty is True
        await pilot.pause(1.8)
        await _settle(pilot, screen)
        assert screen.session_state.dirty is False
        saved_after = local_service.get_scene(scene_id)
        assert saved_after is not None
        assert saved_after["content_markdown"] == "hello sqlite auto"


@pytest.mark.asyncio
async def test_reopen_with_existing_scene_lands_in_quiet_and_toggles_preserve_editor_state(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    lines = [f"Line {idx:02d}: short steady prose." for idx in range(50)]
    seeded = _seed_sample_novel(local_service, scene_text="\n".join(lines))

    app = _WritingTestApp(scope)
    async with app.run_test(size=(130, 28)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        nav = screen.query_one(MainNavigationBar)
        outline = screen.query_one("#writing-outline-rail", WritingOutlineRail)
        agent = screen.query_one("#writing-agent-panel", WritingAgentPanel)
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)

        # Restorable scene lands in Quiet mode with chrome & rails hidden
        assert screen.has_class("-writing-quiet")
        assert nav.styles.display == "none"
        assert outline.styles.display == "none"
        assert agent.styles.display == "none"
        assert screen.session_state.scene_id == seeded["scene1"]["id"]

        # Populate undo stack, cursor location, selection, and scroll offset
        editor.focus()
        await pilot.pause()
        editor.cursor_location = (20, 0)
        await pilot.press("x", "y", "z", "space")
        await pilot.pause()
        editor.scroll_to(y=10, animate=False)
        await pilot.pause()
        editor.selection = Selection((20, 0), (20, 3))
        await pilot.pause()

        ed_before = editor
        loc_before = editor.cursor_location
        sel_before = editor.selection
        scroll_before = editor.scroll_y
        text_before = editor.text

        # Toggle Quiet -> Workbench via ctrl+b
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert screen.has_class("-writing-workbench")
        assert nav.styles.display != "none"
        assert outline.styles.display != "none"
        assert agent.styles.display != "none"
        assert screen.query_one("#writing-prose-editor", WritingProseEditor) is ed_before
        assert editor.cursor_location == loc_before
        assert editor.selection == sel_before
        assert editor.scroll_y == scroll_before

        # Toggle Workbench -> Quiet via ctrl+shift+f (handle_focus_toggle -> True)
        await pilot.press("ctrl+shift+f")
        await pilot.pause()
        assert app.focus_mode is False
        assert screen.has_class("-writing-quiet")
        assert nav.styles.display == "none"
        assert editor.cursor_location == loc_before
        assert editor.selection == sel_before
        assert editor.scroll_y == scroll_before

        # Toggle Quiet -> Workbench via Leader w
        await pilot.press("ctrl+g", "w")
        await pilot.pause()
        assert screen.has_class("-writing-workbench")
        assert screen.query_one("#writing-prose-editor", WritingProseEditor) is ed_before
        assert editor.text == text_before
        assert editor.cursor_location == loc_before
        assert editor.selection == sel_before

        # Undo history survived every mode transition
        editor.undo()
        await pilot.pause()
        assert editor.text != text_before


@pytest.mark.asyncio
async def test_three_rung_esc_ladder_command_state_and_measure_cycling(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    _seed_sample_novel(local_service, scene_text="Alpha brave world.")

    app = _WritingTestApp(scope)
    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)
        popup = screen.query_one("#writing-leader-popup", WritingLeaderPopup)
        shell = screen.query_one("#writing-editor-shell")
        status_strip = screen.query_one("#writing-status-strip", Static)
        footer = screen.query_one(AppFooterStatus)

        editor.focus()
        await pilot.pause()

        # Rung 1: Leader Popup open -> Esc closes popup and returns focus to editor
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert popup.is_open is True
        await pilot.press("escape")
        await pilot.pause()
        assert popup.is_open is False
        assert app.focused is editor

        # Rung 2: Selection active -> Esc clears selection while staying in editor
        editor.selection = Selection((0, 6), (0, 11))
        await pilot.pause()
        assert editor.has_selection() is True
        await pilot.press("escape")
        await pilot.pause()
        assert editor.has_selection() is False
        assert app.focused is editor
        assert screen.in_command_state is False

        # Rung 3: No selection -> Esc enters announced Command state
        await pilot.press("escape")
        await pilot.pause()
        assert screen.in_command_state is True
        assert app.focused is not editor
        assert "Command" in str(status_strip.render())
        assert "Space" in footer.shortcut_text

        # `i` returns cleanly to editor
        await pilot.press("i")
        await pilot.pause()
        assert screen.in_command_state is False
        assert app.focused is editor

        # Esc -> Space opens Leader Popup -> `m` cycles measure back to editor
        assert shell.has_class("-measure-focused")
        await pilot.press("escape")
        await pilot.pause()
        await pilot.press("space")
        await pilot.pause()
        assert popup.is_open is True
        await pilot.press("m")
        await pilot.pause()
        assert popup.is_open is False
        assert shell.has_class("-measure-wide")
        assert app.focused is editor

        await pilot.press("ctrl+g", "m")
        await pilot.pause()
        assert shell.has_class("-measure-full")

        await pilot.press("ctrl+g", "m")
        await pilot.pause()
        assert shell.has_class("-measure-focused")


@pytest.mark.asyncio
async def test_outline_container_click_toggles_without_replacing_open_scene(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_sample_novel(
        local_service,
        scene_text="Alpha prose",
        extra_scene=True,
    )

    app = _WritingTestApp(scope)
    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)
        rail = screen.query_one("#writing-outline-rail", WritingOutlineRail)

        await pilot.press("ctrl+b")
        await pilot.pause()
        assert screen.session_state.scene_id == seeded["scene1"]["id"]
        assert editor.text == "Alpha prose"

        ch_node = rail.find_node("chapter", seeded["chapter"]["id"])
        assert ch_node is not None
        was_expanded = ch_node.is_expanded

        # Selecting/activating Chapter toggles expand/collapse without touching active scene
        rail.focus()
        rail.move_cursor(ch_node)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert ch_node.is_expanded is (not was_expanded)
        assert screen.session_state.scene_id == seeded["scene1"]["id"]
        assert editor.text == "Alpha prose"

        # Expand back and open Scene 2 after making Scene 1 dirty
        await pilot.press("enter")
        await pilot.pause()
        editor.focus()
        await pilot.pause()
        editor.insert(" dirty")
        await pilot.pause()

        sc2_node = rail.find_node("scene", seeded["scene2"]["id"])
        assert sc2_node is not None
        rail.focus()
        rail.move_cursor(sc2_node)
        await pilot.pause()
        await pilot.press("enter")
        await _settle(pilot, screen)

        # Scene 1 flushed to SQLite before loading Scene 2
        assert screen.session_state.scene_id == seeded["scene2"]["id"]
        assert editor.text == "Second scene prose."
        flushed_sc1 = local_service.get_scene(seeded["scene1"]["id"])
        assert flushed_sc1 is not None
        assert "dirty" in flushed_sc1["content_markdown"]


@pytest.mark.asyncio
async def test_leader_versions_delete_trash_metadata_and_outline_reorder(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_sample_novel(
        local_service,
        scene_text="Draft V1",
        extra_scene=True,
    )

    app = _WritingTestApp(scope)
    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)
        rail = screen.query_one("#writing-outline-rail", WritingOutlineRail)

        # Create snapshot via ctrl+g v c
        await pilot.press("ctrl+g", "v", "c")
        await _settle(pilot, screen)
        versions = local_service.list_versions("scene", seeded["scene1"]["id"])
        assert len(versions) >= 1

        # Edit to V2 and save
        editor.focus()
        await pilot.pause()
        editor.load_scene_text("Draft V1")
        editor.cursor_location = (0, len("Draft V1"))
        editor.insert(" -> V2")
        await pilot.pause()
        await pilot.press("ctrl+s")
        await _settle(pilot, screen)
        saved_v2 = local_service.get_scene(seeded["scene1"]["id"])
        assert saved_v2 is not None
        assert saved_v2["content_markdown"] == "Draft V1 -> V2"

        # Restore V1 via ctrl+g v h -> WritingVersionsModal
        await pilot.press("ctrl+g", "v", "h")
        await _settle(pilot, screen)
        assert isinstance(app.screen, WritingVersionsModal)
        v_list = app.screen.query_one("#writing-versions-list", OptionList)
        v_list.highlighted = 0
        await pilot.click("#writing-versions-restore")
        await _settle(pilot, screen)
        assert editor.text == "Draft V1"
        saved_v1 = local_service.get_scene(seeded["scene1"]["id"])
        assert saved_v1 is not None
        assert saved_v1["content_markdown"] == "Draft V1"

        # Enter Workbench, focus Scene 2 in outline, reorder above Scene 1 via shift+up
        await pilot.press("ctrl+b")
        await pilot.pause()
        sc2_node = rail.find_node("scene", seeded["scene2"]["id"])
        assert sc2_node is not None
        rail.focus()
        rail.move_cursor(sc2_node)
        await pilot.pause()
        await pilot.press("shift+up")
        await _settle(pilot, screen)

        structure = local_service.get_structure(seeded["project"]["id"])
        scenes_after_reorder = structure["manuscripts"][0]["chapters"][0]["scenes"]
        assert [s["id"] for s in scenes_after_reorder] == [
            seeded["scene2"]["id"],
            seeded["scene1"]["id"],
        ]

        # Delete Scene 2 via `d` -> ConfirmationDialog -> confirm
        sc2_node = rail.find_node("scene", seeded["scene2"]["id"])
        assert sc2_node is not None
        rail.focus()
        rail.move_cursor(sc2_node)
        await pilot.pause()
        await pilot.press("d")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmationDialog)
        await pilot.click("#confirm-button")
        await _settle(pilot, screen)
        assert rail.find_node("scene", seeded["scene2"]["id"]) is None

        # Restore Scene 2 from Trash via ctrl+g t -> WritingTrashModal
        await pilot.press("ctrl+g", "t")
        await _settle(pilot, screen)
        assert isinstance(app.screen, WritingTrashModal)
        t_list = app.screen.query_one("#writing-trash-list", OptionList)
        t_list.highlighted = 0
        await pilot.click("#writing-trash-restore")
        await _settle(pilot, screen)
        assert rail.find_node("scene", seeded["scene2"]["id"]) is not None

        # Edit metadata via `e` in outline -> WritingMetadataModal
        sc1_node = rail.find_node("scene", seeded["scene1"]["id"])
        assert sc1_node is not None
        rail.focus()
        rail.move_cursor(sc1_node)
        await pilot.pause()
        await pilot.press("e")
        await _settle(pilot, screen)
        assert isinstance(app.screen, WritingMetadataModal)
        app.screen.query_one("#writing-metadata-title", Input).value = "Scene 1 Revised"
        await pilot.click("#writing-metadata-save")
        await _settle(pilot, screen)
        updated_sc1 = local_service.get_scene(seeded["scene1"]["id"])
        assert updated_sc1 is not None
        assert updated_sc1["title"] == "Scene 1 Revised"
        assert "Scene 1 Revised" in str(
            screen.query_one("#writing-scene-title", Static).render()
        )


@pytest.mark.asyncio
async def test_agent_panel_stream_selection_copy_and_console_handoff(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    _seed_sample_novel(
        local_service,
        scene_text="First paragraph.\nSecond paragraph target.",
    )
    backend = _FakeAssistantBackend(chunks=("Tighten ", "the lead."))

    app = _WritingTestApp(scope, assistant_backend=backend)
    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)
        panel = screen.query_one("#writing-agent-panel", WritingAgentPanel)

        # Select passage in editor and jump to agent via ctrl+j
        editor.focus()
        editor.selection = Selection((1, 17), (1, 23))
        await pilot.pause()
        await pilot.press("ctrl+j")
        await pilot.pause()

        assert screen.has_class("-writing-workbench")
        composer = panel.query_one("#writing-agent-composer", Input)
        assert app.focused is composer

        composer.value = "Tighten this"
        await pilot.press("enter")
        await _settle(pilot, screen)

        assert len(backend.requests) == 1
        assert backend.requests[0].context.selected_text == "target"
        assert "First paragraph." in backend.requests[0].context.scene_markdown
        assert panel.last_assistant_reply() == "Tighten the lead."

        await pilot.click("#writing-agent-copy")
        await pilot.pause()
        assert app.clipboard_copies[-1] == "Tighten the lead."

        await pilot.click("#writing-agent-handoff")
        await pilot.pause()
        assert len(app.handoffs) == 1
        payload, label = app.handoffs[0]
        assert label == "Open in Console"
        assert payload.source == "writing"
        assert "First paragraph." in payload.body
        assert "<selected_passage>\ntarget\n</selected_passage>" in payload.body
        assert "Tighten the lead." in payload.body


@pytest.mark.asyncio
async def test_confirm_quit_flushes_dirty_or_prompts_via_await_quit_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_sample_novel(local_service, scene_text="Initial text.")

    app = _WritingTestApp(scope)
    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)
        editor.focus()
        editor.insert(" Edited")
        await pilot.pause()
        assert screen.session_state.dirty is True

        # Case A: dirty buffer flushes cleanly without opening a quit prompt
        prompt_calls: list[Any] = []

        async def _unexpected_prompt(*args: Any, **kwargs: Any) -> bool:
            prompt_calls.append((args, kwargs))
            return False

        monkeypatch.setattr(
            "tldw_chatbook.UI.Screens.writing_screen.await_quit_prompt",
            _unexpected_prompt,
        )
        assert await screen.confirm_quit() is True
        assert prompt_calls == []
        flushed_quit = local_service.get_scene(seeded["scene1"]["id"])
        assert flushed_quit is not None
        assert "Edited" in flushed_quit["content_markdown"]

        # Case B: failing flush delegates to await_quit_prompt with ConfirmationDialog
        editor.insert(" FailedFlush")
        await pilot.pause()
        assert screen.session_state.dirty is True

        async def _failing_flush(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("disk full")

        monkeypatch.setattr(screen._saver, "flush", _failing_flush)

        answers = iter([False, True])

        async def _fake_quit_prompt(
            target_app: Any,
            prompt: Any,
            *,
            no_answer: Any,
            **kwargs: Any,
        ) -> Any:
            prompt_calls.append((target_app, prompt, no_answer))
            return next(answers)

        monkeypatch.setattr(
            "tldw_chatbook.UI.Screens.writing_screen.await_quit_prompt",
            _fake_quit_prompt,
        )
        assert await screen.confirm_quit() is False
        assert await screen.confirm_quit() is True
        assert len(prompt_calls) == 2
        assert isinstance(prompt_calls[0][1], ConfirmationDialog)


@pytest.mark.asyncio
async def test_adr299_footer_hints_server_fidelity_narrow_collapse_and_command_provider(
    tmp_path: Path,
) -> None:
    server_scene = {
        "id": "srv-sc1",
        "chapter_id": "srv-c1",
        "title": "Server Scene",
        "content_plain": "Converted prose without native markdown.",
        "version": 3,
    }
    local_service, scope = _build_scope(
        tmp_path,
        server_service=_MockServerWritingService(server_scene),
    )
    _seed_sample_novel(local_service, scene_text="Local prose.")

    app = _WritingTestApp(scope)
    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        footer = screen.query_one(AppFooterStatus)
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)
        rail = screen.query_one("#writing-outline-rail", WritingOutlineRail)
        panel = screen.query_one("#writing-agent-panel", WritingAgentPanel)
        popup = screen.query_one("#writing-leader-popup", WritingLeaderPopup)
        status_strip = screen.query_one("#writing-status-strip", Static)

        # Truthful ADR-299 hints per focus zone
        editor.focus()
        await pilot.pause()
        assert "Ctrl+S" in footer.shortcut_text
        assert "Ctrl+G" in footer.shortcut_text
        assert "New" not in footer.shortcut_text

        await pilot.press("escape")
        await pilot.pause()
        assert "Space" in footer.shortcut_text
        assert "Ctrl+S" not in footer.shortcut_text
        await pilot.press("i")
        await pilot.pause()

        await pilot.press("ctrl+b")
        await pilot.pause()
        rail.focus()
        await pilot.pause()
        assert "Rename" in footer.shortcut_text
        assert "Delete" in footer.shortcut_text
        assert "Ctrl+S" not in footer.shortcut_text

        panel.focus_composer()
        await pilot.pause()
        assert "Enter" in footer.shortcut_text
        assert "Rename" not in footer.shortcut_text

        # Narrow resize hides secondary agent rail cleanly, widening restores it
        await pilot.resize_terminal(NARROW_WORKBENCH_WIDTH - 10, 30)
        await pilot.pause()
        assert screen.has_class("-agent-hidden")
        await pilot.resize_terminal(130, 30)
        await pilot.pause()
        assert not screen.has_class("-agent-hidden")

        # Command palette provider exposes Writing actions and executes them
        providers = [cls for cls in screen.COMMANDS if "WritingCommandProvider" in cls.__name__]
        assert len(providers) == 1
        provider = providers[0](screen, None)
        discovered = [hit async for hit in provider.discover()]
        assert len(discovered) >= 6
        assert all(isinstance(hit, DiscoveryHit) for hit in discovered)
        matches = [hit async for hit in provider.search("workbench")]
        assert any(isinstance(hit, Hit) for hit in matches)

        # Switching to Server source surfaces lossy fidelity warning & gates unsupported v/t
        await pilot.press("ctrl+g", "s")
        await _settle(pilot, screen)
        assert screen.session_state.source == "server"
        assert "plain_text_fallback" in str(status_strip.render()).lower()
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert "v" not in popup.available_keys()
        assert "t" not in popup.available_keys()
        await pilot.press("escape")
        await pilot.pause()

        # State round-trip
        saved_state = screen.save_state()
        assert saved_state["source"] == "server"
        screen.restore_state({"mode": "quiet", "prose_measure": "wide"})
        assert screen.has_class("-writing-quiet")
        assert screen.query_one("#writing-editor-shell").has_class("-measure-wide")


# --- Review Fix Coverage (Critical #1 & Important #1-#6) ---


@pytest.mark.asyncio
async def test_reload_scene_prompts_when_dirty_and_only_discards_on_confirm(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_sample_novel(local_service, scene_text="Stored draft.")
    app = _WritingTestApp(scope)

    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)

        editor.focus()
        await pilot.pause()
        await pilot.press("x")
        await pilot.pause()
        assert screen.session_state.dirty is True
        dirty_text = editor.text
        assert dirty_text != "Stored draft."

        # Leader r while dirty -> ConfirmationDialog; Cancel preserves unsaved prose
        await pilot.press("ctrl+g", "r")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmationDialog)
        await pilot.click("#cancel-button")
        await _settle(pilot, screen)
        assert screen.session_state.dirty is True
        assert editor.text == dirty_text

        # Leader r -> Confirm discards unsaved edits and reloads SQLite prose
        await pilot.press("ctrl+g", "r")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmationDialog)
        await pilot.click("#confirm-button")
        await _settle(pilot, screen)
        assert screen.session_state.dirty is False
        assert editor.text == "Stored draft."
        assert local_service.get_scene(seeded["scene1"]["id"])["content_markdown"] == "Stored draft."


@pytest.mark.asyncio
async def test_create_project_and_scene_flush_dirty_edits_and_abort_on_flush_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_sample_novel(local_service, scene_text="Initial text")
    app = _WritingTestApp(scope)

    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)
        status_strip = screen.query_one("#writing-status-strip", Static)
        editor.focus()
        await pilot.pause()
        await pilot.press("!")
        await pilot.pause()
        assert screen.session_state.dirty is True
        unsaved_text = editor.text

        # Failing flush aborts creating/switching to a new scene
        orig_save = screen._controller.save_scene

        async def _failing_save(*args: Any, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("disk full")

        monkeypatch.setattr(screen._controller, "save_scene", _failing_save)
        await pilot.press("ctrl+g", "n", "s")
        await pilot.pause()
        assert isinstance(app.screen, WritingNameInputModal)
        app.screen.query_one("#writing-name-input", Input).value = "Scene Two"
        await pilot.click("#writing-name-confirm")
        await _settle(pilot, screen)

        assert screen.session_state.scene_id == seeded["scene1"]["id"]
        assert editor.text == unsaved_text
        assert screen.session_state.dirty is True
        assert "Save failed" in str(status_strip.render())
        structure = local_service.get_structure(seeded["project"]["id"])
        assert len(structure["manuscripts"][0]["chapters"][0]["scenes"]) == 1

        # Restore working save: creating a new project flushes scene 1 first
        monkeypatch.setattr(screen._controller, "save_scene", orig_save)
        await pilot.press("ctrl+g", "n", "p")
        await pilot.pause()
        assert isinstance(app.screen, WritingNameInputModal)
        app.screen.query_one("#writing-name-input", Input).value = "Second Novel"
        await pilot.click("#writing-name-confirm")
        await _settle(pilot, screen)

        persisted_s1 = local_service.get_scene(seeded["scene1"]["id"])
        assert persisted_s1 is not None
        assert persisted_s1["content_markdown"] == unsaved_text
        assert screen.session_state.project_id != seeded["project"]["id"]


@pytest.mark.asyncio
async def test_narrow_workbench_rail_toggles_reveal_and_focus_rails(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    _seed_sample_novel(local_service)
    app = _WritingTestApp(scope)

    async with app.run_test(size=(NARROW_WORKBENCH_WIDTH - 10, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        panel = screen.query_one("#writing-agent-panel", WritingAgentPanel)
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)

        await pilot.press("ctrl+b")
        await pilot.pause()
        assert screen.has_class("-writing-workbench")
        assert screen.has_class("-outline-hidden")
        assert screen.has_class("-agent-hidden")

        # ctrl+j at narrow width reveals the collapsed Agent rail and focuses composer/panel
        await pilot.press("ctrl+j")
        await pilot.pause()
        assert screen.session_state.explicit_rail_override is True
        assert not screen.has_class("-agent-hidden")
        assert app.focused is panel or (
            app.focused is not None and panel in app.focused.ancestors
        )

        # ctrl+j again when focused inside agent hides it and returns focus to editor
        await pilot.press("ctrl+j")
        await pilot.pause()
        assert screen.has_class("-agent-hidden")
        assert app.focused is editor

        # Leader o at narrow width reveals the collapsed Outline rail cleanly
        await pilot.press("ctrl+g", "o")
        await pilot.pause()
        assert screen.session_state.explicit_rail_override is True
        assert not screen.has_class("-outline-hidden")

        # Leader o again hides the Outline rail
        await pilot.press("ctrl+g", "o")
        await pilot.pause()
        assert screen.has_class("-outline-hidden")


@pytest.mark.asyncio
async def test_command_state_and_leader_popup_state_do_not_leak_across_focus_or_shortcuts(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    _seed_sample_novel(local_service)
    app = _WritingTestApp(scope)

    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        footer = screen.query_one(AppFooterStatus)
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)
        rail = screen.query_one("#writing-outline-rail", WritingOutlineRail)
        popup = screen.query_one("#writing-leader-popup", WritingLeaderPopup)

        await pilot.press("ctrl+b")
        await pilot.pause()
        editor.focus()
        await pilot.pause()

        # Enter Command state -> focusing outline/non-editor widget clears Command state
        await pilot.press("escape")
        await pilot.pause()
        assert screen.in_command_state is True
        assert "Space" in footer.shortcut_text

        rail.focus()
        await pilot.pause()
        assert screen.in_command_state is False
        assert "Space" not in footer.shortcut_text
        assert "Rename" in footer.shortcut_text

        # ctrl+b while Leader Popup is open closes popup and keeps Esc working
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert popup.is_open is True
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert popup.is_open is False
        await pilot.press("escape")
        await pilot.pause()
        assert screen.in_command_state is True
        await pilot.press("i")
        await pilot.pause()
        assert screen.in_command_state is False

        # ctrl+o while Leader Popup is open closes popup before pushing Quick Jump
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert popup.is_open is True
        await pilot.press("ctrl+o")
        await pilot.pause()
        assert isinstance(app.screen, WritingQuickJumpModal)
        assert popup.is_open is False
        await pilot.press("escape")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert screen.in_command_state is True


@pytest.mark.asyncio
async def test_status_notices_persist_after_workspace_reload_and_coexist_with_fidelity_warning(
    tmp_path: Path,
) -> None:
    server_scene = {
        "id": "srv-s1",
        "title": "Server Scene",
        "fidelity": "plain_text_fallback",
        "content_plain": "Converted server prose.",
        "version": 1,
    }
    local_service, scope = _build_scope(
        tmp_path, server_service=_MockServerWritingService(server_scene)
    )
    _seed_sample_novel(local_service, extra_scene=True)
    backend = _FakeAssistantBackend(chunks=("Sharper draft.",))
    app = _WritingTestApp(scope, assistant_backend=backend)

    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        status_strip = screen.query_one("#writing-status-strip", Static)
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)

        # Quick jump switches scene via ctrl+o while flushing dirty edit
        editor.focus()
        await pilot.pause()
        await pilot.press("!")
        await pilot.pause()
        await pilot.press("ctrl+o")
        await pilot.pause()
        assert isinstance(app.screen, WritingQuickJumpModal)
        app.screen.query_one("#writing-quick-jump-input", Input).value = "Scene 2"
        await pilot.pause()
        await pilot.click("#writing-quick-jump-open")
        await _settle(pilot, screen)
        assert screen.session_state.scene_title == "Scene 2"

        # Restore version notice persists after _load_workspace
        await pilot.press("ctrl+g", "v", "c")
        await _settle(pilot, screen)
        assert "Snapshot created" in str(status_strip.render())

        await pilot.press("ctrl+g", "v", "h")
        await _settle(pilot, screen)
        assert isinstance(app.screen, WritingVersionsModal)
        await pilot.click("#writing-versions-restore")
        await _settle(pilot, screen)
        assert "Restored v1" in str(status_strip.render())

        # Metadata update notice persists after _load_workspace
        await pilot.press("ctrl+b")
        await pilot.pause()
        rail = screen.query_one("#writing-outline-rail", WritingOutlineRail)
        rail.focus()
        await pilot.pause()
        await pilot.press("e")
        await _settle(pilot, screen)
        assert isinstance(app.screen, WritingMetadataModal)
        app.screen.query_one("#writing-metadata-title", Input).value = "Scene Two Renamed"
        await pilot.click("#writing-metadata-save")
        await _settle(pilot, screen)
        assert "Metadata saved" in str(status_strip.render())

        # Delete notice and trash restore notice persist after _load_workspace
        rail.focus()
        await pilot.pause()
        await pilot.press("d")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmationDialog)
        await pilot.click("#confirm-button")
        await _settle(pilot, screen)
        assert "Moved to trash" in str(status_strip.render())

        await pilot.press("ctrl+g", "t")
        await _settle(pilot, screen)
        assert isinstance(app.screen, WritingTrashModal)
        await pilot.click("#writing-trash-restore")
        await _settle(pilot, screen)
        assert "Restored from trash" in str(status_strip.render())

        # Switch to Server: Reply copied coexists with plain_text_fallback warning
        await pilot.press("ctrl+g", "s")
        await _settle(pilot, screen)
        panel = screen.query_one("#writing-agent-panel", WritingAgentPanel)
        panel.focus_composer()
        await pilot.pause()
        await pilot.press("p", "o", "l", "i", "s", "h", "enter")
        await _settle(pilot, screen)
        await pilot.click("#writing-agent-copy")
        await pilot.pause()
        strip_text = str(status_strip.render())
        assert "plain_text_fallback" in strip_text.lower()
        assert "Reply copied" in strip_text


@pytest.mark.asyncio
async def test_target_word_count_server_empty_state_gate_load_detail_error_and_none_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. None scope degrades gracefully on mount
    none_app = _WritingTestApp(None)
    async with none_app.run_test(size=(120, 30)) as pilot:
        screen = none_app.writing_screen
        await _settle(pilot, screen)
        strip_text = str(screen.query_one("#writing-status-strip", Static).render())
        assert "Writing service unavailable" in strip_text

    # 2. target_word_count renders in status strip & load_entity_detail failure degrades cleanly
    local_service, scope = _build_scope(tmp_path)
    proj = local_service.create_project(title="Goal Novel", target_word_count=2500)
    ms = local_service.create_manuscript(proj["id"], title="Book I")
    ch = local_service.create_chapter(proj["id"], title="Ch 1", manuscript_id=ms["id"])
    local_service.create_scene(ch["id"], title="S1", content_markdown="One two three")
    app = _WritingTestApp(scope)
    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        strip_text = str(screen.query_one("#writing-status-strip", Static).render())
        assert "3 / 2,500 w" in strip_text

        async def _broken_detail(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("corrupt scene payload")

        monkeypatch.setattr(screen._controller, "load_entity_detail", _broken_detail)
        await screen._load_workspace(target_project_id=proj["id"])
        await pilot.pause()
        assert "Scene load failed" in str(screen.query_one("#writing-status-strip", Static).render())
        assert screen.session_state.scene_id is None

    # 3. Server empty-state Create Scene button respects new_scene capability gate
    class _ChapterlessServerService:
        def list_projects(self, **_kwargs: Any) -> list[dict[str, Any]]:
            return [{"id": "srv-p1", "title": "Server Empty", "version": 1}]

        def get_structure(self, project_id: str) -> dict[str, Any]:
            return {
                "source": "server",
                "project_id": project_id,
                "manuscripts": [
                    {
                        "manuscript": {"id": "srv-m1", "title": "Book I", "version": 1},
                        "chapters": [],
                    }
                ],
                "unassigned_chapters": [],
            }

        def get_scene(self, scene_id: str) -> dict[str, Any]:
            raise AssertionError(f"unexpected get_scene({scene_id})")

    _, srv_scope = _build_scope(tmp_path / "srv", server_service=_ChapterlessServerService())
    srv_app = _WritingTestApp(srv_scope)
    async with srv_app.run_test(size=(130, 30)) as pilot:
        screen = srv_app.writing_screen
        await _settle(pilot, screen)
        await pilot.press("ctrl+g", "s")
        await _settle(pilot, screen)
        assert screen.session_state.source == "server"
        create_scene_btn = screen.query_one("#writing-empty-create-scene", Button)
        assert create_scene_btn.display is False


# --- Restored TASK-21125 / TASK-21105 lifecycle regression tests ---


@pytest.mark.asyncio
async def test_controller_runs_sync_service_calls_off_the_event_loop() -> None:
    from tldw_chatbook.UI.Writing_Modules.writing_controller import WritingController

    loop_thread = threading.current_thread().name
    observed: list[str] = []

    class _SyncScopeService:
        def list_projects(self, *, mode: str | None = None, **_kwargs: Any) -> list[dict[str, Any]]:
            del mode
            observed.append(threading.current_thread().name)
            return [{"id": "local-project", "title": "Novel"}]

        def get_project(
            self, project_id: str, *, mode: str | None = None, include_deleted: bool = False
        ) -> dict[str, Any]:
            del mode, include_deleted
            observed.append(threading.current_thread().name)
            return {"id": project_id, "title": "Novel", "version": 1}

        def update_project(
            self,
            project_id: str,
            *,
            expected_version: int | None = None,
            mode: str | None = None,
            **payload: Any,
        ) -> dict[str, Any]:
            del expected_version, mode
            observed.append(threading.current_thread().name)
            return {"id": project_id, **payload, "version": 2}

    controller = WritingController(_SyncScopeService())

    await controller.load_projects("local")
    await controller.load_entity_detail("local", "project", "local-project")
    await controller.save_metadata(
        "local", "project", "local-project", {"title": "Novel"}, expected_version=1
    )

    assert len(observed) == 3
    assert loop_thread not in observed


@pytest.mark.asyncio
async def test_controller_awaits_async_service_calls_without_a_thread_hop() -> None:
    from tldw_chatbook.UI.Writing_Modules.writing_controller import WritingController

    loop_thread = threading.current_thread().name
    observed: list[str] = []

    class _AsyncScopeService:
        async def list_projects(self, *, mode: str | None = None, **_kwargs: Any) -> list[Any]:
            del mode
            observed.append(threading.current_thread().name)
            return []

    controller = WritingController(_AsyncScopeService())

    await controller.load_projects("local")

    assert observed == [loop_thread]


@pytest.mark.asyncio
async def test_app_unmount_closes_the_local_writing_service_by_peeking_the_slot() -> None:
    """Shutdown releases held connections without constructing a service."""
    import inspect
    import types

    from tldw_chatbook.app import TldwCli

    unmount = inspect.getsource(TldwCli.on_unmount)
    assert "await self._close_local_writing_service()" in unmount, unmount

    closer = inspect.getsource(TldwCli._close_local_writing_service)
    assert 'getattr(self, "local_writing_service", None)' in closer, closer

    app = object.__new__(TldwCli)
    logged: list[str] = []
    app.loguru_logger = types.SimpleNamespace(error=logged.append)

    await app._close_local_writing_service()
    assert not hasattr(app, "local_writing_service")

    app.local_writing_service = None
    await app._close_local_writing_service()

    closed: list[str] = []
    app.local_writing_service = types.SimpleNamespace(
        close=lambda: closed.append(threading.current_thread().name)
    )
    await app._close_local_writing_service()
    assert closed and closed[0] != threading.current_thread().name, (
        "close() ran on the event loop thread"
    )
    assert logged == []

    def _boom() -> None:
        raise RuntimeError("close failed")

    app.local_writing_service = types.SimpleNamespace(close=_boom)
    await app._close_local_writing_service()
    assert len(logged) == 1
    assert "RuntimeError" in logged[0]
    assert "close failed" not in logged[0]


@pytest.mark.asyncio
async def test_unopenable_writing_database_degrades_to_a_status_message(
    tmp_path: Path,
) -> None:
    """A broken writing DB must not crash compose/mount (TASK-21105 caution)."""
    db_path = tmp_path / "writing.db"
    db_path.write_bytes(b"this is not a sqlite database" * 64)
    db_path.chmod(0o600)

    service = LocalWritingService(db_path)
    scope = WritingScopeService(local_service=service, server_service=None)
    standalone = WritingScreen(SimpleNamespace(writing_scope_service=scope))
    assert standalone.session_state.project_id is None

    app = _WritingTestApp(scope)
    try:
        async with app.run_test(size=(120, 30)) as pilot:
            screen = app.writing_screen
            await _settle(pilot, screen)
            strip_text = str(screen.query_one("#writing-status-strip", Static).render())
            assert "Load failed:" in strip_text

            # Still degrading cleanly (not latched into a crash) on the second attempt
            await screen._load_workspace(initial=False)
            await pilot.pause()
            assert "Load failed:" in str(
                screen.query_one("#writing-status-strip", Static).render()
            )
    finally:
        service.close()


@pytest.mark.asyncio
async def test_app_unmount_close_never_freezes_the_loop_or_breaks_an_autosave(
    tmp_path: Path,
) -> None:
    """MAJOR-3 regression: the settle wait must not run on the event loop."""
    import types

    from tldw_chatbook.app import TldwCli

    service = LocalWritingService(tmp_path / "writing.db")
    project = service.create_project(title="Novel")

    entered = threading.Event()
    release = threading.Event()
    failures: list[BaseException] = []

    def _park_then_write() -> None:
        try:
            with service._transaction() as conn:
                entered.set()
                assert release.wait(10)
                conn.execute(
                    "UPDATE writing_projects SET synopsis = 'in flight' WHERE id = ?",
                    (project["id"],),
                )
        except BaseException as exc:
            failures.append(exc)

    worker = threading.Thread(target=_park_then_write)
    worker.start()
    assert entered.wait(10), "the parked transaction never started"

    ticks = 0

    async def _ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.05)
            ticks += 1

    unhandled: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))

    app = object.__new__(TldwCli)
    app.loguru_logger = types.SimpleNamespace(error=lambda *_a, **_k: None)
    app.local_writing_service = service

    ticker = asyncio.create_task(_ticker())
    try:
        releaser = threading.Timer(0.3, release.set)
        releaser.start()
        started = time.perf_counter()
        await app._close_local_writing_service()
        waited = time.perf_counter() - started
        releaser.join(10)
        worker.join(10)
        await asyncio.sleep(0.05)
    finally:
        ticker.cancel()
        loop.set_exception_handler(previous_handler)

    assert not failures, f"the in-flight operation was broken by close(): {failures}"
    assert waited >= 0.25, "close() did not wait for the in-flight operation"
    assert ticks >= 3, f"the event loop was frozen during close() ({ticks} ticks)"
    assert not unhandled, f"an exception escaped to the loop: {unhandled}"
    assert service.get_project(project["id"])["synopsis"] == "in flight"
    service.close()


@pytest.mark.asyncio
async def test_close_leaves_a_wedged_operations_connection_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A settle timeout must not hand a live operation a closed database."""
    from tldw_chatbook.Writing_Interop import local_writing_service

    monkeypatch.setattr(local_writing_service, "_LIFECYCLE_SETTLE_TIMEOUT", 0.2)

    service = LocalWritingService(tmp_path / "writing.db")
    project = service.create_project(title="Novel")

    entered = threading.Event()
    release = threading.Event()
    failures: list[BaseException] = []

    def _wedged() -> None:
        try:
            with service._transaction() as conn:
                entered.set()
                assert release.wait(10)
                conn.execute(
                    "UPDATE writing_projects SET synopsis = 'survived' WHERE id = ?",
                    (project["id"],),
                )
        except BaseException as exc:
            failures.append(exc)

    worker = threading.Thread(target=_wedged)
    worker.start()
    assert entered.wait(10)

    await asyncio.to_thread(service.close)
    release.set()
    worker.join(10)

    assert not failures, f"the wedged operation hit a closed connection: {failures}"
    assert service.get_project(project["id"])["synopsis"] == "survived"
    service.close()


# --- Final Whole-Branch Review Regression Tests ---


@pytest.mark.asyncio
async def test_dirty_prose_flushed_across_all_workspace_mutations_and_ancestor_delete_clears_scene(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Critical #1: dirty prose is never silently clobbered by workspace-reloading mutations."""
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_sample_novel(local_service, scene_text="Base", extra_scene=True)
    proj_id = seeded["project"]["id"]
    ms_id = seeded["manuscript"]["id"]
    ch_id = seeded["chapter"]["id"]
    sc1_id = seeded["scene1"]["id"]
    sc2_id = seeded["scene2"]["id"]
    # Also create a trash entry ahead of time for restore-from-trash verification
    deleted_sc = local_service.create_scene(
        ch_id, title="Trash Scene", content_markdown="Old deleted prose"
    )
    local_service.delete_scene(deleted_sc["id"], expected_version=deleted_sc["version"])

    app = _WritingTestApp(scope)
    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)
        rail = screen.query_one("#writing-outline-rail", WritingOutlineRail)

        def _append_dirty(suffix: str) -> str:
            editor.cursor_location = (0, len(editor.text))
            editor.insert(suffix)
            return editor.text

        editor.focus()
        await pilot.pause()

        # 1. Creating a manuscript flushes dirty prose first
        expected_text = _append_dirty(" +ms")
        await pilot.pause()
        assert screen.session_state.dirty is True
        await screen._execute_create_entity(
            "manuscript",
            parent_context={"kind": "project", "id": proj_id},
            title="Book II",
            restore_focus="editor",
        )
        await _settle(pilot, screen)
        assert editor.text == expected_text
        assert local_service.get_scene(sc1_id)["content_markdown"] == expected_text

        # 2. Creating a chapter flushes dirty prose first
        expected_text = _append_dirty(" +ch")
        await pilot.pause()
        assert screen.session_state.dirty is True
        await screen._execute_create_entity(
            "chapter",
            parent_context={"kind": "manuscript", "id": ms_id, "project_id": proj_id},
            title="Chapter 2",
            restore_focus="editor",
        )
        await _settle(pilot, screen)
        assert editor.text == expected_text
        assert local_service.get_scene(sc1_id)["content_markdown"] == expected_text

        # 3. Editing active scene metadata flushes dirty prose without version conflict
        expected_text = _append_dirty(" +meta")
        await pilot.pause()
        assert screen.session_state.dirty is True
        sc1_node = rail.find_node("scene", sc1_id)
        assert sc1_node is not None and sc1_node.data is not None
        await screen._save_metadata_update(
            "local",
            "scene",
            sc1_id,
            sc1_node.data.get("version"),
            {"title": "Scene 1 Renamed"},
        )
        await _settle(pilot, screen)
        reloaded_sc1 = local_service.get_scene(sc1_id)
        assert reloaded_sc1 is not None
        assert reloaded_sc1["title"] == "Scene 1 Renamed"
        assert reloaded_sc1["content_markdown"] == expected_text
        assert editor.text == expected_text

        # 4. Reordering siblings (including active dirty scene) flushes prose cleanly
        expected_text = _append_dirty(" +reorder")
        await pilot.pause()
        assert screen.session_state.dirty is True
        sc1_node = rail.find_node("scene", sc1_id)
        assert sc1_node is not None and sc1_node.data is not None
        await screen._execute_reorder(dict(sc1_node.data), +1)
        await _settle(pilot, screen)
        assert editor.text == expected_text
        assert local_service.get_scene(sc1_id)["content_markdown"] == expected_text
        reordered = local_service.get_structure(proj_id)["manuscripts"][0]["chapters"][0]["scenes"]
        assert [s["id"] for s in reordered] == [sc2_id, sc1_id]

        # 5. Restoring a trash entry flushes dirty prose first
        expected_text = _append_dirty(" +trash")
        await pilot.pause()
        assert screen.session_state.dirty is True
        trash_entries = local_service.list_trash(entity_type="scene")
        target_trash = next(item for item in trash_entries if item["id"] == deleted_sc["id"])
        await screen._restore_trash_entry(target_trash)
        await _settle(pilot, screen)
        assert editor.text == expected_text
        assert local_service.get_scene(sc1_id)["content_markdown"] == expected_text

        # 6. Deleting a sibling scene flushes dirty prose first
        expected_text = _append_dirty(" +delsib")
        await pilot.pause()
        assert screen.session_state.dirty is True
        sc2_node = rail.find_node("scene", sc2_id)
        assert sc2_node is not None and sc2_node.data is not None
        await screen._execute_delete_entity(dict(sc2_node.data))
        await _settle(pilot, screen)
        assert editor.text == expected_text
        assert local_service.get_scene(sc1_id)["content_markdown"] == expected_text

        # 7. Flush failure aborts workspace-reloading mutation without clobbering dirty edits
        unsaved_abort = _append_dirty(" +abort")
        await pilot.pause()
        orig_save = screen._controller.save_scene

        async def _failing_save(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("disk full")

        monkeypatch.setattr(screen._controller, "save_scene", _failing_save)
        await screen._execute_create_entity(
            "chapter",
            parent_context={"kind": "manuscript", "id": ms_id, "project_id": proj_id},
            title="Aborted Chapter",
            restore_focus="editor",
        )
        await _settle(pilot, screen)
        assert editor.text == unsaved_abort
        assert screen.session_state.dirty is True
        monkeypatch.setattr(screen._controller, "save_scene", orig_save)

        # Flush cleanly via ctrl+s before testing ancestor chapter deletion
        await pilot.press("ctrl+s")
        await _settle(pilot, screen)
        assert screen.session_state.dirty is False

        # 8. Deleting the active scene's ancestor chapter clears scene_id cleanly
        ch_node = rail.find_node("chapter", ch_id)
        assert ch_node is not None and ch_node.data is not None
        await screen._execute_delete_entity(dict(ch_node.data))
        await _settle(pilot, screen)
        assert screen.session_state.scene_id is None
        assert editor.text == ""

        # 9. Deleting an ancestor manuscript containing the active direct scene clears scene_id
        structure_now = local_service.get_structure(proj_id)
        ms2_dict = next(
            entry.get("manuscript", entry)
            for entry in structure_now["manuscripts"]
            if entry.get("manuscript", entry)["title"] == "Book II"
        )
        direct_sc = local_service.create_scene(
            None,
            manuscript_id=ms2_dict["id"],
            title="Direct In Book II",
            content_markdown="Direct manuscript prose",
        )
        await screen._load_workspace(target_project_id=proj_id, target_scene_id=direct_sc["id"])
        await _settle(pilot, screen)
        assert screen.session_state.scene_id == direct_sc["id"]
        ms2_node = rail.find_node("manuscript", ms2_dict["id"])
        assert ms2_node is not None and ms2_node.data is not None
        await screen._execute_delete_entity(dict(ms2_node.data))
        await _settle(pilot, screen)
        assert screen.session_state.scene_id is None
        assert editor.text == ""


@pytest.mark.asyncio
async def test_autosave_cancelled_during_dirty_reload_dialog_and_rearmed_on_cancel(
    tmp_path: Path,
) -> None:
    """Important #1: autosave must not overwrite storage while reload confirmation is open."""
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_sample_novel(local_service, scene_text="Original stored text.")
    sc1_id = seeded["scene1"]["id"]

    app = _WritingTestApp(scope)
    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        screen._autosave_delay_seconds = 0.5
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)

        editor.focus()
        await pilot.pause()
        editor.insert("New ")
        await pilot.pause()
        assert screen.session_state.dirty is True
        assert screen._autosave_timer is not None

        # Open dirty reload confirmation dialog; autosave timer must be cancelled
        await pilot.press("ctrl+g", "r")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmationDialog)
        assert screen._autosave_timer is None

        # Wait longer than _autosave_delay_seconds while dialog stays open
        await asyncio.sleep(0.65)
        await pilot.pause()
        assert isinstance(app.screen, ConfirmationDialog)
        assert local_service.get_scene(sc1_id)["content_markdown"] == "Original stored text."

        # Cancelling the dialog re-arms autosave and later persists the dirty prose
        await pilot.click("#cancel-button")
        await pilot.pause()
        assert screen.session_state.dirty is True
        assert screen._autosave_timer is not None

        await asyncio.sleep(0.65)
        await _settle(pilot, screen)
        assert screen.session_state.dirty is False
        assert "New " in local_service.get_scene(sc1_id)["content_markdown"]


@pytest.mark.asyncio
async def test_post_flush_edit_race_keeps_dirty_and_unsaved_until_resaved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Important #2: edits arriving after the flushed snapshot keep dirty=True / unsaved."""
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_sample_novel(local_service, scene_text="Start")
    sc1_id = seeded["scene1"]["id"]

    app = _WritingTestApp(scope)
    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        screen._autosave_delay_seconds = 5.0
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)

        editor.focus()
        await pilot.pause()
        editor.cursor_location = (0, len(editor.text))
        editor.insert(" v1")
        await pilot.pause()
        assert screen.session_state.dirty is True

        orig_flush = screen._saver.flush

        async def _racing_flush(
            source: str,
            scene_id: str,
            content_provider: Any,
            *,
            expected_version: int | None = None,
        ) -> dict[str, Any] | None:
            saved = await orig_flush(
                source,
                scene_id,
                content_provider,
                expected_version=expected_version,
            )
            # Simulate a newer edit landing right after the saver finished snapshot v1
            editor.insert(" +race")
            screen.on_writing_prose_editor_prose_edited(
                WritingProseEditor.ProseEdited(
                    text=editor.text,
                    word_count=screen._count_words(editor.text),
                )
            )
            return saved

        monkeypatch.setattr(screen._saver, "flush", _racing_flush)
        result = await screen._flush_current_scene()
        await pilot.pause()

        assert result is False
        assert screen.session_state.dirty is True
        assert screen.session_state.save_status == "unsaved"
        assert screen._autosave_timer is not None
        assert local_service.get_scene(sc1_id)["content_markdown"] == "Start v1"

        # Subsequent normal flush persists the newer edit and marks saved
        monkeypatch.setattr(screen._saver, "flush", orig_flush)
        assert await screen._flush_current_scene() is True
        await pilot.pause()
        assert screen.session_state.dirty is False
        assert screen.session_state.save_status == "saved"
        assert local_service.get_scene(sc1_id)["content_markdown"] == "Start v1 +race"


@pytest.mark.asyncio
async def test_scene_switch_and_concurrent_submit_cancel_assistant_stream_cleanly(
    tmp_path: Path,
) -> None:
    """Important #3: scene switches and concurrent submits cancel stale streams cleanly."""
    local_service, scope = _build_scope(tmp_path)
    seeded = _seed_sample_novel(
        local_service,
        scene_text="Scene 1 prose.",
        extra_scene=True,
    )
    sc1_id = seeded["scene1"]["id"]
    sc2_id = seeded["scene2"]["id"]

    class _ControllableAssistantBackend(_FakeAssistantBackend):
        def __init__(self) -> None:
            super().__init__(chunks=())
            self.first_started = asyncio.Event()
            self.release_first = asyncio.Event()
            self.second_started = asyncio.Event()
            self.release_second = asyncio.Event()
            self.third_started = asyncio.Event()
            self.release_third = asyncio.Event()
            self.fourth_started = asyncio.Event()
            self.release_fourth = asyncio.Event()
            self.call_count = 0

        async def stream_reply(
            self, request: WritingAssistantRequest
        ) -> AsyncIterator[str]:
            self.requests.append(request)
            self.call_count += 1
            call_num = self.call_count
            if call_num == 1:
                yield "S1-chunk1 "
                self.first_started.set()
                await self.release_first.wait()
                yield "S1-leaked"
            elif call_num == 2:
                yield "P2-chunk1 "
                self.second_started.set()
                await self.release_second.wait()
                yield "P2-leaked"
            elif call_num == 3:
                yield "Final-part1 "
                self.third_started.set()
                await self.release_third.wait()
                yield "Final-part2"
            else:
                yield "Clear-chunk1 "
                self.fourth_started.set()
                await self.release_fourth.wait()
                yield "Clear-leaked"

    backend = _ControllableAssistantBackend()
    app = _WritingTestApp(scope, assistant_backend=backend)
    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        panel = screen.query_one("#writing-agent-panel", WritingAgentPanel)

        await pilot.press("ctrl+j")
        await pilot.pause()
        composer = panel.query_one("#writing-agent-composer", Input)

        # 1. Start stream on Scene 1, switch to Scene 2 mid-stream
        composer.value = "First scene prompt"
        await pilot.press("enter")
        await asyncio.wait_for(backend.first_started.wait(), timeout=2.0)
        await pilot.pause()

        await screen._switch_to_scene(sc2_id)
        backend.release_first.set()
        await _settle(pilot, screen)

        assert screen.session_state.scene_id == sc2_id
        assert backend.cancelled >= 1
        assert screen._assistant.get_thread("local", sc1_id) == []
        assert screen._assistant.get_thread("local", sc2_id) == []
        assert panel._turns == []
        assert panel._streaming is False
        assert panel._stream_chunks == []
        assert "S1-leaked" not in str(
            panel.query_one("#writing-agent-transcript-body", Static).render()
        )

        # 2. On Scene 2, submit Prompt A, then submit Prompt B mid-stream
        panel.focus_composer()
        await pilot.pause()
        composer.value = "Cancelled prompt A"
        await pilot.press("enter")
        await asyncio.wait_for(backend.second_started.wait(), timeout=2.0)
        await pilot.pause()

        composer.value = "Active prompt B"
        await pilot.press("enter")
        await asyncio.wait_for(backend.third_started.wait(), timeout=2.0)
        backend.release_second.set()
        backend.release_third.set()
        await _settle(pilot, screen)

        thread = screen._assistant.get_thread("local", sc2_id)
        assert [(t.role, t.content) for t in thread] == [
            ("user", "Active prompt B"),
            ("assistant", "Final-part1 Final-part2"),
        ]
        assert [(t.role, t.content) for t in panel._turns] == [
            ("user", "Active prompt B"),
            ("assistant", "Final-part1 Final-part2"),
        ]
        assert panel._streaming is False
        assert panel._stream_chunks == []
        rendered_transcript = str(
            panel.query_one("#writing-agent-transcript-body", Static).render()
        )
        assert "Cancelled prompt A" not in rendered_transcript
        assert "P2-chunk1" not in rendered_transcript
        assert "Active prompt B" in rendered_transcript
        assert "Final-part1 Final-part2" in rendered_transcript

        # 3. Clicking Clear mid-stream cancels active stream and leaves no stale chunks
        panel.focus_composer()
        await pilot.pause()
        composer.value = "Clear me mid-stream"
        await pilot.press("enter")
        await asyncio.wait_for(backend.fourth_started.wait(), timeout=2.0)
        await pilot.pause()

        await pilot.click("#writing-agent-clear")
        backend.release_fourth.set()
        await _settle(pilot, screen)

        assert screen._assistant.get_thread("local", sc2_id) == []
        assert panel._turns == []
        assert panel._streaming is False
        assert panel._stream_chunks == []
        assert "Clear-leaked" not in str(
            panel.query_one("#writing-agent-transcript-body", Static).render()
        )


@pytest.mark.asyncio
async def test_switching_to_direct_manuscript_scene_clears_active_chapter_id(
    tmp_path: Path,
) -> None:
    """Important #4: direct-manuscript scenes must clear stale _active_chapter_id."""
    local_service, scope = _build_scope(tmp_path)
    proj = local_service.create_project(title="Mixed Novel")
    ms1 = local_service.create_manuscript(proj["id"], title="Book I")
    ch1 = local_service.create_chapter(
        proj["id"],
        title="Chapter 1",
        manuscript_id=ms1["id"],
        synopsis="Secret chapter synopsis",
    )
    sc_ch = local_service.create_scene(
        ch1["id"],
        title="Chaptered Scene",
        content_markdown="Inside chapter one.",
    )
    ms2 = local_service.create_manuscript(proj["id"], title="Book II")
    sc_direct = local_service.create_scene(
        None,
        manuscript_id=ms2["id"],
        title="Prologue Direct",
        content_markdown="Directly under manuscript two.",
    )
    ch_unassigned = local_service.create_chapter(
        proj["id"],
        title="Orphan Chapter",
        manuscript_id=None,
        synopsis="Orphan synopsis",
    )
    sc_unassigned = local_service.create_scene(
        ch_unassigned["id"],
        title="Orphan Scene",
        content_markdown="In unassigned chapter.",
    )

    backend = _FakeAssistantBackend(chunks=("Noted.",))
    app = _WritingTestApp(scope, assistant_backend=backend)
    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        assert screen.session_state.scene_id == sc_ch["id"]
        assert screen._active_chapter_id == ch1["id"]
        assert screen._active_manuscript_id == ms1["id"]

        # Switch to direct-manuscript scene in Book II
        await screen._switch_to_scene(sc_direct["id"])
        await _settle(pilot, screen)

        assert screen.session_state.scene_id == sc_direct["id"]
        assert screen._active_manuscript_id == ms2["id"]
        assert screen._active_chapter_id is None
        assert screen.session_state.chapter_title == ""

        # Assistant context must not inherit Chapter 1's title or synopsis
        ctx = screen._build_assistant_context()
        assert ctx.chapter_title is None
        assert ctx.chapter_synopsis is None

        # Creating a new scene from Leader must attach to Book II, not Chapter 1
        await pilot.press("ctrl+g", "n", "s")
        await pilot.pause()
        assert isinstance(app.screen, WritingNameInputModal)
        app.screen.query_one("#writing-name-input", Input).value = "Direct Followup"
        await pilot.click("#writing-name-confirm")
        await _settle(pilot, screen)

        new_scene = local_service.get_scene(screen.session_state.scene_id)
        assert new_scene is not None
        assert new_scene["manuscript_id"] == ms2["id"]
        assert new_scene["chapter_id"] is None

        # Switch to unassigned-chapter scene -> _active_manuscript_id must clear
        await screen._switch_to_scene(sc_unassigned["id"])
        await _settle(pilot, screen)
        assert screen.session_state.scene_id == sc_unassigned["id"]
        assert screen._active_manuscript_id is None
        assert screen._active_chapter_id == ch_unassigned["id"]
        assert screen.session_state.chapter_title == "Orphan Chapter"


@pytest.mark.asyncio
async def test_trashing_active_dirty_scene_flushes_edits_before_delete(
    tmp_path: Path,
) -> None:
    local_service, scope = _build_scope(tmp_path)
    proj = local_service.create_project(title="Trash Flush Novel")
    ms = local_service.create_manuscript(proj["id"], title="Book I")
    ch = local_service.create_chapter(proj["id"], title="Ch 1", manuscript_id=ms["id"])
    sc = local_service.create_scene(
        ch["id"],
        title="Scene 1",
        content_markdown="Original saved prose.",
    )

    app = _WritingTestApp(scope, assistant_backend=_FakeAssistantBackend(chunks=("ok",)))
    async with app.run_test(size=(130, 30)) as pilot:
        screen = app.writing_screen
        await _settle(pilot, screen)
        assert screen.session_state.scene_id == sc["id"]

        # Edit scene without waiting for autosave debounce
        editor = screen.query_one("#writing-prose-editor", WritingProseEditor)
        editor.text = "Unsaved edits that must survive trash restore."
        await pilot.pause()
        assert screen.session_state.dirty is True

        await screen._execute_delete_entity(
            {
                "kind": "scene",
                "id": sc["id"],
                "source": "local",
                "version": sc["version"],
            }
        )
        await _settle(pilot, screen)

        # Restore from trash and confirm the flushed edits were preserved
        local_service.restore_trash("scene", sc["id"])
        restored = local_service.get_scene(sc["id"])
        assert restored is not None
        assert restored["content_markdown"] == "Unsaved edits that must survive trash restore."


@pytest.mark.asyncio
async def test_single_flight_saver_isolates_same_scene_id_across_sources() -> None:
    import asyncio
    from tldw_chatbook.UI.Writing_Modules.writing_controller import SingleFlightSceneSaver

    gate = asyncio.Event()
    calls: list[tuple[str, str, str]] = []

    class _StubController:
        async def save_scene(self, source, scene_id, content, *, expected_version=None):
            calls.append((source, scene_id, content))
            if source == "local":
                await gate.wait()
            return {"id": scene_id, "version": (expected_version or 0) + 1}

    saver = SingleFlightSceneSaver(_StubController())  # type: ignore[arg-type]
    local_task = asyncio.create_task(
        saver.flush("local", "shared-id", lambda: "local prose", expected_version=1)
    )
    await asyncio.sleep(0)
    server_task = asyncio.create_task(
        saver.flush("server", "shared-id", lambda: "server prose", expected_version=1)
    )
    await asyncio.sleep(0)
    gate.set()
    await asyncio.gather(local_task, server_task)
    assert calls == [
        ("local", "shared-id", "local prose"),
        ("server", "shared-id", "server prose"),
    ]
