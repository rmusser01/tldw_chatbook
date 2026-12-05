from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

import pytest
from textual.binding import Binding
from textual.command import DiscoveryHit, Hit
from textual.widgets import Button, Input, OptionList, Static, TextArea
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
        scope: WritingScopeService,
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
        await pilot.pause()
        screen = app.writing_screen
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
        await pilot.pause()
        screen = app.writing_screen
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
        await pilot.pause()
        screen = app.writing_screen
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
