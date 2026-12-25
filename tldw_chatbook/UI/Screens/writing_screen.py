"""Writing destination screen with two-mode Quiet/Workbench harness."""

from __future__ import annotations

import asyncio
import functools
from typing import TYPE_CHECKING, Any, Mapping

from loguru import logger
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.command import DiscoveryHit, Hit, Hits, Provider
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.events import Resize
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, Input, Static

from tldw_chatbook.UI.Navigation.base_app_screen import BaseAppScreen
from tldw_chatbook.Widgets.confirmation_dialog import (
    ConfirmationDialog,
    await_quit_prompt,
)

if TYPE_CHECKING:
    from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
        GatewayWritingAssistantBackend,
        WritingAssistantBackend,
    )
    from tldw_chatbook.Widgets.Writing.writing_agent_panel import WritingAgentPanel
    from tldw_chatbook.Widgets.Writing.writing_leader_popup import WritingLeaderPopup
    from tldw_chatbook.Widgets.Writing.writing_outline_rail import WritingOutlineRail
    from tldw_chatbook.Widgets.Writing.writing_prose_editor import WritingProseEditor
    from tldw_chatbook.app import TldwCli


_AUTOSAVE_DEBOUNCE_SECONDS: float = 1.5


class WritingCommandProvider(Provider):
    """Command-palette provider exposing Writing actions while Writing is active."""

    def _writing_screen(self) -> "WritingScreen | None":
        screen = self.screen
        return screen if isinstance(screen, WritingScreen) else None

    async def discover(self) -> Hits:
        """Yield available Writing actions when opened from WritingScreen."""
        screen = self._writing_screen()
        if screen is None:
            return
        from tldw_chatbook.UI.Writing_Modules.writing_screen_helpers import (
            build_writing_commands,
        )

        for label, callback, help_text in build_writing_commands(screen):
            yield DiscoveryHit(label, callback, help=help_text)

    async def search(self, query: str) -> Hits:
        """Yield Writing commands matching the palette search query."""
        screen = self._writing_screen()
        if screen is None:
            return
        from tldw_chatbook.UI.Writing_Modules.writing_screen_helpers import (
            build_writing_commands,
        )

        matcher = self.matcher(query)
        for label, callback, help_text in build_writing_commands(screen):
            score = matcher.match(label)
            if score > 0:
                yield Hit(score, matcher.highlight(label), callback, help=help_text)


def _owner_writing_scope_service(owner: Any) -> Any:
    if owner is None:
        return None
    try:
        return owner.writing_scope_service
    except AttributeError:
        return None


def _owner_app_config(owner: Any) -> Any:
    if owner is None:
        return {}
    try:
        return owner.app_config or {}
    except AttributeError:
        return {}


def _owner_copy_to_clipboard(owner: Any) -> Any:
    if owner is None:
        return None
    try:
        fn = owner.copy_to_clipboard
    except AttributeError:
        return None
    return fn if callable(fn) else None


def _owner_open_chat_with_handoff(owner: Any) -> Any:
    if owner is None:
        return None
    try:
        fn = owner.open_chat_with_handoff
    except AttributeError:
        return None
    return fn if callable(fn) else None


def _owner_writing_helper_runtime(owner: Any) -> Any:
    if owner is None:
        return None
    try:
        return owner._writing_helper_runtime
    except AttributeError:
        return None


class WritingScreen(BaseAppScreen):
    """Top-level Writing destination hosting Quiet/Workbench prose editing."""

    COMMANDS = BaseAppScreen.COMMANDS | {WritingCommandProvider}

    BINDINGS = [
        Binding("ctrl+b", "toggle_workbench", "Workbench", show=False),
        Binding("ctrl+g", "open_leader", "Leader", show=False),
        Binding("ctrl+j", "toggle_agent", "Agent", show=False),
        Binding("ctrl+o", "open_quick_jump", "Switch", show=False),
        Binding("escape", "escape_ladder", "Command/Back", show=False),
        Binding("space", "command_open_leader", "Leader", show=False),
        Binding("enter", "command_return_to_editor", "Editor", show=False),
        Binding("i", "command_return_to_editor", "Editor", show=False),
    ]

    def __init__(
        self,
        app_instance: "TldwCli",
        *,
        writing_scope_service: Any | None = None,
        assistant_backend: "WritingAssistantBackend | None" = None,
        helper_runtime: Any | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(app_instance, "writing", **kwargs)
        from tldw_chatbook.UI.Writing_Modules import writing_screen_helpers as _h
        from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
            GatewayWritingAssistantBackend,
            WritingAssistantController,
        )
        from tldw_chatbook.UI.Writing_Modules.writing_controller import (
            SingleFlightSceneSaver,
            WritingController,
        )
        from tldw_chatbook.UI.Writing_Modules.writing_session_state import (
            NARROW_WORKBENCH_WIDTH,
            WritingSessionState,
            count_words,
        )

        self._h = _h
        resolved_scope = (
            writing_scope_service
            if writing_scope_service is not None
            else _owner_writing_scope_service(app_instance)
        )
        self._scope_service = resolved_scope
        self._controller = WritingController(resolved_scope)
        self._saver = SingleFlightSceneSaver(self._controller)
        self.session_state = WritingSessionState()
        self._narrow_width = NARROW_WORKBENCH_WIDTH
        self._count_words = count_words

        if assistant_backend is None:
            self._owned_gateway_backend: "GatewayWritingAssistantBackend | None" = (
                GatewayWritingAssistantBackend(
                    config_provider=lambda: _owner_app_config(self.app_instance)
                )
            )
            backend: "WritingAssistantBackend" = self._owned_gateway_backend
        else:
            self._owned_gateway_backend = None
            backend = assistant_backend
        self._assistant = WritingAssistantController(backend)

        self._autosave_delay_seconds: float = _AUTOSAVE_DEBOUNCE_SECONDS
        self._autosave_timer: Timer | None = None
        self._load_seq: int = 0
        self._edit_seq: int = 0
        self._in_flight_captured_edit_seq: int = 0
        self._last_persisted_edit_seq: int = 0
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._agent_stream_seq: int = 0
        self._agent_stream_active: bool = False
        self._initial_load_done: bool = False
        self._has_explicit_mode: bool = False
        self._command_state: bool = False
        self._projects: list[dict[str, Any]] = []
        self._structure: dict[str, Any] = {}
        self._active_manuscript_id: str | None = None
        self._active_chapter_id: str | None = None
        self._status_notice: str | None = None
        self._helper_runtime: Any | None = helper_runtime
        self._subscribed_helper_runtime: Any | None = None
        self._helper_counts: Any | None = None
        self._helper_jobs: list[dict[str, Any]] = []
        self._helper_target_labels: dict[str, str] = {}
        self._helper_duplicate_warnings: dict[str, str] = {}
        self._helper_save_disabled_reasons: dict[str, str] = {}
        self._helper_research_sources: tuple[Any, ...] = ("project", "library", "web")
        self._helper_refresh_seq: int = 0

    @property
    def in_command_state(self) -> bool:
        """Whether the screen is currently in announced Command state."""
        return self._command_state

    def compose_content(self) -> ComposeResult:
        """Compose the three-column Writing workspace directly inside BaseAppScreen."""
        from tldw_chatbook.Widgets.Writing.writing_agent_panel import WritingAgentPanel
        from tldw_chatbook.Widgets.Writing.writing_leader_popup import WritingLeaderPopup
        from tldw_chatbook.Widgets.Writing.writing_outline_rail import WritingOutlineRail
        from tldw_chatbook.Widgets.Writing.writing_prose_editor import WritingProseEditor

        with Horizontal(id="writing-root"):
            yield WritingOutlineRail(id="writing-outline-rail")
            with Vertical(id="writing-editor-column"):
                with Vertical(
                    id="writing-editor-shell",
                    classes="-measure-focused -writing-no-scene",
                ):
                    yield Static("", id="writing-scene-title", markup=False)
                    with Vertical(id="writing-empty-state"):
                        yield Static(
                            "No scene open. Create a project or scene to begin writing.",
                            id="writing-empty-message",
                            markup=False,
                        )
                        with Horizontal(id="writing-empty-actions"):
                            yield Button(
                                "Create Project",
                                id="writing-empty-create-project",
                                variant="primary",
                            )
                            yield Button(
                                "Create Scene",
                                id="writing-empty-create-scene",
                                variant="default",
                            )
                    yield WritingProseEditor(id="writing-prose-editor")
            yield WritingAgentPanel(id="writing-agent-panel")
        yield WritingLeaderPopup(id="writing-leader-popup")
        yield Static("", id="writing-status-strip", markup=False)

    def on_mount(self) -> None:
        """Apply initial visual classes, provider banner, and load Writing data."""
        self._ensure_scope_service()
        runtime = self._ensure_helper_runtime()
        if runtime is not None:
            self._subscribe_helper_runtime(runtime)
        self._apply_session_classes()
        self._sync_agent_panel_provider()
        self._refresh_footer_and_status()
        self.run_worker(
            self._load_workspace(initial=True),
            exclusive=True,
            group="writing-load",
            exit_on_error=False,
        )
        if runtime is not None:
            self.run_worker(
                self._init_and_refresh_helpers(),
                exclusive=True,
                group="writing-helper-init",
                exit_on_error=False,
            )

    def on_unmount(self) -> None:
        """Cancel screen-local timers/streams and unsubscribe helper UI listener."""
        if self._subscribed_helper_runtime is not None:
            try:
                self._subscribed_helper_runtime.unsubscribe(
                    self._on_helper_runtime_event
                )
            except Exception:
                pass
            self._subscribed_helper_runtime = None
        self._cancel_autosave_timer()
        self._cancel_active_assistant_stream()
        if self._owned_gateway_backend is not None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            task = loop.create_task(self._owned_gateway_backend.aclose())
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    def _ensure_scope_service(self) -> None:
        if self._scope_service is not None:
            return
        scope = _owner_writing_scope_service(self.app_instance)
        if scope is None:
            try:
                scope = _owner_writing_scope_service(self.app)
            except Exception:
                scope = None
        if scope is not None:
            from tldw_chatbook.UI.Writing_Modules.writing_controller import (
                SingleFlightSceneSaver,
                WritingController,
            )

            self._scope_service = scope
            self._controller = WritingController(scope)
            self._saver = SingleFlightSceneSaver(self._controller)

    # --- Widget lookup helpers ---

    def _outline_widget(self) -> "WritingOutlineRail":
        return self.query_one("#writing-outline-rail")  # type: ignore[return-value]

    def _editor_shell(self) -> Vertical:
        return self.query_one("#writing-editor-shell", Vertical)

    def _editor_widget(self) -> "WritingProseEditor":
        return self.query_one("#writing-prose-editor")  # type: ignore[return-value]

    def _agent_widget(self) -> "WritingAgentPanel":
        return self.query_one("#writing-agent-panel")  # type: ignore[return-value]

    def _leader_widget(self) -> "WritingLeaderPopup":
        return self.query_one("#writing-leader-popup")  # type: ignore[return-value]

    def _status_widget(self) -> Static:
        return self.query_one("#writing-status-strip", Static)

    def _title_widget(self) -> Static:
        return self.query_one("#writing-scene-title", Static)

    def _is_leader_open(self) -> bool:
        try:
            return bool(self._leader_widget().is_open)
        except NoMatches:
            return False

    # --- State & CSS class application ---

    def save_state(self) -> dict[str, Any]:
        """Serialize Writing session state for navigation/session restore."""
        return self.session_state.to_dict()

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore previously saved Writing session state."""
        if not isinstance(state, Mapping):
            return
        had_mode = "mode" in state
        self.session_state.restore_from_dict(state)
        if had_mode:
            self._has_explicit_mode = True
        if self.is_mounted:
            self._apply_session_classes()
            self._refresh_footer_and_status()

    def handle_focus_toggle(self) -> bool:
        """Handle ``ctrl+shift+f`` locally by toggling Quiet ↔ Workbench (ADR-376)."""
        self._toggle_workbench_mode()
        return True

    def _apply_session_classes(self) -> None:
        if not self.is_mounted:
            return
        is_quiet = self.session_state.mode == "quiet"
        self.set_class(is_quiet, "-writing-quiet")
        self.set_class(not is_quiet, "-writing-workbench")

        outline_visible, agent_visible = self.session_state.effective_rails(
            self.size.width if self.size.width > 0 else 120
        )
        self.set_class(not outline_visible, "-outline-hidden")
        self.set_class(not agent_visible, "-agent-hidden")

        try:
            shell = self._editor_shell()
        except NoMatches:
            return
        for measure_key, css_cls in self._h.MEASURE_CLASSES.items():
            shell.set_class(self.session_state.prose_measure == measure_key, css_cls)
        shell.set_class(self.session_state.scene_id is None, "-writing-no-scene")

    def _is_outline_visible(self) -> bool:
        width = self.size.width if self.size.width > 0 else 120
        outline_visible, _ = self.session_state.effective_rails(width)
        return (
            bool(outline_visible)
            and not self.has_class("-writing-quiet")
            and not self.has_class("-outline-hidden")
        )

    def _is_agent_visible(self) -> bool:
        width = self.size.width if self.size.width > 0 else 120
        _, agent_visible = self.session_state.effective_rails(width)
        return (
            bool(agent_visible)
            and not self.has_class("-writing-quiet")
            and not self.has_class("-agent-hidden")
        )

    def on_resize(self, event: Resize) -> None:
        """Collapse secondary rails automatically on narrow Workbench widths."""
        if event.size.width >= self._narrow_width:
            self.session_state.explicit_rail_override = False
        self.session_state.effective_rails(event.size.width)
        self._apply_session_classes()
        focused = self.focused
        if focused is not None:
            try:
                outline = self._outline_widget()
            except NoMatches:
                outline = None
            try:
                agent = self._agent_widget()
            except NoMatches:
                agent = None
            if (
                outline is not None
                and not self._is_outline_visible()
                and (focused is outline or outline in focused.ancestors)
            ) or (
                agent is not None
                and not self._is_agent_visible()
                and (focused is agent or agent in focused.ancestors)
            ):
                self._focus_editor_or_fallback()
                return
        self._refresh_footer_and_status()

    # --- Focus zone & truthful ADR-299 footer ---

    def _focus_zone(self) -> str:
        if self._is_leader_open():
            return "leader"
        if self._command_state:
            return "command"
        focused = self.focused
        if focused is None:
            return "empty"
        try:
            if focused is self._editor_widget():
                return "editor"
            if focused is self._outline_widget():
                if not self._projects or not self._is_outline_visible():
                    return "empty"
                return "outline"
            agent = self._agent_widget()
            if focused is agent or agent in focused.ancestors:
                if not self._is_agent_visible():
                    return "empty"
                return agent.active_sub_zone()
        except NoMatches:
            pass
        return "empty"

    def _refresh_footer_and_status(self) -> None:
        if not self.is_mounted:
            return
        self.register_footer_shortcuts(
            source="writing",
            shortcuts=self._h.footer_shortcuts_for_zone(self._focus_zone()),
        )
        self._update_title_and_empty_state()
        self._update_status_strip()

    def _update_title_and_empty_state(self) -> None:
        try:
            title_widget = self._title_widget()
            empty_msg = self.query_one("#writing-empty-message", Static)
            create_proj_btn = self.query_one("#writing-empty-create-project", Button)
            create_scene_btn = self.query_one("#writing-empty-create-scene", Button)
        except NoMatches:
            return

        if self.session_state.scene_id:
            project = self._h.find_project(self._projects, self.session_state.project_id)
            parts = [
                p
                for p in (
                    str((project or {}).get("title") or "").strip(),
                    str(self.session_state.chapter_title or "").strip(),
                    str(self.session_state.scene_title or "Untitled Scene"),
                )
                if p
            ]
            title_widget.update(" / ".join(parts))
        else:
            title_widget.update("Writing Workspace")
        title_widget.display = True

        has_project = bool(self.session_state.project_id)
        can_scene = bool(self.current_leader_capabilities().get("new_scene", False))
        create_proj_btn.display = self._scope_service is not None
        create_scene_btn.display = has_project and can_scene
        if not self._projects:
            empty_msg.update(
                "No writing projects yet. Create a project, manuscript, chapter, and scene to start."
            )
        elif not self.session_state.scene_id:
            empty_msg.update(
                "No scene selected. Create a manuscript, chapter, or scene via Leader (Ctrl+G n) or the outline."
            )
        try:
            agent = self._agent_widget()
            composer = agent.query_one("#writing-agent-composer", Input)
            if not self._projects:
                composer.placeholder = "Create a project to ask the assistant…"
                composer.disabled = True
            elif not self.session_state.scene_id:
                composer.placeholder = "Open a scene to ask about it…"
                composer.disabled = getattr(agent, "_block_reason", None) is not None
            else:
                composer.placeholder = "Ask about this scene…"
                composer.disabled = getattr(agent, "_block_reason", None) is not None
        except NoMatches:
            pass

    def _update_status_strip(self) -> None:
        try:
            strip = self._status_widget()
        except NoMatches:
            return
        if not self._projects:
            mode_label = "Quiet" if self.session_state.mode == "quiet" else "Workbench"
            source_label = "Server" if self.session_state.source == "server" else "Local"
            measure_label = self.session_state.prose_measure.title()
            segments = [mode_label, source_label, measure_label, "No project"]
            if self._command_state:
                segments.append("[Command]")
            if self._status_notice:
                segments.append(self._status_notice)
            strip.update(" | ".join(segments))
            return
        strip.update(
            self._h.format_status_strip(
                mode=self.session_state.mode,
                source=self.session_state.source,
                prose_measure=self.session_state.prose_measure,
                save_status=self.session_state.save_status,
                dirty=self.session_state.dirty,
                word_count=self.session_state.word_count,
                target_word_count=self.session_state.target_word_count,
                in_command_state=self._command_state,
                fidelity_warning=self.session_state.fidelity_warning,
                status_notice=self._status_notice,
                helper_badge=self._h.format_helper_badge(self._helper_counts),
            )
        )

    def _close_leader_if_open(self) -> bool:
        try:
            popup = self._leader_widget()
        except NoMatches:
            return False
        if not popup.is_open:
            return False
        popup.close()
        return True

    def on_descendant_focus(self, event: Any) -> None:
        self._command_state = False
        try:
            popup = self._leader_widget()
        except NoMatches:
            popup = None
        if popup is not None and popup.is_open:
            focused = getattr(event, "widget", None) or self.focused
            if (
                focused is not None
                and focused is not popup
                and popup not in focused.ancestors
            ):
                popup.close()
        self._refresh_footer_and_status()

    def on_descendant_blur(self, _event: Any) -> None:
        self._refresh_footer_and_status()

    # --- Command state, Esc ladder, and key actions ---

    def check_action(
        self, action: str, parameters: tuple[object, ...]
    ) -> bool | None:
        del parameters
        if action in {"command_open_leader", "command_return_to_editor"}:
            if not self._command_state:
                return False
            if self._is_leader_open() or isinstance(self.app.screen, ModalScreen):
                return False
            return True
        return True

    def _enter_command_state(self) -> None:
        self._command_state = True
        self.set_focus(None)
        self._refresh_footer_and_status()

    def _focus_editor_or_fallback(self) -> None:
        self._command_state = False
        if self.session_state.scene_id:
            try:
                self._editor_widget().focus()
                self._refresh_footer_and_status()
                return
            except NoMatches:
                pass
        try:
            if self._is_outline_visible() and bool(self._projects):
                self._outline_widget().focus()
            else:
                self.query_one("#writing-empty-create-project", Button).focus()
        except NoMatches:
            pass
        self._refresh_footer_and_status()

    def action_focus_next_workbench_pane(self) -> None:
        """Cycle F6 across visible Writing panes: outline -> editor/empty -> agent."""
        self._command_state = False
        self._close_leader_if_open()
        panes: list[tuple[Any, Any]] = []
        if self._is_outline_visible():
            try:
                outline = self._outline_widget()
                panes.append((outline, outline))
            except NoMatches:
                pass
        try:
            editor_col = self.query_one("#writing-editor-column")
            if self.session_state.scene_id:
                editor_target: Any = self._editor_widget()
            else:
                editor_target = self.query_one("#writing-empty-create-project", Button)
            if editor_target.display and not getattr(editor_target, "disabled", False):
                panes.append((editor_col, editor_target))
        except NoMatches:
            pass
        if self._is_agent_visible():
            try:
                agent = self._agent_widget()
                panes.append((agent, agent))
            except NoMatches:
                pass
        if not panes:
            return
        focused = self.focused
        current_index = -1
        if focused is not None:
            ancestors = getattr(focused, "ancestors", ())
            for idx, (container, target) in enumerate(panes):
                if (
                    focused is target
                    or focused is container
                    or container in ancestors
                ):
                    current_index = idx
                    break
        next_container, next_target = panes[(current_index + 1) % len(panes)]
        try:
            agent_widget = self._agent_widget()
        except NoMatches:
            agent_widget = None
        if agent_widget is not None and next_container is agent_widget:
            if agent_widget.active_sub_zone() == "agent":
                agent_widget.focus_composer()
            else:
                agent_widget.focus()
        else:
            self.set_focus(next_target)
        self._refresh_footer_and_status()

    def action_escape_ladder(self) -> None:
        """3-rung Esc ladder: Popup -> Selection -> Announced Command state / Editor."""
        try:
            popup = self._leader_widget()
        except NoMatches:
            popup = None
        if popup is not None and popup.is_open:
            popup.close()
            self._focus_editor_or_fallback()
            return
        if self._command_state:
            self._focus_editor_or_fallback()
            return
        try:
            editor = self._editor_widget()
        except NoMatches:
            editor = None
        if editor is not None and self.focused is editor:
            if editor.has_selection():
                editor.clear_selection_keep_cursor()
                self._refresh_footer_and_status()
                return
            self._enter_command_state()
            return
        self._focus_editor_or_fallback()

    def action_command_open_leader(self) -> None:
        """Open Leader Popup from announced Command state (`Esc -> Space`)."""
        self._command_state = False
        self.action_open_leader()

    def action_command_return_to_editor(self) -> None:
        """Return from announced Command state directly to the prose editor."""
        self._focus_editor_or_fallback()

    def action_helper_research(self) -> None:
        """Dispatch a background research helper."""
        self.run_leader_action("helper_research")

    def action_helper_character(self) -> None:
        """Dispatch a background character profile helper."""
        self.run_leader_action("helper_character")

    def action_helper_world_info(self) -> None:
        """Dispatch a background world-info/lore helper."""
        self.run_leader_action("helper_world_info")

    def action_helper_custom(self) -> None:
        """Dispatch a custom background writing helper."""
        self.run_leader_action("helper_custom")

    def action_open_helper_inbox(self) -> None:
        """Open the Writing helper review inbox."""
        self.run_leader_action("open_helper_inbox")

    def _toggle_workbench_mode(self) -> None:
        self._command_state = False
        was_leader = self._close_leader_if_open()
        self._has_explicit_mode = True
        self.session_state.toggle_mode()
        self.session_state.effective_rails(
            self.size.width if self.size.width > 0 else 120
        )
        self._apply_session_classes()
        if was_leader:
            self._focus_editor_or_fallback()
        else:
            self._refresh_footer_and_status()

    def action_toggle_workbench(self) -> None:
        """Toggle Quiet ↔ Workbench (`ctrl+b`) without disturbing editor state."""
        self._toggle_workbench_mode()

    def action_toggle_agent(self) -> None:
        """Toggle or enter the Writing Agent sidepanel (`ctrl+j`)."""
        self._command_state = False
        was_leader = self._close_leader_if_open()
        try:
            agent = self._agent_widget()
        except NoMatches:
            if was_leader:
                self._focus_editor_or_fallback()
            return
        agent_has_focus = self.focused is agent or (
            self.focused is not None and agent in self.focused.ancestors
        )
        width = self.size.width if self.size.width > 0 else 120
        narrow = width < self._narrow_width
        eff_outline, eff_agent = self.session_state.effective_rails(width)
        if self.session_state.mode == "quiet":
            self._has_explicit_mode = True
            self.session_state.mode = "workbench"
            if narrow:
                self.session_state.outline_visible = False
                self.session_state.explicit_rail_override = True
            self.session_state.agent_visible = True
            self._apply_session_classes()
            if agent.active_sub_zone() != "agent":
                agent.set_panel_mode("inbox", focus=True)
            else:
                agent.focus_composer()
            self._refresh_footer_and_status()
            return
        if eff_agent and agent_has_focus:
            self.session_state.agent_visible = False
            if not eff_outline:
                self.session_state.explicit_rail_override = False
            self._apply_session_classes()
            self._focus_editor_or_fallback()
            return
        if not eff_agent:
            if narrow and not self.session_state.explicit_rail_override:
                self.session_state.outline_visible = False
                self.session_state.explicit_rail_override = True
            self.session_state.agent_visible = True
            self._apply_session_classes()
        if agent.active_sub_zone() != "agent":
            agent.set_panel_mode("inbox", focus=True)
        else:
            agent.focus_composer()
        self._refresh_footer_and_status()

    def action_open_leader(self) -> None:
        """Open the bottom-docked which-key Leader Popup (`ctrl+g` / `Space`)."""
        self._command_state = False
        try:
            popup = self._leader_widget()
        except NoMatches:
            return
        popup.open_root(
            self.current_leader_capabilities(),
            has_active_scene=bool(self.session_state.scene_id),
        )
        self._refresh_footer_and_status()

    def action_open_quick_jump(self) -> None:
        """Open the fuzzy Quick-Jump switcher modal (`ctrl+o`)."""
        from tldw_chatbook.Widgets.Writing.writing_modals import WritingQuickJumpModal

        self._command_state = False
        self._close_leader_if_open()
        nodes = self._controller.filter_structure_nodes(self._structure, "")
        self.app.push_screen(
            WritingQuickJumpModal(self._projects, nodes),
            callback=self._on_quick_jump_selected,
        )

    def current_leader_capabilities(self) -> dict[str, bool]:
        """Return feature availability flags for the active Writing source."""
        return self._h.compute_leader_capabilities(
            self._controller,
            self.session_state.source,
            project_id=self.session_state.project_id,
            manuscript_id=self._active_manuscript_id,
            chapter_id=self._active_chapter_id,
        )

    # --- Backend load, scene switching, and persistence ---

    async def _load_workspace(
        self,
        *,
        initial: bool = False,
        target_project_id: str | None = None,
        target_scene_id: str | None = None,
        restore_focus: str = "editor",
        preserve_notice: bool = False,
    ) -> None:
        self._ensure_scope_service()
        self._load_seq += 1
        seq = self._load_seq
        source = self.session_state.source

        if self._scope_service is None:
            self._status_notice = "Writing service unavailable"
            self._refresh_footer_and_status()
            return

        try:
            projects = await self._controller.load_projects(source)
        except Exception as exc:
            if seq != self._load_seq:
                return
            logger.opt(exception=True).warning("Failed to load Writing projects")
            self._status_notice = f"Load failed: {exc}"
            self._projects = []
            self._structure = {}
            self._active_manuscript_id = None
            self._active_chapter_id = None
            self._clear_active_scene()
            self._clear_helper_state()
            self._refresh_outline_rail()
            self._apply_session_classes()
            self._refresh_footer_and_status()
            return

        if seq != self._load_seq:
            return
        self._projects = [dict(p) for p in projects]
        if not preserve_notice:
            self._status_notice = None

        project_id = target_project_id or self.session_state.project_id
        if project_id and not any(
            str(p.get("id") or "") == project_id for p in self._projects
        ):
            project_id = None
        if project_id is None and self._projects:
            project_id = str(self._projects[0].get("id") or "") or None
        self.session_state.project_id = project_id

        structure: dict[str, Any] = {}
        if project_id:
            try:
                structure = await self._controller.load_project_structure(
                    source, project_id
                )
            except Exception as exc:
                if seq != self._load_seq:
                    return
                logger.opt(exception=True).warning("Failed to load project structure")
                self._status_notice = f"Structure error: {exc}"
                structure = {}

        if seq != self._load_seq:
            return
        self._structure = dict(structure)
        project = self._h.find_project(self._projects, project_id)
        target = project.get("target_word_count") if project else None
        if target is None and project:
            target = project.get("word_count_target")
        try:
            self.session_state.target_word_count = (
                int(target) if target is not None else None
            )
        except (TypeError, ValueError):
            self.session_state.target_word_count = None

        ms_id, ch_id = self._h.fallback_container_ids(self._structure)
        self._active_manuscript_id = ms_id
        self._active_chapter_id = ch_id

        resolved_scene_id = target_scene_id
        if resolved_scene_id is None and self.session_state.scene_id:
            ms_chk, ch_chk, _ = self._h.locate_scene_parents(
                self._structure, self.session_state.scene_id
            )
            if ms_chk is not None or ch_chk is not None or any(
                str(n.get("id") or "") == self.session_state.scene_id
                and n.get("kind") == "scene"
                for n in self._controller.filter_structure_nodes(self._structure, "")
            ):
                resolved_scene_id = self.session_state.scene_id
        if resolved_scene_id is None and self._structure:
            first_ms, first_ch, first_sc = self._h.find_first_scene_context(
                self._structure
            )
            if first_ms:
                self._active_manuscript_id = first_ms
            if first_ch:
                self._active_chapter_id = first_ch
            if first_sc is not None:
                resolved_scene_id = str(first_sc.get("id") or "") or None

        if resolved_scene_id:
            try:
                detail = await self._controller.load_entity_detail(
                    source, "scene", resolved_scene_id
                )
            except Exception as exc:
                if seq != self._load_seq:
                    return
                logger.opt(exception=True).warning("Failed to load scene detail")
                self._status_notice = f"Scene load failed: {exc}"
                self._clear_active_scene()
            else:
                if seq != self._load_seq:
                    return
                if detail is not None:
                    self._apply_loaded_scene(detail)
                else:
                    self._clear_active_scene()
        else:
            self._clear_active_scene()

        if initial and not self._initial_load_done:
            self._initial_load_done = True
            if not self._has_explicit_mode:
                self.session_state.mode = self.session_state.landing_mode(
                    has_restorable_scene=bool(self.session_state.scene_id)
                )

        self._refresh_outline_rail()
        self._sync_agent_thread()
        await self._refresh_helper_inbox_now()
        self._apply_session_classes()

        if (
            restore_focus == "outline"
            and self._is_outline_visible()
            and bool(self._projects)
        ):
            try:
                self._outline_widget().focus()
            except NoMatches:
                self._focus_editor_or_fallback()
        else:
            self._focus_editor_or_fallback()
        self._refresh_footer_and_status()

    def _apply_loaded_scene(self, scene: Mapping[str, Any]) -> None:
        self._edit_seq += 1
        self._in_flight_captured_edit_seq = self._edit_seq
        self._last_persisted_edit_seq = self._edit_seq
        scene_id = str(scene.get("id") or "")
        content = str(scene.get("content_markdown") or "")
        self.session_state.scene_id = scene_id
        self.session_state.scene_title = str(scene.get("title") or "Untitled Scene")
        self.session_state.expected_version = scene.get("version")
        self.session_state.dirty = False
        self.session_state.save_status = "saved"
        self.session_state.word_count = self._count_words(content)

        ms_id, ch_id, ch_title = self._h.locate_scene_parents(
            self._structure, scene_id
        )
        if ms_id is not None or ch_id is not None:
            self._active_manuscript_id = ms_id
            self._active_chapter_id = ch_id
        else:
            raw_ms = scene.get("manuscript_id")
            raw_ch = scene.get("chapter_id")
            self._active_manuscript_id = str(raw_ms) if raw_ms else None
            self._active_chapter_id = str(raw_ch) if raw_ch else None
        self.session_state.chapter_title = str(ch_title or "")
        self.session_state.fidelity_warning = self._h.resolve_fidelity_warning(
            self.session_state.source, scene
        )
        try:
            self._editor_widget().load_scene_text(content)
        except NoMatches:
            pass

    def _clear_active_scene(self) -> None:
        self._edit_seq += 1
        self._in_flight_captured_edit_seq = self._edit_seq
        self._last_persisted_edit_seq = self._edit_seq
        self.session_state.scene_id = None
        self.session_state.scene_title = ""
        self.session_state.chapter_title = ""
        self.session_state.expected_version = None
        self.session_state.dirty = False
        self.session_state.save_status = "saved"
        self.session_state.word_count = 0
        self.session_state.fidelity_warning = None
        try:
            self._editor_widget().load_scene_text("")
        except NoMatches:
            pass

    def _refresh_outline_rail(self) -> None:
        try:
            rail = self._outline_widget()
        except NoMatches:
            return
        rail.set_structure(
            self._projects,
            self.session_state.project_id,
            self._structure,
            self.session_state.scene_id,
        )

    # --- Autosave & quit lifecycle ---

    def _cancel_autosave_timer(self) -> None:
        if self._autosave_timer is not None:
            self._autosave_timer.stop()
            self._autosave_timer = None

    def _schedule_autosave_timer(self) -> None:
        self._cancel_autosave_timer()
        self._autosave_timer = self.set_timer(
            self._autosave_delay_seconds, self._on_autosave_timer
        )

    def _on_autosave_timer(self) -> None:
        self._autosave_timer = None
        if not self.is_mounted or not self.session_state.dirty:
            return
        self.run_worker(
            self._flush_current_scene(),
            exclusive=True,
            group="writing-save",
            exit_on_error=False,
        )

    async def _flush_current_scene(self) -> bool:
        scene_id = self.session_state.scene_id
        if not scene_id or not self.session_state.dirty:
            return True
        self._cancel_autosave_timer()
        source = self.session_state.source
        self.session_state.save_status = "saving"
        self._update_status_strip()

        def _read_prose() -> str:
            self._in_flight_captured_edit_seq = self._edit_seq
            return self._editor_widget().text

        try:
            saved = await self._saver.flush(
                source,
                scene_id,
                _read_prose,
                expected_version=self.session_state.expected_version,
            )
        except Exception as exc:
            logger.opt(exception=True).warning("Failed to save writing scene")
            if self.session_state.scene_id == scene_id:
                self.session_state.save_status = "error"
                self._status_notice = f"Save failed: {exc}"
                self._update_status_strip()
            return False

        if self.session_state.scene_id != scene_id:
            return False

        if saved is not None:
            self.session_state.expected_version = saved.get("version")
            self._last_persisted_edit_seq = max(
                self._last_persisted_edit_seq, self._in_flight_captured_edit_seq
            )

        try:
            self.session_state.word_count = self._count_words(
                self._editor_widget().text
            )
        except NoMatches:
            pass

        if self._edit_seq <= self._last_persisted_edit_seq:
            self.session_state.dirty = False
            self.session_state.save_status = "saved"
            self._status_notice = None
            self._update_status_strip()
            return True

        self.session_state.dirty = True
        self.session_state.save_status = "unsaved"
        if self._autosave_timer is None:
            self._schedule_autosave_timer()
        self._update_status_strip()
        return False

    async def flush_pending_work(self) -> bool:
        """Flush unsaved prose before leaving Writing via shell navigation."""
        return await self._flush_current_scene()

    async def prepare_for_quit(self) -> None:
        """Best-effort flush ahead of application quit."""
        await self._flush_current_scene()

    async def confirm_quit(self) -> bool:
        """Flush dirty buffer on quit; prompt via ``await_quit_prompt`` if save fails."""
        self._cancel_autosave_timer()
        if not (self.session_state.dirty and self.session_state.scene_id):
            return True
        flushed = await self._flush_current_scene()
        if flushed and not self.session_state.dirty:
            return True
        dialog = ConfirmationDialog(
            title="Unsaved Writing Changes",
            message=(
                "Could not save the current scene. Quit anyway and discard unsaved prose?"
            ),
            confirm_label="Quit Anyway",
            cancel_label="Cancel",
        )
        return bool(await await_quit_prompt(self.app, dialog, no_answer=False))

    # --- Editor & empty-state handlers ---

    def on_writing_prose_editor_prose_edited(self, event: Any) -> None:
        event.stop()
        if not self.session_state.scene_id:
            return
        self._edit_seq += 1
        self.session_state.word_count = event.word_count
        self.session_state.dirty = True
        self.session_state.save_status = "unsaved"
        self._status_notice = None
        self._saver.mark_dirty(
            self.session_state.scene_id,
            source=self.session_state.source,
        )
        self._schedule_autosave_timer()
        self._update_status_strip()

    def on_writing_prose_editor_save_requested(self, event: Any) -> None:
        event.stop()
        self._cancel_autosave_timer()
        self.run_worker(
            self._flush_current_scene(),
            exclusive=True,
            group="writing-save",
            exit_on_error=False,
        )

    @on(Button.Pressed, "#writing-empty-create-project")
    def _on_empty_create_project(self, event: Button.Pressed) -> None:
        event.stop()
        self.run_leader_action("new_project")

    @on(Button.Pressed, "#writing-empty-create-scene")
    def _on_empty_create_scene(self, event: Button.Pressed) -> None:
        event.stop()
        self.run_leader_action("new_scene")

    # --- Leader popup wiring ---

    def on_writing_leader_popup_leader_dismissed(self, event: Any) -> None:
        event.stop()
        self._focus_editor_or_fallback()

    def on_writing_leader_popup_leader_action_selected(self, event: Any) -> None:
        event.stop()
        self.run_leader_action(event.action_id)

    def run_leader_action(self, action_id: str) -> None:
        """Execute a leader or command-palette action cleanly."""
        self._command_state = False
        if action_id == "toggle_workbench":
            self._toggle_workbench_mode()
            self._focus_editor_or_fallback()
        elif action_id == "toggle_outline":
            width = self.size.width if self.size.width > 0 else 120
            narrow = width < self._narrow_width
            eff_outline, eff_agent = self.session_state.effective_rails(width)
            if self.session_state.mode == "quiet":
                self._has_explicit_mode = True
                self.session_state.mode = "workbench"
                if narrow:
                    self.session_state.agent_visible = False
                    self.session_state.explicit_rail_override = True
                self.session_state.outline_visible = True
            elif eff_outline:
                self.session_state.outline_visible = False
                if not eff_agent:
                    self.session_state.explicit_rail_override = False
            else:
                if narrow and not self.session_state.explicit_rail_override:
                    self.session_state.agent_visible = False
                    self.session_state.explicit_rail_override = True
                self.session_state.outline_visible = True
            self._apply_session_classes()
            self._focus_editor_or_fallback()
        elif action_id == "toggle_agent":
            self.action_toggle_agent()
        elif action_id == "quick_jump":
            self.action_open_quick_jump()
        elif action_id == "cycle_measure":
            self.session_state.cycle_measure()
            self._apply_session_classes()
            self._focus_editor_or_fallback()
        elif action_id == "reload_scene":
            self.run_worker(
                self._reload_active_scene(),
                exclusive=True,
                group="writing-load",
                exit_on_error=False,
            )
        elif action_id == "switch_source":
            self.run_worker(
                self._switch_source(),
                exclusive=True,
                group="writing-load",
                exit_on_error=False,
            )
        elif action_id == "new_project":
            self._prompt_create_entity("project", parent_context=None)
        elif action_id == "new_manuscript":
            if self.session_state.project_id:
                self._prompt_create_entity(
                    "manuscript",
                    parent_context={"kind": "project", "id": self.session_state.project_id},
                )
            else:
                self._status_notice = "Create a project first"
                self._focus_editor_or_fallback()
        elif action_id == "new_chapter":
            if self._active_manuscript_id and self.session_state.project_id:
                self._prompt_create_entity(
                    "chapter",
                    parent_context={
                        "kind": "manuscript",
                        "id": self._active_manuscript_id,
                        "project_id": self.session_state.project_id,
                    },
                )
            else:
                self._status_notice = "Create a manuscript first"
                self._focus_editor_or_fallback()
        elif action_id == "new_scene":
            parent_ctx: dict[str, Any] | None = None
            if self._active_chapter_id:
                parent_ctx = {"kind": "chapter", "id": self._active_chapter_id}
            elif self._active_manuscript_id:
                parent_ctx = {
                    "kind": "manuscript",
                    "id": self._active_manuscript_id,
                    "child_kind": "scene",
                }
            if parent_ctx is not None:
                self._prompt_create_entity("scene", parent_context=parent_ctx)
            else:
                self._status_notice = "Create a chapter or manuscript first"
                self._focus_editor_or_fallback()
        elif action_id in {"version_create", "version_history", "open_trash"}:
            coro = (
                self._create_version_snapshot()
                if action_id == "version_create"
                else (
                    self._open_versions_modal()
                    if action_id == "version_history"
                    else self._open_trash_modal()
                )
            )
            self.run_worker(
                coro, exclusive=True, group="writing-mutate", exit_on_error=False
            )
        elif action_id == "helper_research":
            self._open_helper_dispatch_modal("research")
        elif action_id == "helper_character":
            self._open_helper_dispatch_modal("character")
        elif action_id == "helper_world_info":
            self._open_helper_dispatch_modal("world_info")
        elif action_id == "helper_custom":
            self._open_helper_dispatch_modal("custom")
        elif action_id == "open_helper_inbox":
            self._open_helper_inbox()

    async def _reload_active_scene(self) -> None:
        scene_id = self.session_state.scene_id
        if not scene_id:
            self._focus_editor_or_fallback()
            return
        if self.session_state.dirty:
            self._cancel_autosave_timer()
            dialog = ConfirmationDialog(
                title="Discard Unsaved Changes",
                message="Discard unsaved prose edits and reload the scene from storage?",
                confirm_label="Discard",
                cancel_label="Cancel",
            )
            self.app.push_screen(
                dialog,
                callback=lambda ok: self._on_reload_confirmed(scene_id, bool(ok)),
            )
            return
        await self._execute_reload_scene(scene_id)

    def _on_reload_confirmed(self, scene_id: str, confirmed: bool) -> None:
        if not confirmed:
            if self.session_state.dirty:
                self._schedule_autosave_timer()
            self._focus_editor_or_fallback()
            return
        self.run_worker(
            self._execute_reload_scene(scene_id),
            exclusive=True,
            group="writing-load",
            exit_on_error=False,
        )

    async def _execute_reload_scene(self, scene_id: str) -> None:
        self._cancel_autosave_timer()
        self.session_state.dirty = False
        await self._load_workspace(
            target_project_id=self.session_state.project_id,
            target_scene_id=scene_id,
        )

    async def _switch_source(self) -> None:
        if self.session_state.dirty and not await self._flush_current_scene():
            return
        target = "server" if self.session_state.source == "local" else "local"
        if target == "server" and getattr(self._scope_service, "server_service", None) is None:
            self._status_notice = "Server writing service unavailable"
            self._focus_editor_or_fallback()
            return
        self._cancel_active_assistant_stream()
        self.session_state.source = target
        self.session_state.project_id = None
        self.session_state.scene_id = None
        self._active_manuscript_id = None
        self._active_chapter_id = None
        await self._load_workspace(initial=False)

    # --- Modal & entity mutation workers ---

    def _prompt_create_entity(
        self,
        child_kind: str,
        *,
        parent_context: Mapping[str, Any] | None,
        restore_focus: str = "editor",
    ) -> None:
        from tldw_chatbook.Widgets.Writing.writing_modals import WritingNameInputModal

        modal = WritingNameInputModal(
            f"New {child_kind.title()}",
            "",
            placeholder=f"Enter {child_kind} title…",
            confirm_label="Create",
        )
        self.app.push_screen(
            modal,
            callback=lambda title: self._on_create_title_submitted(
                child_kind, parent_context, title, restore_focus=restore_focus
            ),
        )

    def _on_create_title_submitted(
        self,
        child_kind: str,
        parent_context: Mapping[str, Any] | None,
        title: str | None,
        *,
        restore_focus: str,
    ) -> None:
        if not title:
            self._restore_focus(restore_focus)
            return
        self.run_worker(
            self._execute_create_entity(
                child_kind,
                parent_context=parent_context,
                title=title,
                restore_focus=restore_focus,
            ),
            exclusive=True,
            group="writing-mutate",
            exit_on_error=False,
        )

    async def _execute_create_entity(
        self,
        child_kind: str,
        *,
        parent_context: Mapping[str, Any] | None,
        title: str,
        restore_focus: str,
    ) -> None:
        source = self.session_state.source
        try:
            if child_kind == "project":
                if self.session_state.dirty and not await self._flush_current_scene():
                    self._restore_focus(restore_focus)
                    return
                self._cancel_active_assistant_stream()
                created = await self._controller.create_project(source, title=title)
                self.session_state.project_id = str(created.get("id") or "") or None
                self.session_state.scene_id = None
                self._active_manuscript_id = None
                self._active_chapter_id = None
                await self._load_workspace(
                    target_project_id=self.session_state.project_id,
                    restore_focus=restore_focus,
                )
                return
            if not parent_context:
                return
            if self.session_state.dirty and not await self._flush_current_scene():
                self._restore_focus(restore_focus)
                return
            created = await self._controller.create_child(
                source, dict(parent_context), {"title": title}
            )
            created_id = str(created.get("id") or "") or None
            if child_kind == "manuscript":
                self._active_manuscript_id = created_id
            elif child_kind == "chapter":
                self._active_chapter_id = created_id
            elif child_kind == "scene" and created_id != self.session_state.scene_id:
                self._cancel_active_assistant_stream()
            target_scene = created_id if child_kind == "scene" else self.session_state.scene_id
            await self._load_workspace(
                target_project_id=self.session_state.project_id,
                target_scene_id=target_scene,
                restore_focus="editor" if child_kind == "scene" else restore_focus,
            )
        except Exception as exc:
            logger.opt(exception=True).warning("Failed to create writing entity")
            self._status_notice = f"Create failed: {exc}"
            self._update_status_strip()
            self._restore_focus(restore_focus)

    def _on_quick_jump_selected(self, item: dict[str, Any] | None) -> None:
        if not item:
            self._focus_editor_or_fallback()
            return
        self.run_worker(
            self._apply_quick_jump(item),
            exclusive=True,
            group="writing-load",
            exit_on_error=False,
        )

    async def _apply_quick_jump(self, item: Mapping[str, Any]) -> None:
        if self.session_state.dirty and not await self._flush_current_scene():
            self._focus_editor_or_fallback()
            return
        kind = str(item.get("kind") or "scene")
        item_id = str(item.get("id") or "")
        item_project_id = str(
            item.get("project_id")
            or (item_id if kind == "project" else self.session_state.project_id or "")
        ) or None
        if kind == "scene":
            if (
                item_id != self.session_state.scene_id
                or item_project_id != self.session_state.project_id
            ):
                self._cancel_active_assistant_stream()
            await self._load_workspace(
                target_project_id=item_project_id,
                target_scene_id=item_id,
                restore_focus="editor",
            )
        elif kind == "project":
            if item_id != self.session_state.project_id:
                self._cancel_active_assistant_stream()
            self.session_state.scene_id = None
            await self._load_workspace(target_project_id=item_id, restore_focus="editor")
        else:
            if item_project_id != self.session_state.project_id:
                self._cancel_active_assistant_stream()
            await self._load_workspace(
                target_project_id=item_project_id,
                restore_focus="outline" if self.session_state.mode == "workbench" else "editor",
            )

    async def _create_version_snapshot(self) -> None:
        scene_id = self.session_state.scene_id
        if not scene_id:
            return
        if self.session_state.dirty and not await self._flush_current_scene():
            return
        try:
            await self._controller.create_version(
                self.session_state.source, "scene", scene_id
            )
            self._status_notice = "Snapshot created"
        except Exception as exc:
            logger.opt(exception=True).warning("Version snapshot creation failed")
            self._status_notice = f"Snapshot failed: {exc}"
        self._focus_editor_or_fallback()

    async def _open_versions_modal(self) -> None:
        scene_id = self.session_state.scene_id
        if not scene_id:
            return
        if self.session_state.dirty and not await self._flush_current_scene():
            return
        source = self.session_state.source
        try:
            versions = await self._controller.list_versions(source, "scene", scene_id)
        except Exception as exc:
            self._status_notice = f"Versions unavailable: {exc}"
            self._focus_editor_or_fallback()
            return
        from tldw_chatbook.Widgets.Writing.writing_modals import WritingVersionsModal

        can_restore = self._controller.get_capability(
            source, action="restore", entity_kind="version"
        ).supported
        self.app.push_screen(
            WritingVersionsModal(
                self.session_state.scene_title or "Scene",
                versions,
                can_restore=bool(can_restore),
            ),
            callback=lambda v: self._on_version_selected(scene_id, v),
        )

    def _on_version_selected(self, scene_id: str, version_number: int | None) -> None:
        if version_number is None:
            self._focus_editor_or_fallback()
            return
        self.run_worker(
            self._restore_version(scene_id, version_number),
            exclusive=True,
            group="writing-mutate",
            exit_on_error=False,
        )

    async def _restore_version(self, scene_id: str, version_number: int) -> None:
        try:
            restored = await self._controller.restore_version(
                self.session_state.source,
                "scene",
                scene_id,
                version_number,
                expected_version=self.session_state.expected_version,
            )
            self._apply_loaded_scene(restored)
            self._status_notice = f"Restored v{version_number}"
            await self._load_workspace(
                target_project_id=self.session_state.project_id,
                target_scene_id=scene_id,
                restore_focus="editor",
                preserve_notice=True,
            )
        except Exception as exc:
            logger.opt(exception=True).warning("Version restore failed")
            self._status_notice = f"Restore failed: {exc}"
            self._focus_editor_or_fallback()

    async def _open_trash_modal(self) -> None:
        source = self.session_state.source
        try:
            entries = await self._controller.list_trash(source)
        except Exception as exc:
            self._status_notice = f"Trash unavailable: {exc}"
            self._focus_editor_or_fallback()
            return
        from tldw_chatbook.Widgets.Writing.writing_modals import WritingTrashModal

        can_restore = self._controller.get_capability(
            source, action="restore", entity_kind="trash"
        ).supported
        self.app.push_screen(
            WritingTrashModal(entries, can_restore=bool(can_restore)),
            callback=self._on_trash_entry_selected,
        )

    def _on_trash_entry_selected(self, entry: dict[str, Any] | None) -> None:
        if not entry:
            self._focus_editor_or_fallback()
            return
        self.run_worker(
            self._restore_trash_entry(entry),
            exclusive=True,
            group="writing-mutate",
            exit_on_error=False,
        )

    async def _restore_trash_entry(self, entry: Mapping[str, Any]) -> None:
        kind, entry_id, version = self._h.extract_trash_restore_target(entry)
        if not entry_id:
            self._focus_editor_or_fallback()
            return
        if self.session_state.dirty and not await self._flush_current_scene():
            self._focus_editor_or_fallback()
            return
        try:
            await self._controller.restore_deleted(
                self.session_state.source, kind, entry_id, expected_version=version
            )
            self._status_notice = "Restored from trash"
            await self._load_workspace(
                target_project_id=self.session_state.project_id,
                target_scene_id=self.session_state.scene_id,
                restore_focus="outline" if self.session_state.mode == "workbench" else "editor",
                preserve_notice=True,
            )
        except Exception as exc:
            logger.opt(exception=True).warning("Trash restore failed")
            self._status_notice = f"Restore failed: {exc}"
            self._focus_editor_or_fallback()

    # --- Outline rail handlers ---

    def on_writing_outline_rail_return_to_editor_requested(self, event: Any) -> None:
        event.stop()
        self._focus_editor_or_fallback()

    def on_writing_outline_rail_scene_open_requested(self, event: Any) -> None:
        event.stop()
        if event.scene_id == self.session_state.scene_id:
            self._focus_editor_or_fallback()
            return
        self.run_worker(
            self._switch_to_scene(event.scene_id),
            exclusive=True,
            group="writing-load",
            exit_on_error=False,
        )

    async def _switch_to_scene(self, scene_id: str) -> None:
        if self.session_state.dirty and not await self._flush_current_scene():
            return
        if scene_id != self.session_state.scene_id:
            self._cancel_active_assistant_stream()
        await self._load_workspace(
            target_project_id=self.session_state.project_id,
            target_scene_id=scene_id,
            restore_focus="editor",
        )

    def on_writing_outline_rail_create_child_requested(self, event: Any) -> None:
        event.stop()
        node = event.parent_node
        kind = str(node.get("kind") or "")
        node_id = str(node.get("id") or "")
        proj_id = str(node.get("project_id") or self.session_state.project_id or "")
        if kind == "project":
            self._prompt_create_entity(
                "manuscript",
                parent_context={"kind": "project", "id": node_id},
                restore_focus="outline",
            )
        elif kind == "manuscript":
            self._prompt_create_entity(
                "chapter",
                parent_context={"kind": "manuscript", "id": node_id, "project_id": proj_id},
                restore_focus="outline",
            )
        elif kind == "chapter":
            self._prompt_create_entity(
                "scene", parent_context={"kind": "chapter", "id": node_id}, restore_focus="editor"
            )
        elif kind == "scene" and node.get("chapter_id"):
            self._prompt_create_entity(
                "scene",
                parent_context={"kind": "chapter", "id": str(node["chapter_id"])},
                restore_focus="editor",
            )
        elif kind == "unassigned_chapters":
            self._prompt_create_entity(
                "chapter",
                parent_context={"kind": "unassigned_chapters", "project_id": proj_id},
                restore_focus="outline",
            )

    def on_writing_outline_rail_metadata_edit_requested(self, event: Any) -> None:
        event.stop()
        self.run_worker(
            self._open_metadata_modal(dict(event.node)),
            exclusive=True,
            group="writing-mutate",
            exit_on_error=False,
        )

    async def _open_metadata_modal(self, node: dict[str, Any]) -> None:
        kind = str(node.get("kind") or "scene")
        entity_id = str(node.get("id") or "")
        source = str(node.get("source") or self.session_state.source)
        detail = None
        if entity_id:
            try:
                detail = await self._controller.load_entity_detail(
                    source, kind, entity_id
                )
            except Exception:
                detail = None
        record = detail or node
        from tldw_chatbook.Widgets.Writing.writing_modals import WritingMetadataModal

        self.app.push_screen(
            WritingMetadataModal(
                kind,
                str(record.get("title") or ""),
                synopsis=record.get("synopsis"),
                status=record.get("status"),
                source=source,
            ),
            callback=lambda payload: self._on_metadata_submitted(
                source, kind, entity_id, record.get("version"), payload
            ),
        )

    def _on_metadata_submitted(
        self,
        source: str,
        kind: str,
        entity_id: str,
        version: int | None,
        payload: dict[str, Any] | None,
    ) -> None:
        if not payload:
            self._restore_focus("outline")
            return
        self.run_worker(
            self._save_metadata_update(source, kind, entity_id, version, payload),
            exclusive=True,
            group="writing-mutate",
            exit_on_error=False,
        )

    async def _save_metadata_update(
        self,
        source: str,
        kind: str,
        entity_id: str,
        version: int | None,
        payload: dict[str, Any],
    ) -> None:
        if self.session_state.dirty and not await self._flush_current_scene():
            self._restore_focus("outline")
            return
        effective_version = version
        if (
            kind == "scene"
            and entity_id == self.session_state.scene_id
            and self.session_state.expected_version is not None
        ):
            effective_version = self.session_state.expected_version
        try:
            updated = await self._controller.save_metadata(
                source, kind, entity_id, payload, expected_version=effective_version
            )
            if kind == "scene" and entity_id == self.session_state.scene_id:
                self.session_state.scene_title = str(
                    updated.get("title") or self.session_state.scene_title
                )
                self.session_state.expected_version = updated.get("version")
            self._status_notice = "Metadata saved"
            await self._load_workspace(
                target_project_id=self.session_state.project_id,
                target_scene_id=self.session_state.scene_id,
                restore_focus="outline",
                preserve_notice=True,
            )
        except Exception as exc:
            logger.opt(exception=True).warning("Metadata save failed")
            self._status_notice = f"Save failed: {exc}"
            self._restore_focus("outline")

    def on_writing_outline_rail_rename_requested(self, event: Any) -> None:
        event.stop()
        node = dict(event.node)
        kind = str(node.get("kind") or "scene")
        entity_id = str(node.get("id") or "")
        source = str(node.get("source") or self.session_state.source)
        from tldw_chatbook.Widgets.Writing.writing_modals import WritingNameInputModal

        self.app.push_screen(
            WritingNameInputModal(
                f"Rename {kind.title()}",
                str(node.get("title") or ""),
                confirm_label="Rename",
            ),
            callback=lambda new_title: (
                self._restore_focus("outline")
                if not new_title
                else self.run_worker(
                    self._save_metadata_update(
                        source, kind, entity_id, node.get("version"), {"title": new_title}
                    ),
                    exclusive=True,
                    group="writing-mutate",
                    exit_on_error=False,
                )
            ),
        )

    def on_writing_outline_rail_delete_requested(self, event: Any) -> None:
        event.stop()
        node = dict(event.node)
        kind = str(node.get("kind") or "scene")
        title = str(node.get("title") or kind)
        dialog = ConfirmationDialog(
            title=f"Delete {kind.title()}",
            message=f"Move '{title}' to trash?",
            confirm_label="Delete",
            cancel_label="Cancel",
        )
        self.app.push_screen(
            dialog,
            callback=lambda ok: (
                self._restore_focus("outline")
                if not ok
                else self.run_worker(
                    self._execute_delete_entity(node),
                    exclusive=True,
                    group="writing-mutate",
                    exit_on_error=False,
                )
            ),
        )

    def _is_active_delete_target(self, kind: str, entity_id: str) -> bool:
        if not entity_id:
            return False
        if kind == "project":
            return entity_id == self.session_state.project_id
        active_scene_id = self.session_state.scene_id
        if not active_scene_id:
            return False
        if kind == "scene":
            return entity_id == active_scene_id
        ms_id, ch_id, _ = self._h.locate_scene_parents(
            self._structure, active_scene_id
        )
        if ms_id is None and ch_id is None:
            ms_id = self._active_manuscript_id
            ch_id = self._active_chapter_id
        if kind == "manuscript":
            return entity_id == ms_id
        if kind == "chapter":
            return entity_id == ch_id
        return False

    async def _execute_delete_entity(self, node: Mapping[str, Any]) -> None:
        kind = str(node.get("kind") or "scene")
        entity_id = str(node.get("id") or "")
        source = str(node.get("source") or self.session_state.source)
        deleting_active_target = self._is_active_delete_target(kind, entity_id)
        if self.session_state.dirty and not await self._flush_current_scene():
            self._restore_focus("outline")
            return
        if deleting_active_target:
            self._cancel_autosave_timer()
        expected_version = node.get("version")
        if (
            kind == "scene"
            and entity_id == self.session_state.scene_id
            and self.session_state.expected_version is not None
        ):
            expected_version = self.session_state.expected_version
        try:
            await self._controller.delete_entity(
                source, kind, entity_id, expected_version=expected_version
            )
            if deleting_active_target:
                self.session_state.dirty = False
                self.session_state.scene_id = None
                if kind in {"chapter", "manuscript", "project"}:
                    self._active_chapter_id = None
                if kind in {"manuscript", "project"}:
                    self._active_manuscript_id = None
                if kind == "project" and entity_id == self.session_state.project_id:
                    self.session_state.project_id = None
                self._cancel_active_assistant_stream()
            self._status_notice = "Moved to trash"
            await self._load_workspace(
                target_project_id=self.session_state.project_id,
                target_scene_id=self.session_state.scene_id,
                restore_focus="outline",
                preserve_notice=True,
            )
        except Exception as exc:
            if deleting_active_target and self.session_state.dirty:
                self._schedule_autosave_timer()
            logger.opt(exception=True).warning("Entity delete failed")
            self._status_notice = f"Delete failed: {exc}"
            self._restore_focus("outline")

    def on_writing_outline_rail_reorder_requested(self, event: Any) -> None:
        event.stop()
        self.run_worker(
            self._execute_reorder(dict(event.node), int(event.direction)),
            exclusive=True,
            group="writing-mutate",
            exit_on_error=False,
        )

    async def _execute_reorder(self, node: dict[str, Any], direction: int) -> None:
        if self.session_state.dirty and not await self._flush_current_scene():
            self._restore_focus("outline")
            return
        computed = self._h.compute_reorder_items(self._structure, node, direction)
        if computed is None:
            return
        entity_type, items = computed
        if (
            entity_type == "scenes"
            and self.session_state.scene_id
            and self.session_state.expected_version is not None
        ):
            for item in items:
                if item.get("id") == self.session_state.scene_id:
                    item["version"] = self.session_state.expected_version
        source = str(node.get("source") or self.session_state.source)
        project_id = str(
            node.get("project_id") or self.session_state.project_id or ""
        )
        try:
            await self._controller.reorder_items(
                source, project_id, entity_type, items
            )
            await self._load_workspace(
                target_project_id=project_id or self.session_state.project_id,
                target_scene_id=self.session_state.scene_id,
                restore_focus="outline",
            )
        except Exception as exc:
            logger.opt(exception=True).warning("Outline reorder failed")
            self._status_notice = f"Reorder failed: {exc}"
            self._restore_focus("outline")

    # --- Agent sidepanel handlers ---

    def _sync_agent_panel_provider(self) -> None:
        try:
            panel = self._agent_widget()
        except NoMatches:
            return
        label, reason = self._assistant.resolve_provider_label()
        panel.set_provider_status(label, block_reason=reason)

    def _sync_agent_thread(self) -> None:
        try:
            panel = self._agent_widget()
        except NoMatches:
            return
        panel.render_thread(
            self._assistant.get_thread(
                self.session_state.source, self.session_state.scene_id
            )
        )

    def _build_assistant_context(self) -> Any:
        try:
            editor = self._editor_widget()
            prose = editor.text
            selected = editor.selected_passage()
            offset = editor.cursor_character_offset()
        except NoMatches:
            prose, selected, offset = "", "", 0
        return self._h.build_assistant_context(
            source=self.session_state.source,
            project=self._h.find_project(self._projects, self.session_state.project_id),
            chapter_id=self._active_chapter_id,
            chapter_title=self.session_state.chapter_title,
            structure=self._structure,
            scene_id=self.session_state.scene_id,
            scene_title=self.session_state.scene_title,
            prose=prose,
            selected=selected,
            offset=offset,
        )

    def _has_running_agent_worker(self) -> bool:
        if not self.is_mounted:
            return False
        try:
            return any(
                worker.group == "writing-agent" and not worker.is_finished
                for worker in self.workers
            )
        except Exception:
            return False

    def _cancel_active_assistant_stream(self) -> None:
        self._agent_stream_seq += 1
        self._agent_stream_active = False
        if self.is_mounted:
            try:
                self.workers.cancel_group(self, "writing-agent")
            except Exception:
                pass
        self._assistant.cancel()

    def _is_current_agent_stream(
        self,
        stream_seq: int,
        stream_source: str,
        stream_scene_id: str | None,
    ) -> bool:
        return (
            stream_seq == self._agent_stream_seq
            and (self.session_state.source, self.session_state.scene_id)
            == (stream_source, stream_scene_id)
        )

    def on_writing_agent_panel_return_to_editor_requested(self, event: Any) -> None:
        event.stop()
        self._focus_editor_or_fallback()

    def on_writing_agent_panel_prompt_submitted(self, event: Any) -> None:
        event.stop()
        clean_prompt = str(event.prompt or "").strip()
        if not clean_prompt:
            return
        self._cancel_active_assistant_stream()
        stream_seq = self._agent_stream_seq
        stream_source = self.session_state.source
        stream_scene_id = self.session_state.scene_id
        try:
            from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
                WritingChatTurn,
            )

            panel = self._agent_widget()
            committed = self._assistant.get_thread(stream_source, stream_scene_id)
            panel.render_thread(
                [*committed, WritingChatTurn(role="user", content=clean_prompt)]
            )
        except NoMatches:
            pass
        self._agent_stream_active = True
        self.run_worker(
            self._stream_assistant_reply(
                clean_prompt,
                stream_seq=stream_seq,
                stream_source=stream_source,
                stream_scene_id=stream_scene_id,
            ),
            exclusive=True,
            group="writing-agent",
            exit_on_error=False,
        )

    async def _stream_assistant_reply(
        self,
        prompt: str,
        *,
        stream_seq: int,
        stream_source: str,
        stream_scene_id: str | None,
    ) -> None:
        try:
            try:
                panel = self._agent_widget()
            except NoMatches:
                return
            if not self._is_current_agent_stream(
                stream_seq, stream_source, stream_scene_id
            ):
                return
            panel.begin_assistant_stream()
            try:
                context = self._build_assistant_context()
                async for chunk in self._assistant.stream_turn(context, prompt):
                    if not self._is_current_agent_stream(
                        stream_seq, stream_source, stream_scene_id
                    ):
                        return
                    panel.append_stream_chunk(chunk)
                if not self._is_current_agent_stream(
                    stream_seq, stream_source, stream_scene_id
                ):
                    return
                panel.finish_assistant_stream()
            except Exception as exc:
                logger.opt(exception=True).warning("Writing assistant stream error")
                if self._is_current_agent_stream(
                    stream_seq, stream_source, stream_scene_id
                ):
                    panel.finish_assistant_stream(error=str(exc))
        finally:
            if stream_seq == self._agent_stream_seq:
                self._agent_stream_active = False

    def on_writing_agent_panel_clear_requested(self, event: Any) -> None:
        event.stop()
        self._cancel_active_assistant_stream()
        self._assistant.clear_thread(
            self.session_state.source, self.session_state.scene_id
        )
        self._sync_agent_thread()

    def _copy_text_to_clipboard(self, text: str) -> bool:
        if not text:
            return False
        copy_fn = _owner_copy_to_clipboard(self.app) or _owner_copy_to_clipboard(
            self.app_instance
        )
        if callable(copy_fn):
            copy_fn(text)
            return True
        return False

    def on_writing_agent_panel_copy_last_reply_requested(self, event: Any) -> None:
        event.stop()
        if not event.text:
            return
        if self._copy_text_to_clipboard(event.text):
            self._status_notice = "Reply copied"
            self._update_status_strip()

    def on_writing_agent_panel_open_in_console_requested(self, event: Any) -> None:
        event.stop()
        payload = self._assistant.build_console_handoff_payload(
            self._build_assistant_context()
        )
        handoff_fn = _owner_open_chat_with_handoff(
            self.app
        ) or _owner_open_chat_with_handoff(self.app_instance)
        if callable(handoff_fn):
            handoff_fn(payload, action_label="Open in Console")

    # --- Background helpers (ADR-417) ---

    def _current_viewport_width(self) -> int:
        return self.size.width if self.size.width > 0 else 120

    def _known_scene_ids(self) -> set[str] | None:
        if not self._structure:
            return None
        return {
            str(node.get("id") or "")
            for node in self._controller.filter_structure_nodes(self._structure, "")
            if node.get("kind") == "scene" and node.get("id")
        }

    def _subscribe_helper_runtime(self, runtime: Any) -> None:
        if not self.is_mounted or runtime is None:
            return
        if self._subscribed_helper_runtime is runtime:
            return
        if self._subscribed_helper_runtime is not None:
            try:
                self._subscribed_helper_runtime.unsubscribe(
                    self._on_helper_runtime_event
                )
            except Exception:
                pass
            self._subscribed_helper_runtime = None
        runtime.subscribe(self._on_helper_runtime_event)
        self._subscribed_helper_runtime = runtime

    def _ensure_helper_runtime(self) -> Any:
        runtime = self._helper_runtime
        if runtime is None:
            runtime = _owner_writing_helper_runtime(self.app_instance)
            if runtime is None:
                try:
                    runtime = _owner_writing_helper_runtime(self.app)
                except Exception:
                    runtime = None
            if runtime is not None:
                self._helper_runtime = runtime

        if runtime is None:
            self._ensure_scope_service()
            if self._scope_service is None:
                return None

            from tldw_chatbook.UI.Writing_Modules.writing_helper_runtime import (
                WritingHelperRuntime,
            )

            owner: Any = self.app_instance
            if owner is None:
                try:
                    owner = self.app
                except Exception:
                    owner = None
            runtime = WritingHelperRuntime(
                self._scope_service,
                config_provider=functools.partial(_owner_app_config, owner),
                app_instance=owner,
            )
            self._helper_runtime = runtime
            if owner is not None:
                try:
                    owner._writing_helper_runtime = runtime
                except Exception:
                    pass

        self._subscribe_helper_runtime(runtime)
        return runtime

    async def _init_and_refresh_helpers(self) -> None:
        runtime = self._ensure_helper_runtime()
        if runtime is None:
            return
        try:
            await runtime.ensure_initialized()
        except Exception as exc:
            logger.bind(error_type=type(exc).__name__).warning(
                "Writing helper runtime initialization skipped."
            )
            return
        if self.is_mounted and self.session_state.project_id:
            await self._refresh_helper_inbox_now()

    def _clear_helper_state(self) -> None:
        self._helper_refresh_seq += 1
        self._helper_counts = None
        self._helper_jobs = []
        self._helper_target_labels = {}
        self._helper_duplicate_warnings = {}
        self._helper_save_disabled_reasons = {}
        try:
            self._agent_widget().set_inbox_jobs([])
        except NoMatches:
            pass
        self._update_status_strip()

    def _schedule_helper_refresh(self) -> None:
        if not self.is_mounted:
            return
        self.run_worker(
            self._refresh_helper_inbox_now(),
            exclusive=True,
            group="writing-helper-refresh",
            exit_on_error=False,
        )

    async def _refresh_helper_inbox_now(self) -> None:
        source = self.session_state.source
        project_id = self.session_state.project_id
        if not project_id:
            self._clear_helper_state()
            return
        runtime = self._ensure_helper_runtime()
        if runtime is None:
            self._clear_helper_state()
            return

        self._helper_refresh_seq += 1
        seq = self._helper_refresh_seq
        try:
            await runtime.ensure_initialized()
            jobs = await runtime.list_jobs(source=source, project_id=project_id)
        except Exception as exc:
            logger.bind(
                source=source, error_type=type(exc).__name__
            ).warning("Failed to refresh writing helper inbox.")
            return

        if (
            not self.is_mounted
            or seq != self._helper_refresh_seq
            or self.session_state.source != source
            or self.session_state.project_id != project_id
        ):
            return

        from tldw_chatbook.UI.Writing_Modules.writing_helper_models import (
            summarize_helper_counts,
        )

        can_char, can_world, can_cit = self._h.backend_helper_save_capabilities(
            self._scope_service, source
        )
        active_scene_id = self.session_state.scene_id
        active_scene_title = self.session_state.scene_title

        target_labels: dict[str, str] = {}
        save_disabled: dict[str, str] = {}
        dup_warnings: dict[str, str] = {}
        normalized_jobs = [dict(job) for job in (jobs or ())]
        known_scene_ids = self._known_scene_ids()
        ready_entity_jobs: list[dict[str, Any]] = []

        for job in normalized_jobs:
            job_id = str(job.get("id") or "")
            if not job_id:
                continue
            target_labels[job_id] = self._h.compute_helper_target_label(
                job,
                active_scene_id=active_scene_id,
                active_scene_title=active_scene_title,
                known_scene_ids=known_scene_ids,
            )
            disabled_reason = self._h.compute_helper_save_disabled_reason(
                job,
                active_scene_id=active_scene_id,
                can_create_character=can_char,
                can_create_world_info=can_world,
                can_create_citation=can_cit,
                known_scene_ids=known_scene_ids,
            )
            if disabled_reason:
                save_disabled[job_id] = disabled_reason
            elif (
                str(job.get("status") or "").strip().lower() == "ready"
                and str(job.get("kind") or "").strip().lower()
                in {"character", "world_info"}
            ):
                ready_entity_jobs.append(job)

        if ready_entity_jobs:
            dup_warnings = await runtime.check_duplicate_names(ready_entity_jobs)

        if (
            not self.is_mounted
            or seq != self._helper_refresh_seq
            or self.session_state.source != source
            or self.session_state.project_id != project_id
        ):
            return

        self._helper_jobs = normalized_jobs
        self._helper_target_labels = target_labels
        self._helper_save_disabled_reasons = save_disabled
        self._helper_duplicate_warnings = dup_warnings
        self._helper_counts = summarize_helper_counts(normalized_jobs)

        try:
            self._agent_widget().set_inbox_jobs(
                normalized_jobs,
                target_labels=target_labels,
                duplicate_warnings=dup_warnings,
                save_disabled_reasons=save_disabled,
            )
        except NoMatches:
            pass
        self._update_status_strip()

    def _on_helper_runtime_event(
        self, event_kind: str, source: str, project_id: str
    ) -> None:
        del event_kind
        if not self.is_mounted:
            return
        if (
            source != self.session_state.source
            or project_id != self.session_state.project_id
        ):
            return
        self._schedule_helper_refresh()

    def _open_helper_dispatch_modal(self, kind: Any) -> None:
        self._command_state = False
        self._close_leader_if_open()
        project_id = self.session_state.project_id
        if not project_id:
            self._status_notice = "Open or create a project first"
            self._focus_editor_or_fallback()
            return
        runtime = self._ensure_helper_runtime()
        if runtime is None:
            self._status_notice = "Writing helper service unavailable"
            self._focus_editor_or_fallback()
            return

        provider_label, block_reason = runtime.resolve_provider_label()
        try:
            editor = self._editor_widget()
            prose = editor.text
            selected = editor.selected_passage()
            offset = editor.cursor_character_offset()
        except NoMatches:
            prose, selected, offset = "", "", 0

        project = self._h.find_project(self._projects, project_id)
        origin_scene_id = self.session_state.scene_id
        origin_scene_title = (
            self.session_state.scene_title or None if origin_scene_id else None
        )
        origin_chapter_title = (
            self.session_state.chapter_title or None if origin_scene_id else None
        )
        captured_ctx: dict[str, Any] = {
            "source": "server" if self.session_state.source == "server" else "local",
            "project_id": project_id,
            "project_title": str((project or {}).get("title") or "Untitled Project"),
            "project_genre": str((project or {}).get("genre") or "") or None,
            "project_synopsis": str((project or {}).get("synopsis") or "") or None,
            "origin_scene_id": origin_scene_id,
            "origin_scene_title": origin_scene_title,
            "origin_chapter_title": origin_chapter_title,
            "cursor_offset": offset,
            "prose": prose,
            "selected": selected,
        }

        from tldw_chatbook.Widgets.Writing.writing_helper_modals import (
            WritingHelperDispatchModal,
        )

        modal = WritingHelperDispatchModal(
            kind=kind,
            provider_label=provider_label,
            block_reason=block_reason,
            initial_prompt=selected,
            has_active_scene=bool(origin_scene_id),
            initial_sources=self._helper_research_sources,
        )
        self.app.push_screen(
            modal,
            callback=lambda result: self._on_helper_dispatch_submitted(
                kind, captured_ctx, result
            ),
        )

    def _on_helper_dispatch_submitted(
        self,
        kind: Any,
        captured_ctx: dict[str, Any],
        result: Any,
    ) -> None:
        if result is None:
            self._focus_editor_or_fallback()
            return

        if kind == "research":
            self._helper_research_sources = tuple(result.sources)

        from tldw_chatbook.UI.Writing_Modules.writing_helper_models import (
            MAX_HELPER_SCENE_CHARS,
            MAX_HELPER_SELECTION_CHARS,
            WritingHelperRequest,
            truncate_scene_window,
        )

        prose = str(captured_ctx.get("prose") or "")
        offset = int(captured_ctx.get("cursor_offset") or 0)
        bounded_scene = (
            truncate_scene_window(
                prose, cursor_offset=offset, max_chars=MAX_HELPER_SCENE_CHARS
            )
            if prose
            else ""
        )
        bounded_selected = str(captured_ctx.get("selected") or "")[
            :MAX_HELPER_SELECTION_CHARS
        ]
        request = WritingHelperRequest(
            source=captured_ctx["source"],
            project_id=captured_ctx["project_id"],
            project_title=captured_ctx["project_title"],
            project_genre=captured_ctx["project_genre"],
            project_synopsis=captured_ctx["project_synopsis"],
            origin_scene_id=captured_ctx["origin_scene_id"],
            origin_scene_title=captured_ctx["origin_scene_title"],
            origin_chapter_title=captured_ctx["origin_chapter_title"],
            cursor_offset=offset,
            kind=kind,
            prompt=result.prompt,
            scene_excerpt=bounded_scene,
            selected_text=bounded_selected,
            research_sources=(
                tuple(result.sources)
                if kind == "research"
                else self._helper_research_sources
            ),
        )
        # Restore focus straight to editor without leaving Quiet mode or emitting toasts.
        self._focus_editor_or_fallback()
        self.run_worker(
            self._dispatch_helper_request(request),
            exclusive=False,
            group="writing-helper-dispatch",
            exit_on_error=False,
        )

    async def _dispatch_helper_request(self, request: Any) -> None:
        runtime = self._ensure_helper_runtime()
        if runtime is None:
            self._status_notice = "Writing helper service unavailable"
            self._update_status_strip()
            return
        try:
            await runtime.ensure_initialized()
            await runtime.dispatch(request)
        except Exception as exc:
            logger.bind(
                kind=request.kind, error_type=type(exc).__name__
            ).warning("Failed to dispatch writing helper job.")
            self._status_notice = f"Helper failed: {exc}"
            self._update_status_strip()
            return
        if self.is_mounted:
            await self._refresh_helper_inbox_now()

    def _show_agent_panel_for_inbox(self) -> None:
        width = self.size.width if self.size.width > 0 else 120
        narrow = width < self._narrow_width
        eff_outline, eff_agent = self.session_state.effective_rails(width)
        if self.session_state.mode == "quiet":
            self._has_explicit_mode = True
            self.session_state.mode = "workbench"
            if narrow:
                self.session_state.outline_visible = False
                self.session_state.explicit_rail_override = True
            self.session_state.agent_visible = True
        elif not eff_agent:
            if narrow and not self.session_state.explicit_rail_override:
                self.session_state.outline_visible = False
                self.session_state.explicit_rail_override = True
            self.session_state.agent_visible = True
        self._apply_session_classes()

    def _open_helper_inbox(self) -> None:
        self._command_state = False
        self._close_leader_if_open()
        self._show_agent_panel_for_inbox()
        try:
            panel = self._agent_widget()
            panel.set_panel_mode("inbox", focus=True)
        except NoMatches:
            pass
        self._refresh_footer_and_status()
        self._schedule_helper_refresh()

    def on_writing_agent_panel_panel_mode_changed(self, event: Any) -> None:
        event.stop()
        self._refresh_footer_and_status()
        if getattr(event, "mode", None) == "inbox":
            self._schedule_helper_refresh()

    def on_writing_agent_panel_inbox_job_action_requested(self, event: Any) -> None:
        event.stop()
        job_id = str(getattr(event, "job_id", "") or "")
        action = str(getattr(event, "action", "") or "")
        if not job_id or not action:
            return
        if action == "expand":
            cached_job = self._find_helper_job(job_id)
            if cached_job is not None:
                self._open_helper_review_modal(
                    cached_job,
                    duplicate_warning=self._helper_duplicate_warnings.get(job_id),
                )
                return
        self.run_worker(
            self._handle_inbox_action(job_id, action),
            exclusive=False,
            group="writing-helper-action",
            exit_on_error=False,
        )

    def _find_helper_job(self, job_id: str) -> dict[str, Any] | None:
        for job in self._helper_jobs:
            if str(job.get("id") or "") == job_id:
                return job
        return None

    def _open_helper_review_modal(
        self,
        job: Mapping[str, Any],
        *,
        duplicate_warning: str | None = None,
    ) -> None:
        job_id = str(job.get("id") or "")
        known_scene_ids = self._known_scene_ids()
        target_label = self._helper_target_labels.get(
            job_id
        ) or self._h.compute_helper_target_label(
            job,
            active_scene_id=self.session_state.scene_id,
            active_scene_title=self.session_state.scene_title,
            known_scene_ids=known_scene_ids,
        )
        can_char, can_world, can_cit = self._h.backend_helper_save_capabilities(
            self._scope_service,
            str(job.get("source") or self.session_state.source),
        )
        save_disabled_reason = self._helper_save_disabled_reasons.get(job_id)
        if save_disabled_reason is None:
            save_disabled_reason = self._h.compute_helper_save_disabled_reason(
                job,
                active_scene_id=self.session_state.scene_id,
                can_create_character=can_char,
                can_create_world_info=can_world,
                can_create_citation=can_cit,
                known_scene_ids=known_scene_ids,
            )

        from tldw_chatbook.Widgets.Writing.writing_helper_modals import (
            WritingHelperReviewModal,
        )

        modal = WritingHelperReviewModal(
            job=job,
            target_label=target_label,
            duplicate_name_warning=duplicate_warning,
            save_disabled_reason=save_disabled_reason,
        )
        self.app.push_screen(
            modal,
            callback=lambda result: self._on_helper_review_modal_dismissed(
                job_id, result
            ),
        )

    def _on_helper_review_modal_dismissed(self, job_id: str, action: Any) -> None:
        if action is None:
            try:
                panel = self._agent_widget()
            except NoMatches:
                panel = None
            eff_agent = self.session_state.effective_rails(
                self._current_viewport_width()
            )[1]
            if (
                panel is not None
                and self.session_state.mode == "workbench"
                and eff_agent
                and panel.active_sub_zone() != "agent"
            ):
                panel.set_panel_mode("inbox", focus=True)
                self._refresh_footer_and_status()
            else:
                self._focus_editor_or_fallback()
            return
        self.run_worker(
            self._handle_inbox_action(
                job_id,
                action.action,
                override_name=action.override_name,
                from_review_modal=True,
            ),
            exclusive=False,
            group="writing-helper-action",
            exit_on_error=False,
        )

    @staticmethod
    def _format_inbox_action_error(prefix: str, exc: Exception) -> str:
        detail = " ".join(str(exc).split())[:100].strip()
        return f"{prefix}: {detail}" if detail else prefix

    async def _handle_inbox_action(
        self,
        job_id: str,
        action: str,
        *,
        override_name: str | None = None,
        from_review_modal: bool = False,
    ) -> None:
        runtime = self._ensure_helper_runtime()
        if runtime is None:
            return
        job = self._find_helper_job(job_id)
        if job is None and self._scope_service is not None:
            try:
                job = await self._scope_service.get_helper_job(job_id)
            except Exception as exc:
                logger.bind(
                    job_id=job_id, error_type=type(exc).__name__
                ).warning("Could not load writing helper job.")
                return
        if job is None:
            return

        kind = str(job.get("kind") or "custom").strip().lower()
        status = str(job.get("status") or "").strip().lower()

        if action == "expand":
            try:
                dup_warning = self._helper_duplicate_warnings.get(job_id)
                if (
                    dup_warning is None
                    and status == "ready"
                    and kind in {"character", "world_info"}
                ):
                    dup_warning = await runtime.check_duplicate_name(job)
                self._open_helper_review_modal(job, duplicate_warning=dup_warning)
            except Exception as exc:
                logger.bind(
                    action=action, job_id=job_id, error_type=type(exc).__name__
                ).warning("Could not expand writing helper job.")
                self._status_notice = self._format_inbox_action_error(
                    "Expand failed", exc
                )
                self._update_status_strip()
                await self._refresh_helper_inbox_now()
            return

        if action == "copy":
            from tldw_chatbook.UI.Writing_Modules.writing_helper_models import (
                format_helper_copy_text,
            )

            copy_text = format_helper_copy_text(job)
            if self._copy_text_to_clipboard(copy_text):
                self._status_notice = "Copied to clipboard"
                self._update_status_strip()
            return

        if action == "save":
            try:
                if (
                    not from_review_modal
                    and override_name is None
                    and status == "ready"
                    and kind in {"character", "world_info"}
                ):
                    dup_warning = await runtime.check_duplicate_name(job)
                    if dup_warning:
                        self._helper_duplicate_warnings[job_id] = dup_warning
                        self._open_helper_review_modal(
                            job, duplicate_warning=dup_warning
                        )
                        return
                result = await runtime.save_job(
                    job_id,
                    override_name=override_name,
                    fallback_scene_id=self.session_state.scene_id,
                )
                notice = self._h.helper_save_status_notice(kind, result)
                if notice:
                    self._status_notice = notice
            except Exception as exc:
                logger.bind(
                    action=action, job_id=job_id, error_type=type(exc).__name__
                ).warning("Could not save writing helper job.")
                self._status_notice = self._format_inbox_action_error(
                    "Save failed", exc
                )
            self._update_status_strip()
            await self._refresh_helper_inbox_now()
            return

        if action == "retry":
            try:
                await runtime.retry(job_id)
            except Exception as exc:
                logger.bind(
                    job_id=job_id, error_type=type(exc).__name__
                ).warning("Could not retry writing helper job.")
                self._status_notice = f"Retry failed: {exc}"
            else:
                self._status_notice = "Retrying helper"
            await self._refresh_helper_inbox_now()
            return

        if action == "cancel":
            try:
                if await runtime.cancel(job_id):
                    self._status_notice = "Helper cancelled"
            except Exception as exc:
                logger.bind(
                    action=action, job_id=job_id, error_type=type(exc).__name__
                ).warning("Could not cancel writing helper job.")
                self._status_notice = self._format_inbox_action_error(
                    "Cancel failed", exc
                )
            self._update_status_strip()
            await self._refresh_helper_inbox_now()
            return

        if action == "mark_done":
            try:
                await runtime.mark_done(job_id)
            except Exception as exc:
                logger.bind(
                    job_id=job_id, error_type=type(exc).__name__
                ).warning("Could not mark writing helper job done.")
                self._status_notice = f"Action failed: {exc}"
            else:
                self._status_notice = "Marked done"
            await self._refresh_helper_inbox_now()
            return

        if action == "discard":
            try:
                await runtime.discard(job_id)
            except Exception as exc:
                logger.bind(
                    action=action, job_id=job_id, error_type=type(exc).__name__
                ).warning("Could not discard writing helper job.")
                self._status_notice = self._format_inbox_action_error(
                    "Discard failed", exc
                )
            else:
                self._status_notice = "Helper discarded"
            self._update_status_strip()
            await self._refresh_helper_inbox_now()
            return

        if action == "delete":
            try:
                if await runtime.delete_saved(job_id):
                    self._status_notice = "Helper deleted"
            except Exception as exc:
                logger.bind(
                    action=action, job_id=job_id, error_type=type(exc).__name__
                ).warning("Could not delete writing helper job.")
                self._status_notice = self._format_inbox_action_error(
                    "Delete failed", exc
                )
            self._update_status_strip()
            await self._refresh_helper_inbox_now()
            return

    def _restore_focus(self, target: str) -> None:
        if target == "outline" and self.session_state.mode == "workbench":
            try:
                self._outline_widget().focus()
                self._refresh_footer_and_status()
                return
            except NoMatches:
                pass
        self._focus_editor_or_fallback()
