"""Unified Browse/Edit/Improve/Recipe shell for Console prompts."""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.events import DescendantFocus
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, Checkbox, Input, Select, Static, TextArea
from textual.worker import Worker, WorkerState

from tldw_chatbook.Prompt_Management.prompt_artifact_codec import (
    decode_prompt_artifact,
    deserialize_definition,
)
from tldw_chatbook.Prompt_Management.prompt_artifact_models import (
    BlockArtifactDefinition,
    DecodedPromptArtifact,
    blank_recipe,
    outcome_first_recipe,
)
from tldw_chatbook.Prompt_Management.prompt_legacy_decomposer import (
    decompose_legacy_lanes,
)
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin
from tldw_chatbook.Widgets.Prompts.prompt_block_editor import (
    RECIPE_MAPPED_CONTEXT_BLOCKED_COPY,
    PromptBlockEditor,
)
from tldw_chatbook.Widgets.Prompts.prompt_block_editor_state import (
    PromptBlockEditorState,
    set_artifact_type,
)

from .console_composer_bar import ComposerDraftSnapshot
from .console_prompt_improve_view import (
    SYSTEM_ANALYSIS_ABSENT_DISCLOSURE,
    SYSTEM_ANALYSIS_ABSENT_TOOLTIP,
    SYSTEM_ANALYSIS_DISCLOSURE,
    SYSTEM_ANALYSIS_LABEL,
    ConsolePromptImprovementContext,
    ConsolePromptImproveView,
    improvement_provider_summary,
)
from .console_prompt_mixins_view import ConsolePromptMixinsView
from .console_prompts_browse import ConsolePromptsBrowse
from .console_prompts_state import (
    ConsolePromptsState,
    PromptBrowseResult,
    PromptModalMode,
    PromptSource,
)

if TYPE_CHECKING:
    from .console_prompt_draft_editor import ConsolePromptDraftEditor

_PER_PAGE = 10
_OUTCOME_FIRST_OPTIONAL_BLOCK_IDS = frozenset(
    {
        "role",
        "personality",
        "collaboration-style",
        "success-criteria",
        "stop-rules",
    }
)


@dataclass(frozen=True)
class ConsolePromptsResult:
    """One host-owned, all-or-nothing prompt application request."""

    kind: Literal["apply"]
    composer_snapshot: ComposerDraftSnapshot = field(repr=False)
    user_text: str | None = field(repr=False)
    system_text: str | None = field(repr=False)
    apply_user: bool
    apply_system: bool
    captured_system_fingerprint: str | None = field(repr=False)


@dataclass(frozen=True)
class ConsoleRecipeApplyGuard:
    """Captured Recipe identity paired with a manual editor application."""

    recipe_source: PromptSource | None
    recipe_source_id: str
    recipe_version: int
    recipe_definition: BlockArtifactDefinition = field(repr=False)
    recipe_fingerprint: str = field(repr=False)
    provider_resolution: Any | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ConsoleSavedPromptApplyGuard:
    """Captured saved Prompt identity paired with its editor application."""

    source: PromptSource
    prompt_source_id: str
    prompt_version: int | None
    prompt_definition: BlockArtifactDefinition = field(repr=False)
    prompt_fingerprint: str = field(repr=False)
    record_usage: bool
    provider_resolution: Any | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ConsolePromptsApplyOutcome:
    """Host coordinator result returned before the modal may dismiss."""

    kind: Literal["applied", "persistence_failed", "stale"]
    user_message: str = ""


def _definition_mapping(definition: BlockArtifactDefinition) -> dict[str, Any]:
    return {
        "kind": definition.kind,
        "schema_version": definition.schema_version,
        "lanes": [
            {
                "id": lane.id,
                "blocks": [
                    {
                        "id": block.id,
                        "title": block.title,
                        "syntax": block.syntax,
                        "content": block.content,
                        **(
                            {"xml_tag": block.xml_tag}
                            if block.xml_tag is not None
                            else {}
                        ),
                        **(
                            {"mapping_hint": block.mapping_hint}
                            if block.mapping_hint is not None
                            else {}
                        ),
                    }
                    for block in lane.blocks
                ],
            }
            for lane in definition.lanes
        ],
    }


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _fingerprint_definition(definition: BlockArtifactDefinition) -> str:
    """Import the Task 11 fingerprint lazily to avoid the Console package cycle."""
    from tldw_chatbook.Prompt_Management.prompt_improvement_models import (
        fingerprint_block_definition,
    )

    return fingerprint_block_definition(definition)


def _record_identifier(record: Mapping[str, Any]) -> str:
    value = (
        record.get("source_id")
        or record.get("id")
        or record.get("uuid")
        or record.get("name", "")
    )
    if value in (None, ""):
        raise ValueError("Prompt detail has no source identity.")
    return str(value)


def _record_version(record: Mapping[str, Any]) -> int | None:
    value = record.get("version", record.get("optimistic_version"))
    return value if type(value) is int else None


def _saved_record_identifier(record: Mapping[str, Any]) -> str:
    """Return a durable identity from a normalized save response."""
    value = record.get("source_id") or record.get("id") or record.get("uuid")
    if value in (None, ""):
        raise ValueError("Saved Prompt response has no durable identity.")
    return str(value)


class ConsolePromptsModal(
    SafeModalDismissMixin, ModalScreen[ConsolePromptsResult | None]
):
    """One responsive modal shell with internal prompt-workbench modes."""

    CSS_PATH = (
        Path(__file__).resolve().parents[2]
        / "css"
        / "screen_modal_console_prompts.tcss"
    )
    MODES = ("browse", "edit", "improve", "recipe", "draft_edit", "mixins")

    DEFAULT_CSS = """
    ConsolePromptsModal { align: center middle; }
    #console-prompts-modal {
        width: 90%; max-width: 104; height: 90%; max-height: 95%;
        min-width: 40; min-height: 18; border: tall $surface-lighten-1;
        background: $panel;
    }
    #console-prompts-header { width: 100%; height: auto; min-height: 2; }
    #console-prompts-title { text-style: bold; color: $text; }
    #console-prompts-location { color: $text-muted; }
    #console-prompts-body { width: 100%; height: 1fr; min-height: 0; }
    #console-prompts-recipe-scroll { width: 100%; height: 1fr; }
    #console-prompts-persistence-retry { display: none; }
    #console-prompts-footer { width: 100%; height: 3; align: right middle; }
    #console-prompts-dirty-guard {
        display: none; width: 100%; height: auto; padding: 1;
        border: round $warning; background: $warning 10%;
    }
    #console-prompts-dirty-guard.visible { display: block; }
    #console-mixins-library-controls { width: 100%; height: auto; }
    .console-mixins-bar { width: 100%; height: 1; min-height: 1; }
    .console-mixins-bar > Input,
    .console-mixins-bar > Select { width: 1fr; height: 1; min-height: 1; }
    .console-mixins-bar > Button {
        width: auto; min-width: 0; height: 1; min-height: 1; margin-left: 1;
    }
    #console-mixins-page {
        width: 1fr; height: 1; content-align: center middle; color: $text-muted;
    }
    """

    BINDINGS = [("escape", "request_safe_cancel", "Close")]
    SAFE_MODAL_CONTENT = "#console-prompts-modal"

    def __init__(
        self,
        *,
        capabilities: Callable[[str], Any],
        list_page: Callable[[str, int], Any],
        search: Callable[[str, str], Any],
        detail: Callable[[str, str], Any],
        save: Callable[..., Any],
        improve_unavailable_reason: str = "",
        configure_provider: Callable[[], Any] | None = None,
        improvement_context: ConsolePromptImprovementContext | Any | None = None,
        initial_mode: Literal["browse", "improve", "mixins"] = "browse",
        mixin_flow: Any | None = None,
        activate_improvement_context: Callable[[], Any] | None = None,
        capture_manual_resolution: Callable[[], Any] | None = None,
        build_improvement_snapshot: Callable[..., Any] | None = None,
        improve: Callable[[Any], Any] | None = None,
        validate_improvement: Callable[[Any, str], Any] | None = None,
        apply_improvement_result: Callable[[ConsolePromptsResult, Any], Any]
        | None = None,
        retry_improvement_persistence: Callable[[ConsolePromptsResult], Any]
        | None = None,
        open_library_prompt: Callable[[PromptSource, str], Any] | None = None,
        update_draft: Callable[..., Any] | None = None,
        delete_draft: Callable[..., Any] | None = None,
        insert_draft: Callable[[str], Any] | None = None,
        list_draft_collections: Callable[[], Any] | None = None,
        assign_draft_collection: Callable[..., Any] | None = None,
        initial_source: PromptSource = "local",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._mixin_generation = 0
        self._mixin_flow = mixin_flow
        self._mixin_save_worker = None
        # A leave held for an in-flight save, with the editor draft it saw.
        self._mixin_leave_after_save: tuple[Callable[[], Any], Any] | None = None
        self._capabilities = capabilities
        self._list_page = list_page
        self._search = search
        self._detail = detail
        self._save = save
        self._improve_unavailable_reason = improve_unavailable_reason.strip()
        self._configure_provider = configure_provider
        self._improvement_context = improvement_context
        self._activate_improvement_context = activate_improvement_context
        self._capture_manual_resolution = capture_manual_resolution
        self._build_improvement_snapshot = build_improvement_snapshot
        self._improve = improve
        self._validate_improvement = validate_improvement
        self._apply_improvement_result = apply_improvement_result
        self._retry_improvement_persistence = retry_improvement_persistence
        self._open_library_prompt = open_library_prompt
        self._update_draft = update_draft
        self._delete_draft = delete_draft
        self._insert_draft = insert_draft
        self._list_draft_collections = list_draft_collections
        self._assign_draft_collection = assign_draft_collection
        if initial_mode not in {"browse", "improve", "mixins"}:
            raise ValueError(f"Unsupported initial Prompt mode: {initial_mode}")
        if initial_source not in {"local", "server", "draft_shelf"}:
            raise ValueError(f"Unsupported initial Prompt source: {initial_source}")
        self.state = ConsolePromptsState(
            mode_stack=(initial_mode,), source=initial_source
        )
        self.browse_result = PromptBrowseResult(
            source=initial_source, items=(), page=1, total_pages=1, total_items=0
        )
        self._capabilities_by_source: dict[str, object] = {}
        self._debounce_timer: Timer | None = None
        self._editor_state: PromptBlockEditorState | None = None
        self._selected_record: Mapping[str, Any] | None = None
        self._draft_collection_options: tuple[tuple[str, int], ...] = ()
        self._decoded: DecodedPromptArtifact | None = None
        self._compatibility_state = ""
        self._request_counter = 0
        self._active_request_id: str | None = None
        self._apply_in_progress = False
        self._improvement_worker: Any | None = None
        self._activation_counter = 0
        self._active_activation_id: str | None = None
        self._activation_worker: Any | None = None
        self._pending_activation_mode: Literal["auto", "review", "recipe"] | None = None
        recovery = str(getattr(improvement_context, "unavailable_recovery", "provider"))
        self._improve_recovery: Literal["provider", "draft", "reopen"]
        if recovery == "draft":
            self._improve_recovery = "draft"
        elif recovery == "reopen":
            self._improve_recovery = "reopen"
        else:
            self._improve_recovery = "provider"
        self._last_improvement_mode: Literal["auto", "review", "recipe"] | None = None
        self._captured_improvement_request: Any | None = None
        self._pending_persistence_result: ConsolePromptsResult | None = None
        self._recipe_source_id = "builtin:outcome-first"
        self._recipe_source: PromptSource | None = None
        self._recipe_version = 0
        self._recipe_definition: BlockArtifactDefinition | None = None
        self._recipe_source_fingerprint: str | None = None
        self._recipe_selecting = False
        self._saved_recipe_library_target: tuple[PromptSource, str] | None = None
        self._manual_apply_resolution: Any | None = None
        self._include_system_context = bool(
            getattr(improvement_context, "current_system_prompt", "")
        )

    def compose(self) -> ComposeResult:
        with Vertical(id="console-prompts-modal"):
            with Vertical(id="console-prompts-header"):
                yield Static(
                    "Prompt Workbench", id="console-prompts-title", markup=False
                )
                yield Static(
                    self._location_copy(self.state.mode),
                    id="console-prompts-location",
                    markup=False,
                )
            with Vertical(id="console-prompts-body"):
                yield (
                    self._improve_widget()
                    if self.state.mode == "improve"
                    else Static("Loading mix-ins…")
                    if self.state.mode == "mixins"
                    else self._browse_widget()
                )
            with Vertical(id="console-prompts-dirty-guard"):
                yield Static(
                    "Unsaved changes would be lost. Keep editing, or discard them and go back.",
                    markup=False,
                )
                with Horizontal():
                    yield Button("Keep editing", id="console-prompts-keep-editing")
                    yield Button("Discard changes", id="console-prompts-discard")
            with Horizontal(id="console-prompts-footer"):
                yield Button("Back", id="console-prompts-back")
                yield Button("Close", id="console-prompts-close")

    def _mixin_enabled_count(self) -> int | None:
        if self._mixin_flow is None:
            return None
        try:
            return sum(
                row.enabled
                for row in self._mixin_flow.service.preferences(
                    self._mixin_flow.session_id
                ).entries
            )
        except Exception:  # noqa: BLE001 - unavailable choices must not masquerade as empty.
            return None

    def _mixin_ui_current(self, generation: int, view=None) -> bool:
        if (
            not self.is_mounted
            or self.state.mode != "mixins"
            or self._mixin_generation != generation
        ):
            return False
        views = self.query(ConsolePromptMixinsView)
        return view is None or bool(views and views.first() is view)

    @staticmethod
    def _mixin_editor_snapshot(view):
        editors = view.query("PromptMixinEditor") if view is not None else ()
        editor = editors.first() if editors else None
        return editor, editor.read_draft() if editor is not None else None

    async def _refresh_mixins(self, *, query=None, page=None):
        if self.state.mode != "mixins" or not self.is_mounted:
            return None
        views = self.query(ConsolePromptMixinsView)
        prior_view = views.first() if views else None
        if prior_view is not None and prior_view.dirty:
            return None
        self._mixin_generation += 1
        generation = self._mixin_generation
        editor_snapshot = self._mixin_editor_snapshot(prior_view)
        body = self.query_one("#console-prompts-body", Vertical)
        try:
            projection = await self._mixin_flow.project(query=query, page=page)
        except Exception:  # noqa: BLE001 - stale ownership cannot mutate another chat.
            if (
                not self._mixin_ui_current(generation, prior_view)
                or self._mixin_editor_snapshot(prior_view) != editor_snapshot
            ):
                return None
            await body.remove_children()
            if self._mixin_ui_current(generation):
                await body.mount(
                    Static(
                        "Mix-ins unavailable or chat changed. Close and reopen Prompts.",
                        markup=False,
                    )
                )
            return None
        if (
            not self._mixin_ui_current(generation, prior_view)
            or self._mixin_editor_snapshot(prior_view) != editor_snapshot
        ):
            return None
        await body.remove_children()
        if not self._mixin_ui_current(generation):
            return None
        view = ConsolePromptMixinsView(projection)
        await body.mount(view)
        return view if self._mixin_ui_current(generation, view) else None

    @on(ConsolePromptsBrowse.MixinsRequested)
    def _open_mixins(self) -> None:
        self.run_worker(
            self.enter_mode("mixins"), exclusive=True, group="console-mixins"
        )

    @on(ConsolePromptMixinsView.BrowseRequested)
    async def _mixins_browse(self) -> None:
        if self._holds_dirty_edit():
            self._show_dirty_guard()
            return
        if self._defer_mixin_leave(self._mixins_browse):
            return
        await self.enter_mode("browse")
        await self.reload_browse()

    @on(ConsolePromptMixinsView.RefreshRequested)
    def _mixins_refresh(self, event) -> None:
        if self._holds_dirty_edit():
            self._show_dirty_guard()
            return
        if self._mixin_save_in_flight():
            self._show_mixin_saving()
            return
        self.run_worker(
            self._refresh_mixins(query=event.query, page=event.page),
            exclusive=True,
            group="console-mixins",
        )

    @on(ConsolePromptMixinsView.IntentRequested)
    def _mixins_intent(self, event) -> None:
        dirty = self._holds_dirty_edit()
        if dirty or self._mixin_save_in_flight():
            views = self.query(ConsolePromptMixinsView)
            if views:
                self._restore_mixin_enabled(views.first())
            if dirty:
                self._show_dirty_guard()
            else:
                self._show_mixin_saving()
            return
        self.run_worker(
            self._apply_mixin_intent(event.intent),
            exclusive=True,
            group="console-mixins",
        )

    async def _apply_mixin_intent(self, intent) -> None:
        views = self.query(ConsolePromptMixinsView)
        if not self._mixin_ui_current(self._mixin_generation) or not views:
            return
        view = views.first()
        generation = self._mixin_generation
        editor_snapshot = self._mixin_editor_snapshot(view)
        try:
            if intent.action == "inspect":
                record, definition = await self._mixin_flow.inspect(intent)
                if (
                    not self._mixin_ui_current(generation, view)
                    or self._mixin_editor_snapshot(view) != editor_snapshot
                ):
                    return
                self._mixin_editor_intent = intent
                await view.show_editor(
                    record,
                    definition,
                    is_current=lambda: self._mixin_ui_current(generation, view),
                )
                return
            await self._mixin_flow.apply(intent)
            if not self._mixin_ui_current(generation, view):
                return
            self._restore_mixin_enabled(view)
            refreshed = await self._refresh_mixins()
            if refreshed is None:
                return
            projection = refreshed.projection
            index = next(
                (
                    i
                    for i, row in enumerate(projection.preferences.entries)
                    if row.source == intent.source
                ),
                None,
            )
            if index is not None:
                self._focus_widget(f"console-mixin-enabled-{index}")
            else:
                self._focus_widget("console-mixins-library")
        except Exception:  # noqa: BLE001 - show bounded recovery without source text.
            if not self._mixin_ui_current(generation, view):
                return
            self._restore_mixin_enabled(view)
            view.show_status(
                "Mix-in unavailable or choices changed. Close and reopen Prompts to retry."
            )

    def _restore_mixin_enabled(self, view) -> None:
        session = self._mixin_flow.service.store._sessions.get(
            view.projection.session_id
        )
        if (
            session is not None
            and session.incarnation_id == view.projection.incarnation_id
        ):
            preferences = session.prompt_mixin_preferences.preferences
            if preferences is not None:
                view.restore_enabled(preferences)

    def _mixin_save_in_flight(self) -> bool:
        """Whether a mix-in Save is still running (TASK-38686).

        Its write runs in a thread. Save, Preview, Refresh and every mix-in
        intent (add, toggle, move, remove, inspect) start exclusive
        "console-mixins" workers, which would cancel it after the write lands
        and skip the preference reconcile and the editor's saved state.
        """
        worker = self._mixin_save_worker
        return worker is not None and not worker.is_finished

    def _show_mixin_saving(self) -> None:
        views = self.query(ConsolePromptMixinsView)
        if views:
            views.first().show_status("Saving Library changes…")

    def _defer_mixin_leave(self, leave: Callable[[], Any]) -> bool:
        """Hold a leave from Mix-ins until its save finishes (TASK-38748).

        Dismissing the modal cancels its workers, and reopening Mix-ins from
        Browse starts an exclusive one; either would cancel the save after
        its write lands.
        """
        if not self._mixin_save_in_flight():
            return False
        self._mixin_leave_after_save = (leave, self._mixin_draft())
        self._show_mixin_saving()
        return True

    def _mixin_draft(self) -> Any:
        views = self.query(ConsolePromptMixinsView)
        return self._mixin_editor_snapshot(views.first() if views else None)[1]

    async def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        if event.worker is self._mixin_save_worker and event.worker.is_finished:
            from tldw_chatbook.Widgets.quit_while_working import forget_quit_refusal

            forget_quit_refusal(self)
            await self._finish_mixin_leave()

    def on_screen_resume(self) -> None:
        if self._mixin_leave_after_save is not None:
            self.call_next(self._finish_mixin_leave)

    async def _finish_mixin_leave(self) -> None:
        """Run a held leave once its save succeeded; StateChanged and resume both call it."""
        worker = self._mixin_save_worker
        if worker is None or not worker.is_finished:
            return
        if worker.state is not WorkerState.SUCCESS or worker.result is not True:
            # A failed save keeps the edit and its failure copy on screen.
            self._mixin_leave_after_save = None
            return
        # Covered (Ctrl+Q's question): keep the leave for on_screen_resume.
        if self.app.screen is not self:
            return
        pending, self._mixin_leave_after_save = self._mixin_leave_after_save, None
        if pending is None:
            return
        leave, draft = pending
        current = self._mixin_draft()
        if current is not None and current != draft:
            return  # typed after the leave: the newer text wins
        await _maybe_await(leave())

    @on(ConsolePromptMixinsView.SaveRequested)
    def _mixins_save(self) -> None:
        if not self._mixin_save_in_flight():
            self._mixin_save_worker = self.run_worker(
                self._save_mixin_editor(), exclusive=True, group="console-mixins"
            )
        self._show_mixin_saving()

    async def _save_mixin_editor(self) -> bool:
        """Save the open mix-in editor; True once the editor holds the saved record."""
        from ..Prompts.prompt_mixin_editor import PromptMixinEditor

        views = self.query(ConsolePromptMixinsView)
        if not self._mixin_ui_current(self._mixin_generation) or not views:
            return False
        view = views.first()
        generation = self._mixin_generation
        editor = view.query_one(PromptMixinEditor)
        submitted = editor.read_draft()
        intent = self._mixin_editor_intent
        try:
            saved = await self._mixin_flow.save(
                intent, view.editor_record, editor.read_name(), editor.read_definition()
            )
            if (
                not self._mixin_ui_current(generation, view)
                or self._mixin_editor_snapshot(view)[0] is not editor
            ):
                return False
            view.editor_record = saved
            view.editor_initial = submitted
            preferences = self._mixin_flow.service.preferences(intent.session_id)
            self._mixin_editor_intent = replace(intent, revision=preferences.revision)
            if editor.read_draft() != submitted:
                view.show_status(
                    "Earlier Library edit saved. Newer changes are kept and unsaved; Save Library changes to keep them."
                )
                return True
            await self._refresh_mixins()
            return True
        except Exception:  # noqa: BLE001 - validation/conflict keeps the dirty draft.
            if (
                not self._mixin_ui_current(generation, view)
                or self._mixin_editor_snapshot(view)[0] is not editor
            ):
                return False
            view.show_status(
                "Library changes were not saved. Check Name and Instructions, or reopen after a source/version change. Your edit is kept."
            )
            return False

    @on(ConsolePromptMixinsView.PreviewRequested)
    def _mixins_preview(self) -> None:
        if self._mixin_save_in_flight():
            self._show_mixin_saving()
            return
        self.run_worker(self._preview_mixins(), exclusive=True, group="console-mixins")

    async def _preview_mixins(self) -> None:
        views = self.query(ConsolePromptMixinsView)
        if not self._mixin_ui_current(self._mixin_generation) or not views:
            return
        view = views.first()
        generation = self._mixin_generation
        try:
            snapshot, payload = await self._mixin_flow.preview(view.intent("inspect"))
            if not self._mixin_ui_current(generation, view):
                return
            text = "\n\n".join(
                f"{item.definition.placement.title()} · {item.name} · v{item.record_version}\n{item.definition.body}"
                for item in (snapshot.items if snapshot is not None else ())
            )
            if payload is not None:
                import json

                text += "\n\nExact next-send preview\n" + json.dumps(
                    payload.next_send_payload, ensure_ascii=False, indent=2
                )
            previews = view.query("#console-mixins-preview-content")
            if previews:
                previews.first(Static).update(
                    text or "No mix-ins. The original payload is unchanged."
                )
        except Exception:  # noqa: BLE001 - preview never publishes selection facts.
            if not self._mixin_ui_current(generation, view):
                return
            view.show_status(
                "Next send mix-ins unavailable. Disable or remove unavailable selections, then preview again."
            )

    def _browse_widget(self) -> ConsolePromptsBrowse:
        return ConsolePromptsBrowse(
            source=self.state.source,
            query=self.state.query,
            page=self.state.page,
            improve_unavailable_reason=self._improve_unavailable_reason,
            can_configure_provider=self._can_offer_provider_recovery(),
            manual_improve_available=self._improvement_context is not None,
            mixin_count=self._mixin_enabled_count(),
            id="console-prompts-browse",
        )

    def on_mount(self) -> None:
        self._apply_in_progress = False
        self._set_responsive(self.app.size.width, self.app.size.height)
        if self.state.mode == "mixins":
            self.run_worker(
                self._refresh_mixins(), exclusive=True, group="console-mixins"
            )
        elif self.state.mode == "browse":
            self.run_worker(
                self.reload_browse(),
                exclusive=False,
                group=f"console-prompts-load-{id(self)}",
            )
            self.call_after_refresh(self._browse_widget_focus_search)
        else:
            self._sync_improve_gates()
            if self._improve_unavailable_reason:
                self._set_improvement_status(self._improve_unavailable_reason)
            self.call_after_refresh(
                self._focus_widget,
                self._improve_initial_focus_id(),
            )

    def on_resize(self, event: Any) -> None:
        self._set_responsive(event.size.width, event.size.height)

    def on_unmount(self) -> None:
        self._mixin_generation += 1
        if self._debounce_timer is not None:
            self._debounce_timer.stop()
        self._recipe_selecting = False
        self._cancel_improvement_activation()
        if self._active_request_id is not None:
            self._active_request_id = None
            worker = self._improvement_worker
            if worker is not None:
                worker.cancel()
        self.call_after_refresh(self._restore_composer_focus)

    def _set_responsive(self, width: int, height: int) -> None:
        narrow = width < 96 or height < 30
        short = height < 30
        self.set_class(narrow, "-narrow")
        self.set_class(short, "-short")
        if not self.is_mounted:
            return
        try:
            header = self.query_one("#console-prompts-header")
            header.styles.margin = (0, 0, 0, 0) if short else None
        except NoMatches:
            pass
        try:
            footer = self.query_one("#console-prompts-footer")
            footer.styles.height = 2 if short else None
            footer.styles.min_height = 2 if short else None
            for button in footer.query(Button):
                button.styles.height = 1 if short else None
                button.styles.min_height = 1 if short else None
        except NoMatches:
            pass
        for browse in self.query(ConsolePromptsBrowse):
            browse.apply_compact_layout(short=short, keep_horizontal=width >= 60)

    def _restore_composer_focus(self) -> None:
        for screen in reversed(tuple(self.app.screen_stack)):
            try:
                composer = screen.query_one("#console-native-composer")
            except NoMatches:
                continue
            composer.can_focus = True
            composer.focus()
            return

    def _remember_current_focus(self) -> None:
        focused = self.app.focused
        widget_id = getattr(focused, "id", None)
        if widget_id:
            self.state = self.state.remember_focus(self.state.mode, widget_id)

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        widget_id = event.widget.id
        if (
            self.state.mode == "draft_edit"
            and widget_id != "console-prompt-draft-delete"
        ):
            self._reset_draft_delete_confirmation()
        if not widget_id:
            return
        try:
            body = self.query_one("#console-prompts-body", Vertical)
        except NoMatches:
            return
        if body in event.widget.ancestors:
            self.state = self.state.remember_focus(self.state.mode, widget_id)

    def _focus_widget(self, widget_id: str | None) -> None:
        if not widget_id:
            return
        try:
            widget = self.query_one(f"#{widget_id}")
        except NoMatches:
            return
        widget.focus()
        widget.scroll_visible(animate=False, immediate=True)

    async def enter_mode(
        self, mode: PromptModalMode, *, focus_id: str | None = None
    ) -> bool:
        if mode not in self.MODES:
            raise ValueError(f"Unsupported prompt modal mode: {mode}")
        if self._recipe_selecting and self.state.mode == "browse" and mode != "browse":
            self._recipe_selecting = False
        self._remember_current_focus()
        self.state = self.state.enter_mode(mode)
        entered_state = self.state
        await self._mount_mode(mode)
        if not self.is_mounted or self.state is not entered_state:
            return False
        self._reset_persistence_retry()
        self.call_after_refresh(
            self._focus_widget,
            focus_id or self.state.focus_for(mode),
        )
        return True

    async def _back_internal(self, *, discard: bool = False) -> None:
        if self._apply_in_progress:
            return
        self._cancel_improvement_activation()
        self._reset_persistence_retry()
        if self._active_request_id is not None:
            self._cancel_improvement()
            return
        if self._recipe_selecting and self.state.mode == "browse":
            self._recipe_selecting = False
        if self._holds_dirty_edit() and not discard:
            self._show_dirty_guard()
            return
        if self._defer_mixin_leave(lambda: self._back_internal(discard=discard)):
            return
        if len(self.state.mode_stack) == 1:
            self.dismiss(None)
            return
        self._remember_current_focus()
        previous = self.state.mode_stack[-2]
        focus_id = self.state.focus_for(previous)
        self.state = self.state.go_back()
        await self._mount_mode(previous)
        self.call_after_refresh(self._focus_widget, focus_id)

    async def _mount_mode(self, mode: PromptModalMode) -> None:
        self._mixin_generation += 1
        body = self.query_one("#console-prompts-body", Vertical)
        await body.remove_children()
        self.query_one("#console-prompts-location", Static).update(
            self._location_copy(mode)
        )
        if mode == "mixins":
            await self._refresh_mixins()
        elif mode == "browse":
            browse = self._browse_widget()
            await body.mount(browse)
            browse.apply_compact_layout(
                short=self.app.size.height < 30,
                keep_horizontal=self.app.size.width >= 60,
            )
            await browse.show_result(self.browse_result, query=self.state.query)
        elif mode == "edit":
            if self._editor_state is not None:
                if self._decoded is not None and self._decoded.compatibility_stale:
                    await body.mount(
                        Static(
                            "Saved compiled text differs from the blocks. The block definition is authoritative; Saving repairs the compiled System and User fields.",
                            id="console-prompts-compatibility-stale",
                            markup=False,
                        )
                    )
                await body.mount(
                    Static(
                        "",
                        id="console-prompts-improvement-status",
                        markup=False,
                    )
                )
                editor = PromptBlockEditor(
                    self._editor_state,
                    can_update_original=self._can_update_original(),
                    show_back=False,
                    id="console-prompts-editor",
                )
                await body.mount(editor)
                self._sync_editor_host_gates(editor)
            else:
                await self._mount_compatibility(body)
        elif mode == "draft_edit":
            from .console_prompt_draft_editor import ConsolePromptDraftEditor

            record = self._selected_record or {}
            await body.mount(
                ConsolePromptDraftEditor(
                    content=str(record.get("content") or ""),
                    collection_options=self._draft_collection_options,
                    id="console-prompt-draft-editor",
                )
            )
        elif mode == "improve":
            await body.mount(self._improve_widget())
            self._sync_improve_gates()
        else:
            await self._mount_recipe_choices(body)

    def _location_copy(self, mode: PromptModalMode) -> str:
        mode_label = (
            "Draft Shelf"
            if mode == "draft_edit"
            else "Mix-ins"
            if mode == "mixins"
            else mode.title()
        )
        parts = ["Prompts", mode_label]
        if mode == "edit" and self.state.selected_source:
            parts.append(self.state.selected_source.title())
            selected_name = str((self._selected_record or {}).get("name") or "").strip()
            if selected_name:
                parts.append(selected_name)
            if self._decoded is not None:
                parts.append(self._decoded.artifact_type.title())
            if self.state.working_copy_unsaved:
                parts.append("Unsaved working copy")
        return " / ".join(parts)

    def _browse_widget_focus_search(self) -> None:
        try:
            self.query_one(ConsolePromptsBrowse).focus_search()
        except NoMatches:
            return

    def _can_offer_provider_recovery(self) -> bool:
        """Return whether the current blocker is repairable in provider settings."""

        return bool(
            self._improve_unavailable_reason
            and self._improve_recovery == "provider"
            and self._configure_provider is not None
        )

    def _improve_widget(self) -> ConsolePromptImproveView | Vertical:
        if self._improvement_context is not None:
            return ConsolePromptImproveView(
                self._improvement_context,
                model_unavailable_reason=self._improve_unavailable_reason,
                show_configure_provider=self._can_offer_provider_recovery(),
                include_system_context=self._include_system_context,
                id="console-prompts-improve-mode",
            )
        container = Vertical(id="console-prompts-improve-mode")
        container.compose_add_child(
            Static(
                "Choose how the current unsent message should be improved. No model call starts until you choose a path.",
                markup=False,
            )
        )
        for label, button_id in (
            ("Replace draft automatically", "console-prompts-auto-improve"),
            (
                "Analyze and user review (Recommended)",
                "console-prompts-review-improve",
            ),
            (
                "Build a reusable prompt",
                "console-prompts-structured-recipe",
            ),
        ):
            model_action = button_id != "console-prompts-structured-recipe"
            disabled = model_action and bool(self._improve_unavailable_reason)
            button = Button(label, id=button_id, disabled=disabled)
            if disabled:
                button.tooltip = self._improve_unavailable_reason
            container.compose_add_child(button)
        if self._can_offer_provider_recovery():
            container.compose_add_child(
                Button(
                    "Configure provider / model",
                    id="console-prompts-configure-provider",
                )
            )
        return container

    async def _mount_recipe_choices(self, body: Vertical | None = None) -> None:
        if body is None:
            body = self.query_one("#console-prompts-body", Vertical)
            await body.remove_children()
        await body.mount(
            VerticalScroll(
                Static(
                    "Choose a starting point. Saved formats remain Recipes in Library > Prompts.",
                    markup=False,
                ),
                Button(
                    "Outcome-first",
                    id="console-prompts-recipe-outcome-first",
                ),
                Static(
                    "Outcome-first starts with Goal, context and evidence, constraints, and output; reveal optional guidance when useful.",
                    id="console-prompts-recipe-outcome-description",
                    markup=False,
                ),
                Button("Saved Recipe", id="console-prompts-recipe-saved"),
                Static(
                    "Saved Recipe reuses a format from Library > Prompts.",
                    id="console-prompts-recipe-saved-description",
                    markup=False,
                ),
                Button("Blank", id="console-prompts-recipe-blank"),
                Static(
                    "Blank starts with empty System and User lanes for your own blocks.",
                    id="console-prompts-recipe-blank-description",
                    markup=False,
                ),
                Static("", id="console-prompts-improvement-status", markup=False),
                id="console-prompts-recipe-mode",
            )
        )

    def _can_update_original(self) -> bool:
        capabilities = self.state.selected_capabilities
        return bool(
            not self.state.working_copy_unsaved
            and self._supports_structured_save("prompt")
            and capabilities is not None
            and getattr(capabilities, "conditional_update", False)
            and self.state.selected_version is not None
        )

    def _supports_structured_save(self, artifact_type: str) -> bool:
        source = self.state.selected_source or self.state.source
        capabilities = (
            self.state.selected_capabilities or self._capabilities_by_source.get(source)
        )
        if capabilities is None:
            return False
        kind = "block_recipe" if artifact_type == "recipe" else "block_prompt"
        return bool(
            artifact_type in getattr(capabilities, "artifact_types", frozenset())
            and (2, kind) in getattr(capabilities, "structured_kinds", frozenset())
        )

    def _sync_editor_host_gates(self, editor: PromptBlockEditor | None = None) -> None:
        if editor is None:
            try:
                editor = self.query_one(PromptBlockEditor)
            except NoMatches:
                return
        editor.set_update_original_available(
            self._can_update_original(),
            unavailable_reason=(
                "Update unavailable — this source does not support conditional updates "
                "for this version; save as new."
            ),
        )
        source = self.state.selected_source or self.state.source
        prompt_supported = self._supports_structured_save("prompt")
        recipe_supported = self._supports_structured_save("recipe")
        editor.set_save_capabilities(
            prompt=prompt_supported,
            recipe=recipe_supported,
            prompt_unavailable_reason=(
                "" if prompt_supported else f"{source} does not support block_prompt."
            ),
            recipe_unavailable_reason=(
                "" if recipe_supported else f"{source} does not support block_recipe."
            ),
        )
        can_apply_saved_prompt = bool(
            self._improvement_context is not None
            and self._apply_improvement_result is not None
            and self.state.mode == "edit"
            and not self.state.working_copy_unsaved
            and self.state.selected_identity
            and self.state.selected_source
            and self._decoded is not None
            and self._decoded.artifact_type == "prompt"
            and isinstance(self._decoded.definition, BlockArtifactDefinition)
        )
        if can_apply_saved_prompt:
            return
        apply_button = editor.query_one("#prompt-editor-apply", Button)
        apply_button.disabled = True
        apply_button.tooltip = "Applying to the composer is unavailable in this stage; save the Prompt instead."
        apply_reason = editor.query_one("#prompt-editor-apply-reason", Static)
        apply_reason.update(
            "Apply unavailable — save this Prompt. System changes only on Apply in "
            "this active session."
        )
        apply_reason.add_class("blocked")

    async def _mount_compatibility(self, body: Vertical) -> None:
        record = self._selected_record or {}
        system = str(record.get("system_prompt") or "")
        user = str(record.get("user_prompt") or "")
        await body.mount(
            Static(
                (
                    f"Compatibility view · {self._compatibility_state}. "
                    "This structure cannot be edited losslessly here; inspect the compiled lanes or convert a new Prompt."
                ),
                id="console-prompts-compatibility",
                markup=False,
            ),
            Static("System compatibility text", markup=False),
            TextArea(system, read_only=True, id="console-prompts-compat-system"),
            Static("User compatibility text", markup=False),
            TextArea(user, read_only=True, id="console-prompts-compat-user"),
        )
        convert = Button(
            "Convert and save as new",
            id="console-prompts-convert",
            disabled=not bool(system or user),
        )
        if convert.disabled:
            convert.tooltip = "Conversion unavailable — this artifact has no compatible System or User text."
        await body.mount(convert)

    async def set_query(self, query: str) -> None:
        self.state = self.state.with_query(query).begin_search()
        await self.reload_browse(token_already_started=True)

    async def switch_source(self, source: PromptSource) -> None:
        if source == self.state.source:
            return
        if self._debounce_timer is not None:
            self._debounce_timer.stop()
            self._debounce_timer = None
        self.state = self.state.with_source(source)
        await self._clear_cross_source_results(source)
        await self.reload_browse(token_already_started=True)
        self._browse_widget_focus_search()

    async def _clear_cross_source_results(self, source: PromptSource) -> None:
        if self.browse_result.source == source:
            return
        self.browse_result = PromptBrowseResult(
            source=source,
            items=(),
            page=1,
            total_pages=1,
            total_items=0,
        )
        try:
            browse = self.query_one(ConsolePromptsBrowse)
        except NoMatches:
            return
        await browse.show_result(self.browse_result, query=self.state.query)

    async def reload_browse(self, *, token_already_started: bool = False) -> None:
        if not token_already_started:
            self.state = self.state.begin_search()
        token = self.state.search_token
        source = self.state.source
        query = self.state.query.strip()
        try:
            browse = self.query_one(ConsolePromptsBrowse)
            await self._clear_cross_source_results(source)
            browse.show_loading(source=source, query=query)
        except NoMatches:
            return
        try:
            capabilities = await _maybe_await(self._capabilities(source))
            if not query:
                raw = await _maybe_await(self._list_page(source, self.state.page))
                result = self._normalize_list_result(raw, source, self.state.page)
                if result.total_items > 0 and result.page > result.total_pages:
                    if not self.state.accepts(token, source):
                        return
                    fallback_page = result.total_pages
                    self.state = self.state.with_page(fallback_page)
                    raw = await _maybe_await(self._list_page(source, fallback_page))
                    result = self._normalize_list_result(raw, source, fallback_page)
            else:
                raw = await _maybe_await(self._search(source, query))
                result = self._normalize_search_result(raw, source)
        except Exception as exc:
            if not self.state.accepts(token, source):
                return
            self._show_browse_error(exc, source=source, query=query)
            return
        if not self.state.accepts(token, source) or result.source != source:
            return
        self._capabilities_by_source[source] = capabilities
        self.browse_result = result
        await browse.show_result(result, query=query)

    @staticmethod
    def _normalize_list_result(
        raw: Any, source: PromptSource, requested_page: int
    ) -> PromptBrowseResult:
        if isinstance(raw, PromptBrowseResult):
            return raw
        data = raw if isinstance(raw, Mapping) else {}
        items_value = data.get("items", ())
        items = tuple(item for item in items_value if isinstance(item, Mapping))
        page = data.get("page")
        page = page if type(page) is int and page > 0 else requested_page
        total = data.get("total_items", data.get("total", len(items)))
        total = total if type(total) is int and total >= 0 else len(items)
        total_pages = data.get("total_pages")
        if type(total_pages) is not int or total_pages < 1:
            per_page = data.get("per_page", _PER_PAGE)
            per_page = per_page if type(per_page) is int and per_page > 0 else _PER_PAGE
            total_pages = max(1, math.ceil(total / per_page))
        return PromptBrowseResult(
            source=source,
            items=items,
            page=page,
            total_pages=total_pages,
            total_items=total,
        )

    @staticmethod
    def _normalize_search_result(raw: Any, source: PromptSource) -> PromptBrowseResult:
        if isinstance(raw, PromptBrowseResult):
            return raw
        if isinstance(raw, Mapping):
            items_value = raw.get("items", ())
            raw_total = raw.get("total_items", len(items_value))
        else:
            items_value = raw or ()
            raw_total = len(items_value)
        items = tuple(item for item in items_value if isinstance(item, Mapping))
        total_items = (
            raw_total
            if type(raw_total) is int and raw_total >= len(items)
            else len(items)
        )
        return PromptBrowseResult(
            source=source,
            items=items,
            page=1,
            total_pages=1,
            total_items=total_items,
        )

    def _show_browse_error(
        self, exc: Exception, *, source: PromptSource, query: str
    ) -> None:
        browse = self.query_one(ConsolePromptsBrowse)
        source_label = "Draft Shelf" if source == "draft_shelf" else source.title()
        if query:
            message = (
                f"Search failed for {source_label} — results were not changed. "
                "Retry, change the query, or switch source."
            )
        elif "unavailable" in str(exc).lower() or isinstance(exc, ValueError):
            message = (
                f"{source_label} is unavailable — its items cannot be shown. "
                "Retry or switch source."
            )
        else:
            message = (
                f"{source_label} failed to load — no items were replaced. "
                "Retry or switch source."
            )
        browse.show_status(message, retry=True)

    async def open_artifact(self, identifier: str) -> None:
        source = self.state.source
        source_label = "Draft Shelf" if source == "draft_shelf" else source.title()
        self.state = self.state.begin_detail(identifier)
        detail_token = self.state.detail_token
        generation = self._mixin_generation

        def current() -> bool:
            return (
                self.is_mounted
                and self._mixin_generation == generation
                and self.state.accepts_detail(detail_token, source, identifier)
            )

        browse = self.query_one(ConsolePromptsBrowse)
        browse.show_status(
            f"Loading latest {source_label} detail before editing…",
            retry=False,
        )
        try:
            record_value = await _maybe_await(self._detail(source, identifier))
            if not isinstance(record_value, Mapping):
                raise KeyError(identifier)
            record = dict(record_value)
            identity = _record_identifier(record)
            capabilities = self._capabilities_by_source.get(source)
            if capabilities is None:
                capabilities = await _maybe_await(self._capabilities(source))
        except Exception:
            if not current():
                return
            browse.show_status(
                "The selected artifact was changed or deleted before its latest detail could be loaded — Retry the Library or choose another item.",
                retry=True,
            )
            return

        if not current():
            return

        if source == "draft_shelf":
            collection_options = await self._load_draft_collections()
            if not current():
                return
            self._selected_record = record
            self._decoded = None
            self._editor_state = None
            self._draft_collection_options = collection_options
            self.state = (
                self.state.select(
                    identity=identity,
                    version=_record_version(record),
                    source=source,
                    capabilities=capabilities,
                )
                .as_unsaved_copy(False)
                .with_dirty(False)
            )
            await self.enter_mode("draft_edit", focus_id="console-prompt-draft-content")
            return

        try:
            decoded = decode_prompt_artifact(record)
        except (TypeError, ValueError):
            decoded = DecodedPromptArtifact(
                state="malformed",
                artifact_type="prompt",
                definition=None,
                raw_definition=deserialize_definition(record.get("prompt_definition")),
                compiled_system=str(record.get("system_prompt") or ""),
                compiled_user=str(record.get("user_prompt") or ""),
                compatibility_stale=False,
            )

        if (
            decoded.state == "supported_v3"
            and self._mixin_flow is not None
            and not self._recipe_selecting
        ):
            from ...Chat.console_prompt_mixins import MixinSourceRef
            from ...Prompt_Management.prompt_scope_service import PromptCapabilityError
            from .console_prompt_mixins_view import MixinWorkbenchIntent

            try:
                source_identity = self._mixin_flow.scope.mixin_source_identity(
                    mode=source
                )
            except PromptCapabilityError:
                browse.show_status(
                    f"{source_label} cannot capture Mix-ins for chat. Keep browsing, or choose a source with snapshot reads.",
                    retry=False,
                )
                return
            if not await self.enter_mode("mixins"):
                return
            views = list(self.query(ConsolePromptMixinsView))
            if not views or views[0].projection is None:
                return
            view = views[0]
            try:
                current_identity = self._mixin_flow.scope.mixin_source_identity(
                    mode=source
                )
            except PromptCapabilityError:
                view.show_status("Mix-in source changed. Return to Browse and retry.")
                return
            if source_identity[0] != current_identity[0] or any(
                old is not new
                for old, new in zip(source_identity[1:], current_identity[1:])
            ):
                view.show_status("Mix-in source changed. Return to Browse and retry.")
                return
            authority = source_identity[0]
            intent = MixinWorkbenchIntent(
                view.projection.session_id,
                view.projection.incarnation_id,
                view.projection.preferences.revision,
                "inspect",
                MixinSourceRef(authority, source, record["uuid"]),
            )
            await self._apply_mixin_intent(intent)
            return

        if self._recipe_selecting:
            if (
                decoded.state != "supported_v2"
                or decoded.artifact_type != "recipe"
                or not isinstance(decoded.definition, BlockArtifactDefinition)
            ):
                browse.show_status(
                    "Choose a supported schema-v2 Recipe for this structured flow.",
                    retry=False,
                )
                return
            if not await self._capture_manual_apply_target(is_current=current):
                return
            self._recipe_selecting = False
            self._recipe_source = source
            self._recipe_source_id = identity
            self._recipe_version = _record_version(record) or 0
            self._recipe_definition = decoded.definition
            self._recipe_source_fingerprint = _fingerprint_definition(
                decoded.definition
            )
            self.state = self.state.go_back()
            await self._mount_recipe_editor(decoded.definition)
            return

        if (
            decoded.state == "supported_v2"
            and decoded.artifact_type == "prompt"
            and not await self._capture_manual_apply_target(is_current=current)
        ):
            return
        self._selected_record = record
        self._decoded = decoded
        self.state = self.state.select(
            identity=identity,
            version=_record_version(record),
            source=source,
            capabilities=capabilities,
        )
        if decoded.state == "supported_v2" and isinstance(
            decoded.definition, BlockArtifactDefinition
        ):
            definition = decoded.definition
            unsaved = decoded.artifact_type == "recipe"
            if unsaved:
                definition = replace(definition, kind="block_prompt")
            self._editor_state = PromptBlockEditorState.from_definition(
                artifact_type="prompt", definition=definition
            )
            self.state = self.state.as_unsaved_copy(unsaved)
            await self.enter_mode("edit")
            return
        if decoded.state == "legacy" and decoded.artifact_type == "prompt":
            decomposition = decompose_legacy_lanes(
                decoded.compiled_system, decoded.compiled_user
            )
            self._editor_state = PromptBlockEditorState.from_definition(
                artifact_type="prompt",
                definition=decomposition.definition,
                system_origin=decomposition.system_origin,
                user_origin=decomposition.user_origin,
            )
            self.state = self.state.as_unsaved_copy(False)
            await self.enter_mode("edit")
            return

        self._editor_state = None
        self._compatibility_state = decoded.state.replace("_", " ")
        await self.enter_mode("edit")

    async def _load_draft_collections(self) -> tuple[tuple[str, int], ...]:
        """Return optional local collection choices for draft promotion."""

        if self._list_draft_collections is None:
            return ()
        try:
            raw = await _maybe_await(self._list_draft_collections())
        except Exception:  # noqa: BLE001 - collection choices are optional recovery
            return ()
        if isinstance(raw, Mapping):
            values = raw.get("collections", raw.get("items", ()))
        else:
            values = raw or ()
        options: list[tuple[str, int]] = []
        for item in values:
            if not isinstance(item, Mapping):
                continue
            collection_id = item.get("collection_id", item.get("id"))
            if type(collection_id) is not int or collection_id < 1:
                continue
            name = str(item.get("display_name") or item.get("name") or "").strip()
            if name:
                options.append((name, collection_id))
        return tuple(options)

    async def _capture_manual_apply_target(
        self, *, is_current: Callable[[], bool] | None = None
    ) -> bool:
        """Publish a manual target only while the requesting navigation owns it."""

        generation, source = self._mixin_generation, self.state.source
        current = is_current or (
            lambda: (
                self.is_mounted
                and self._mixin_generation == generation
                and self.state.source == source
            )
        )
        resolution = None
        try:
            if self._capture_manual_resolution is not None:
                resolution = await _maybe_await(self._capture_manual_resolution())
        except Exception:
            resolution = None
        if not current():
            return False
        self._manual_apply_resolution = resolution
        return True

    def mark_dirty(self) -> None:
        self.state = self.state.with_dirty(True)

    def _context_has_improvable_text(self) -> bool:
        context = self._improvement_context
        projection = getattr(context, "current_user_projection", None)
        text = str(getattr(projection, "text", "") or "")
        for token in tuple(getattr(projection, "placeholder_ids", ()) or ()):
            text = text.replace(str(token), "")
        return bool(text.strip())

    def _sync_improve_gates(self, *, active: bool = False) -> None:
        has_text = self._context_has_improvable_text()
        for selector in (
            "#console-prompts-auto-improve",
            "#console-prompts-review-improve",
            "#console-prompts-recipe-fill",
        ):
            try:
                button = self.query_one(selector, Button)
            except NoMatches:
                continue
            button.disabled = (
                active or bool(self._improve_unavailable_reason) or not has_text
            )
            if active:
                button.tooltip = (
                    "Wait for the current improvement to finish or cancel it."
                )
            elif not has_text:
                button.tooltip = "Add text to the unsent message before improving it."
            elif self._improve_unavailable_reason:
                button.tooltip = self._improve_unavailable_reason
            else:
                button.tooltip = None
        try:
            structured = self.query_one("#console-prompts-structured-recipe", Button)
        except NoMatches:
            return
        structured.disabled = active
        structured.tooltip = (
            "Wait for the current provider resolution to finish." if active else None
        )

    def _set_improvement_status(self, message: str) -> None:
        try:
            self.query_one("#console-prompts-improvement-status", Static).update(
                message
            )
        except NoMatches:
            return

    def _set_improvement_action_visible(self, selector: str, visible: bool) -> None:
        try:
            self.query_one(selector, Button).display = visible
        except NoMatches:
            return

    def _set_persistence_retry_visible(
        self,
        visible: bool,
        *,
        focus: bool = False,
    ) -> None:
        try:
            retry = self.query_one("#console-prompts-persistence-retry", Button)
        except NoMatches:
            return
        retry.display = visible
        retry.disabled = not visible
        retry.can_focus = visible
        if visible and focus:
            self.call_after_refresh(
                self._focus_widget,
                "console-prompts-persistence-retry",
            )

    def _reset_persistence_retry(self) -> None:
        self._pending_persistence_result = None
        self._set_persistence_retry_visible(False)

    def _next_request_id(self) -> str:
        self._request_counter += 1
        return f"prompt-improvement-{self._request_counter}"

    def _next_activation_id(self) -> str:
        self._activation_counter += 1
        return f"prompt-improvement-activation-{self._activation_counter}"

    def _set_activation_busy(self, active: bool) -> None:
        try:
            browse = self.query_one(ConsolePromptsBrowse)
            improve = browse.query_one("#console-prompts-improve", Button)
        except NoMatches:
            return
        improve.disabled = active or bool(
            self._improve_unavailable_reason and self._improvement_context is None
        )
        if active:
            improve.tooltip = "Resolving the current provider, model, and endpoint."
            browse.show_status(
                "Resolving current provider, model, and endpoint…",
                retry=False,
            )
        else:
            improve.tooltip = self._improve_unavailable_reason or None

    def _begin_improvement_activation(
        self, mode: Literal["auto", "review", "recipe"]
    ) -> None:
        if self._active_activation_id is not None:
            return
        activation_id = self._next_activation_id()
        self._active_activation_id = activation_id
        self._pending_activation_mode = mode
        if self.state.mode in {"improve", "recipe"}:
            self._sync_improve_gates(active=True)
            self._set_improvement_status(
                "Resolving current provider, model, and endpoint…"
            )
        else:
            self._set_activation_busy(True)
        self._activation_worker = self.run_worker(
            self._run_improvement_activation(activation_id),
            exclusive=True,
            group=f"console-prompt-improvement-activation-{id(self)}",
        )

    def _improve_initial_focus_id(self) -> str:
        if self._can_offer_provider_recovery():
            return "console-prompts-configure-provider"
        if self._improve_unavailable_reason:
            return "console-prompts-structured-recipe"
        return "console-prompts-review-improve"

    def _cancel_improvement_activation(self) -> bool:
        if self._active_activation_id is None:
            return False
        self._active_activation_id = None
        self._pending_activation_mode = None
        worker = self._activation_worker
        self._activation_worker = None
        if worker is not None:
            worker.cancel()
        return True

    async def _run_improvement_activation(self, activation_id: str) -> None:
        try:
            if self._activate_improvement_context is not None:
                try:
                    context = await _maybe_await(self._activate_improvement_context())
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    if self._active_activation_id != activation_id:
                        return
                    if isinstance(exc, ValueError) and str(exc).strip():
                        self._improve_unavailable_reason = str(exc).strip()
                        self._improve_recovery = "reopen"
                    else:
                        self._improve_unavailable_reason = (
                            "Prompt improvement could not resolve the current provider "
                            "target. Review Console provider settings and reopen Improve."
                        )
                        self._improve_recovery = "provider"
                else:
                    if self._active_activation_id != activation_id:
                        return
                    if context is not None:
                        self._improvement_context = context
                        pinned_resolution = getattr(
                            context,
                            "pinned_resolution",
                            None,
                        )
                        if pinned_resolution is not None:
                            self._manual_apply_resolution = pinned_resolution
                        self._improve_unavailable_reason = str(
                            getattr(context, "model_unavailable_reason", "") or ""
                        ).strip()
                        recovery = str(
                            getattr(context, "unavailable_recovery", "provider")
                        )
                        if recovery == "reopen":
                            self._improve_recovery = "reopen"
                        elif recovery == "draft":
                            self._improve_recovery = "draft"
                        else:
                            self._improve_recovery = "provider"
            if self._active_activation_id != activation_id:
                return
            pending_mode = self._pending_activation_mode
            if self.state.mode == "improve" and self._improve_unavailable_reason:
                await self._mount_mode("improve")
            else:
                try:
                    self.query_one("#console-prompts-provider-summary", Static).update(
                        improvement_provider_summary(self._improvement_context)
                    )
                except NoMatches:
                    pass
            if self._improve_unavailable_reason:
                self._sync_improve_gates()
                self._set_improvement_status(self._improve_unavailable_reason)
                if self.state.mode == "improve":
                    self.call_after_refresh(
                        self._focus_widget,
                        self._improve_initial_focus_id(),
                    )
                return
            if pending_mode is not None:
                self._begin_improvement(pending_mode)
        finally:
            if self._active_activation_id == activation_id:
                self._active_activation_id = None
                self._activation_worker = None
                self._pending_activation_mode = None
                self._set_activation_busy(False)

    def _begin_improvement(self, mode: Literal["auto", "review", "recipe"]) -> None:
        if self._active_request_id is not None:
            return
        if mode != "recipe" and not self._context_has_improvable_text():
            self._set_improvement_status(
                "Add text to the unsent message before improving it."
            )
            return
        if self._improve is None or self._build_improvement_snapshot is None:
            self._set_improvement_status(
                "Prompt improvement is unavailable until a provider and model are ready."
            )
            return
        self._last_improvement_mode = mode
        request_id = self._next_request_id()
        self._active_request_id = request_id
        self._sync_improve_gates(active=True)
        self._improvement_worker = self.run_worker(
            self._run_improvement(mode, request_id),
            exclusive=True,
            group="console-prompt-improvement",
        )

    async def _run_improvement(
        self,
        mode: Literal["auto", "review", "recipe"],
        request_id: str,
    ) -> None:
        self._set_improvement_status("Improving…")
        self._set_improvement_action_visible(
            "#console-prompts-improvement-cancel", True
        )
        self._set_improvement_action_visible(
            "#console-prompts-improvement-retry", False
        )
        try:
            include_system = False
            try:
                include_system = self.query_one(
                    "#console-prompts-include-system", Checkbox
                ).value
            except NoMatches:
                include_system = self._include_system_context
            recipe_definition = None
            if mode == "recipe":
                editor_state = self._editor_state
                if editor_state is None:
                    raise ValueError("Choose or build a Recipe before using AI fill.")
                recipe_definition = replace(
                    editor_state.definition,
                    kind="block_recipe",
                )
                PromptBlockEditorState.from_definition(
                    artifact_type="recipe",
                    definition=recipe_definition,
                )
            captured = await _maybe_await(
                self._build_improvement_snapshot(
                    mode=mode,
                    request_id=request_id,
                    include_system=bool(include_system),
                    recipe_source=(
                        self._recipe_source if recipe_definition is not None else None
                    ),
                    recipe_source_id=(
                        self._recipe_source_id
                        if recipe_definition is not None
                        else None
                    ),
                    recipe_version=(
                        self._recipe_version if recipe_definition is not None else None
                    ),
                    recipe_definition=recipe_definition,
                    recipe_fingerprint=(
                        _fingerprint_definition(recipe_definition)
                        if recipe_definition is not None
                        else None
                    ),
                )
            )
            self._captured_improvement_request = captured
            outcome = await _maybe_await(self._improve(captured))
        except ValueError as exc:
            if self._active_request_id == request_id:
                self._active_request_id = None
                self._set_improvement_status(str(exc))
                self._set_improvement_action_visible(
                    "#console-prompts-improvement-retry", True
                )
                self._sync_improve_gates()
            return
        except Exception:
            if self._active_request_id == request_id:
                self._active_request_id = None
                self._set_improvement_status(
                    "Prompt improvement could not start. Check the provider and retry."
                )
                self._set_improvement_action_visible(
                    "#console-prompts-improvement-retry", True
                )
                self._sync_improve_gates()
            return
        finally:
            if self._active_request_id in {None, request_id}:
                self._set_improvement_action_visible(
                    "#console-prompts-improvement-cancel", False
                )
        if self._active_request_id != request_id:
            return
        if getattr(outcome, "request_id", None) != request_id:
            self._active_request_id = None
            self._sync_improve_gates()
            self._set_improvement_status(
                "The improvement result is stale. Capture the prompt again and retry."
            )
            return
        self._active_request_id = None
        await self._handle_improvement_outcome(outcome, captured)
        self._sync_improve_gates()

    async def _handle_improvement_outcome(self, outcome: Any, captured: Any) -> None:
        kind = str(getattr(outcome, "kind", "provider_error"))
        if kind == "no_change":
            self._set_improvement_status("Prompt already looks good")
            return
        if kind == "success":
            if getattr(captured, "mode", "") == "auto":
                await self._coordinate_apply(
                    self._result_for(
                        user_text=getattr(outcome, "rewritten_prompt", None),
                        system_text=None,
                        apply_user=True,
                        apply_system=False,
                        captured=captured,
                    ),
                    captured,
                )
                return
            if getattr(captured, "mode", "") == "review":
                await self._mount_review(str(outcome.rewritten_prompt or ""))
                return
            definition = getattr(outcome, "filled_definition", None)
            if isinstance(definition, BlockArtifactDefinition):
                if definition.kind != "block_prompt":
                    self._set_improvement_status(
                        "Recipe fill returned an incompatible artifact. Retry the fill."
                    )
                    return
                await self._mount_recipe_editor(
                    definition,
                    artifact_type="prompt",
                )
                return
        if (
            kind == "preservation_veto"
            and getattr(outcome, "rewritten_prompt", None) is not None
        ):
            await self._mount_review(str(outcome.rewritten_prompt))
            self._set_improvement_status("Review required before applying")
            return
        self._set_improvement_status(
            str(getattr(outcome, "user_message", "") or "Prompt improvement failed.")
        )
        self._set_improvement_action_visible(
            "#console-prompts-improvement-retry",
            kind in {"empty", "provider_error", "malformed", "context_limit"},
        )

    def _result_for(
        self,
        *,
        user_text: str | None,
        system_text: str | None,
        apply_user: bool,
        apply_system: bool,
        captured: Any,
    ) -> ConsolePromptsResult:
        context = self._improvement_context
        snapshot = getattr(captured, "composer_snapshot", None) or getattr(
            context, "composer_snapshot"
        )
        return ConsolePromptsResult(
            kind="apply",
            composer_snapshot=snapshot,
            user_text=user_text if apply_user else None,
            system_text=system_text if apply_system else None,
            apply_user=apply_user,
            apply_system=apply_system,
            captured_system_fingerprint=(
                getattr(context, "current_system_fingerprint", None)
                if apply_system
                else None
            ),
        )

    async def _coordinate_apply(
        self,
        result: ConsolePromptsResult,
        captured: Any,
        *,
        _generation: int | None = None,
    ) -> None:
        generation = _generation
        if generation is None:
            generation = self._claim_apply_transaction()
            if generation is None:
                return
        if not self._apply_presentation_is_current(generation):
            return
        self._reset_persistence_retry()
        if self._apply_improvement_result is None:
            self.dismiss_safe_once(result)
            self._set_apply_in_progress(False)
            return
        try:
            try:
                outcome = await _maybe_await(
                    self._apply_improvement_result(result, captured)
                )
            except Exception:
                if self._apply_presentation_is_current(generation):
                    self._set_improvement_status(
                        "The prompt changed while this result was open. Capture it again and retry."
                    )
                return
            if not self._apply_presentation_is_current(generation):
                return
            kind = str(getattr(outcome, "kind", "applied"))
            if kind == "applied":
                # Covered (Ctrl+Q's quit-anyway question, say), the close is
                # kept and finished once this modal is on top again; until
                # then it says the apply landed (TASK-33622.15).
                if not self.dismiss_safe_once_when_on_top(result):
                    self._set_improvement_status("Applied to the Console.")
                return
            if kind == "persistence_failed":
                self._pending_persistence_result = result
                self._set_improvement_status(
                    "Applied to this session, but could not save to the conversation."
                )
                self._set_persistence_retry_visible(
                    True,
                    focus=True,
                )
                return
            if (
                kind == "stale"
                and getattr(captured, "mode", "") in {"auto", "review"}
                and result.apply_user
                and result.user_text is not None
            ):
                await self._mount_review(result.user_text)
            self._set_improvement_status(
                str(
                    getattr(outcome, "user_message", "")
                    or "The live Console state changed. Capture the prompt again and retry."
                )
            )
        finally:
            if self._safe_mount_generation == generation:
                self._set_apply_in_progress(False)

    def _apply_presentation_is_current(self, generation: int) -> bool:
        return self.is_mounted and self._safe_mount_generation == generation

    def _claim_apply_transaction(self) -> int | None:
        if self._apply_in_progress or not self.is_mounted:
            return None
        self._set_apply_in_progress(True)
        return self._safe_mount_generation

    def _set_apply_in_progress(self, active: bool) -> None:
        self._apply_in_progress = active
        for selector in (
            "#console-prompts-back",
            "#console-prompts-close",
            "#console-prompts-review-apply",
            "#prompt-editor-apply",
        ):
            try:
                self.query_one(selector, Button).disabled = active
            except NoMatches:
                continue
        if not self.is_mounted:
            return
        try:
            status = self.query_one("#console-prompts-improvement-status", Static)
        except NoMatches:
            return
        status.can_focus = active
        if active:
            status.update("Applying changes to the Console…")
            status.focus()
        else:
            self._sync_editor_host_gates()

    async def _mount_review(self, candidate: str) -> None:
        body = self.query_one("#console-prompts-body", Vertical)
        await body.remove_children()
        await body.mount(
            Vertical(
                Static(
                    "Review and edit the proposed User message before applying it.",
                    markup=False,
                ),
                TextArea(candidate, id="console-prompts-review-user"),
                Static("", id="console-prompts-improvement-status", markup=False),
                Horizontal(
                    Button("Apply", id="console-prompts-review-apply"),
                    Button("Retry", id="console-prompts-improvement-retry"),
                ),
                id="console-prompts-review-mode",
            )
        )

    async def _apply_review_candidate(self, generation: int) -> None:
        if not self._apply_presentation_is_current(generation):
            return
        captured = self._captured_improvement_request
        if captured is None:
            self._set_improvement_status("The captured request is no longer available.")
            self._set_apply_in_progress(False)
            return
        candidate = self.query_one("#console-prompts-review-user", TextArea).text
        try:
            if self._validate_improvement is not None:
                await _maybe_await(self._validate_improvement(captured, candidate))
        except Exception:
            if not self._apply_presentation_is_current(generation):
                return
            self._set_improvement_status(
                "Protected prompt material changed. Restore the protected placeholders before applying."
            )
            self._set_apply_in_progress(False)
            return
        if not self._apply_presentation_is_current(generation):
            return
        await self._coordinate_apply(
            self._result_for(
                user_text=candidate,
                system_text=None,
                apply_user=True,
                apply_system=False,
                captured=captured,
            ),
            captured,
            _generation=generation,
        )

    async def _mount_recipe_editor(
        self,
        definition: BlockArtifactDefinition,
        *,
        artifact_type: Literal["prompt", "recipe"] = "recipe",
        initially_hidden_block_ids: frozenset[str] = frozenset(),
    ) -> None:
        if artifact_type == "recipe":
            self._recipe_definition = definition
        self._editor_state = PromptBlockEditorState.from_definition(
            artifact_type=artifact_type,
            definition=definition,
        )
        if artifact_type == "prompt":
            self.state = self.state.as_unsaved_copy(True).with_dirty(True)
        body = self.query_one("#console-prompts-body", Vertical)
        await body.remove_children()
        self._reset_persistence_retry()
        heading = (
            "Filled Prompt review"
            if artifact_type == "prompt"
            else "Structured Recipe working copy"
        )
        retry = Button(
            "Retry save",
            id="console-prompts-persistence-retry",
            disabled=True,
        )
        retry.display = False
        retry.can_focus = False
        widgets: list[Any] = [
            Static(heading, markup=False),
            Static(
                improvement_provider_summary(self._improvement_context),
                id="console-prompts-provider-summary",
                markup=False,
            ),
        ]
        if artifact_type == "recipe":
            fill_disabled = (
                bool(self._improve_unavailable_reason)
                or not self._context_has_improvable_text()
            )
            fill = Button(
                "Fill with AI",
                id="console-prompts-recipe-fill",
                disabled=fill_disabled,
            )
            if fill_disabled:
                fill.tooltip = (
                    self._improve_unavailable_reason
                    or "Add text to the unsent message before using AI fill."
                )
            has_system = bool(
                getattr(
                    self._improvement_context,
                    "current_system_prompt",
                    "",
                )
            )
            analysis_context = Checkbox(
                SYSTEM_ANALYSIS_LABEL,
                value=self._include_system_context,
                id="console-prompts-include-system",
                disabled=not has_system,
            )
            if not has_system:
                analysis_context.tooltip = SYSTEM_ANALYSIS_ABSENT_TOOLTIP
            widgets.extend(
                [
                    Vertical(
                        Static(
                            "",
                            id="console-prompts-recipe-save-confirmation",
                            markup=False,
                        ),
                        Button(
                            "Open Library",
                            id="console-prompts-open-saved-recipe",
                        ),
                        id="console-prompts-recipe-save-confirmation-panel",
                    ),
                    analysis_context,
                    Static(
                        SYSTEM_ANALYSIS_DISCLOSURE
                        if has_system
                        else SYSTEM_ANALYSIS_ABSENT_DISCLOSURE,
                        id="console-prompts-recipe-analysis-disclosure",
                        markup=False,
                    ),
                    fill,
                ]
            )
        widgets.extend(
            [
                Static("", id="console-prompts-improvement-status", markup=False),
                retry,
                PromptBlockEditor(
                    self._editor_state,
                    can_update_original=False,
                    show_back=False,
                    initially_hidden_block_ids=initially_hidden_block_ids,
                    id="console-prompts-editor",
                ),
            ]
        )
        await body.mount(
            VerticalScroll(
                *widgets,
                id="console-prompts-recipe-scroll",
            )
        )
        if artifact_type == "recipe":
            confirmation = self.query_one(
                "#console-prompts-recipe-save-confirmation-panel", Vertical
            )
            confirmation.display = False
            open_library = self.query_one("#console-prompts-open-saved-recipe", Button)
            open_library.can_focus = False

    def _show_dirty_guard(self) -> None:
        self._mixin_leave_after_save = None  # asking again replaces a waiting leave
        guard = self.query_one("#console-prompts-dirty-guard", Vertical)
        if guard.display:
            return
        guard.add_class("visible")
        guard.display = True
        self.call_after_refresh(self._focus_widget, "console-prompts-keep-editing")

    def _hide_dirty_guard(self) -> None:
        guard = self.query_one("#console-prompts-dirty-guard", Vertical)
        guard.remove_class("visible")
        guard.display = False

    def _keep_editing(self) -> None:
        self._mixin_leave_after_save = None
        self._hide_dirty_guard()
        self.call_after_refresh(
            self._focus_widget,
            self.state.focus_for(self.state.mode),
        )

    def _improvement_is_cancelling(self) -> bool:
        worker = self._improvement_worker
        return bool(worker is not None and worker.is_cancelled and worker.is_running)

    def _request_close(self) -> None:
        if self._apply_in_progress:
            return
        self._recipe_selecting = False
        self._cancel_improvement_activation()
        if self._active_request_id is not None:
            self._cancel_improvement()
            return
        if self._improvement_is_cancelling():
            return
        if self._holds_dirty_edit():
            self._show_dirty_guard()
            return
        if self._defer_mixin_leave(self._request_close):
            return
        self.dismiss_safe_once(None)

    def _holds_dirty_edit(self) -> bool:
        """Whether closing now would discard edits -- the dirty guard's test."""
        if self.state.mode == "mixins":
            views = self.query(ConsolePromptMixinsView)
            return bool(views and views.first().dirty)
        return self.state.mode in {"edit", "recipe", "draft_edit"} and bool(
            self.state.dirty
        )

    async def confirm_quit(self) -> bool:
        """Ask before Ctrl+Q discards an unsaved edit (TASK-33622.10).

        Asks exactly where the close guard would: the quit flow consults the
        open modal first, and quitting must not skip what Escape honours.
        An apply in flight refuses, as Close does: quitting under it would
        drop the reviewed prompt before it reaches the Console (a repeated
        Ctrl+Q asks instead, ``refuse_quit_while_working``). A mix-in Library
        save in flight refuses the same way, since a leave waits for it. An
        improvement request needs no stop -- Close cancels it unasked, which
        is what quitting does.

        Returns:
            True to let the quit proceed; False to keep editing.
        """
        if self._apply_in_progress:
            from tldw_chatbook.Widgets.quit_while_working import (
                refuse_quit_while_working,
            )

            return await refuse_quit_while_working(
                self, "Still applying changes to the Console."
            )
        if self._mixin_save_in_flight():
            from tldw_chatbook.Widgets.quit_while_working import (
                refuse_quit_while_working,
            )

            return await refuse_quit_while_working(self, "Still saving Library changes.")
        if not self._holds_dirty_edit():
            return True
        from tldw_chatbook.Widgets.confirmation_dialog import (
            confirm_quit_discarding_edits,
        )

        return await confirm_quit_discarding_edits(
            self, "Your prompt edits are not saved."
        )

    async def _perform_safe_cancel(self, *, source: str) -> None:
        guard = self.query_one("#console-prompts-dirty-guard", Vertical)
        if guard.display:
            if source == "escape":
                self._keep_editing()
            return
        if source == "escape" and self.state.mode == "draft_edit":
            await self._back_internal()
            return
        self._request_close()

    @on(ConsolePromptsBrowse.ImproveRequested)
    async def _improve_requested(
        self, event: ConsolePromptsBrowse.ImproveRequested
    ) -> None:
        event.stop()
        await self.enter_mode(
            "improve",
            focus_id=self._improve_initial_focus_id(),
        )
        if self._improve_unavailable_reason:
            self._set_improvement_status(self._improve_unavailable_reason)

    @on(Checkbox.Changed, "#console-prompts-include-system")
    def _include_system_changed(self, event: Checkbox.Changed) -> None:
        """Remember the analysis permission after the path picker is replaced."""

        self._include_system_context = event.value

    @on(ConsolePromptsBrowse.ConfigureProviderRequested)
    async def _configure_provider_requested(
        self, event: ConsolePromptsBrowse.ConfigureProviderRequested
    ) -> None:
        event.stop()
        if self._configure_provider is not None:
            await _maybe_await(self._configure_provider())

    @on(ConsolePromptsBrowse.SourceChanged)
    async def _source_requested(
        self, event: ConsolePromptsBrowse.SourceChanged
    ) -> None:
        event.stop()
        await self.switch_source(event.source)

    @on(ConsolePromptsBrowse.QueryChanged)
    def _query_requested(self, event: ConsolePromptsBrowse.QueryChanged) -> None:
        event.stop()
        self.state = self.state.with_query(event.query).begin_search()
        if self._debounce_timer is not None:
            self._debounce_timer.stop()
        self._debounce_timer = self.set_timer(
            0.2,
            lambda: self.run_worker(
                self.reload_browse(token_already_started=True),
                exclusive=False,
                group=f"console-prompts-search-{id(self)}",
            ),
        )

    @on(ConsolePromptsBrowse.PageRequested)
    async def _page_requested(self, event: ConsolePromptsBrowse.PageRequested) -> None:
        event.stop()
        self.state = self.state.with_page(event.page).begin_search()
        await self.reload_browse(token_already_started=True)

    @on(ConsolePromptsBrowse.RetryRequested)
    async def _retry_requested(
        self, event: ConsolePromptsBrowse.RetryRequested
    ) -> None:
        event.stop()
        await self.reload_browse()

    @on(ConsolePromptsBrowse.ArtifactSelected)
    def _artifact_requested(self, event: ConsolePromptsBrowse.ArtifactSelected) -> None:
        event.stop()
        self.run_worker(
            self.open_artifact(event.identifier),
            exclusive=True,
            group="console-prompts-artifact",
        )

    @on(TextArea.Changed, "#console-prompt-draft-content")
    def _draft_content_changed(self, event: TextArea.Changed) -> None:
        event.stop()
        self.mark_dirty()
        try:
            self._draft_editor().reset_delete_confirmation()
        except NoMatches:
            pass

    @on(Input.Changed, "#console-prompt-draft-library-name")
    def _draft_library_name_changed(self, event: Input.Changed) -> None:
        del event
        self._reset_draft_delete_confirmation()

    @on(Select.Changed, "#console-prompt-draft-library-collection")
    def _draft_library_collection_changed(self, event: Select.Changed) -> None:
        del event
        self._reset_draft_delete_confirmation()

    @on(PromptBlockEditor.BlockFieldChanged)
    def _block_changed(self, event: PromptBlockEditor.BlockFieldChanged) -> None:
        event.stop()
        self._editor_state = event.state
        self.mark_dirty()
        if self.state.mode != "recipe":
            self._sync_editor_host_gates()

    @on(PromptBlockEditor.BlockActionRequested)
    def _block_action(self, event: PromptBlockEditor.BlockActionRequested) -> None:
        event.stop()
        self._editor_state = event.state
        self.mark_dirty()
        if self.state.mode != "recipe":
            self._sync_editor_host_gates()

    @on(PromptBlockEditor.BackRequested)
    async def _editor_back(self, event: PromptBlockEditor.BackRequested) -> None:
        event.stop()
        await self._back_internal()

    @on(PromptBlockEditor.SaveAsPromptRequested)
    async def _save_prompt(
        self, event: PromptBlockEditor.SaveAsPromptRequested
    ) -> None:
        event.stop()
        await self._save_editor_state(event.state, artifact_type="prompt")

    @on(PromptBlockEditor.SaveAsRecipeRequested)
    async def _save_recipe(
        self, event: PromptBlockEditor.SaveAsRecipeRequested
    ) -> None:
        event.stop()
        await self._save_editor_state(event.state, artifact_type="recipe")

    @on(PromptBlockEditor.UpdateOriginalRequested)
    async def _update_original(
        self, event: PromptBlockEditor.UpdateOriginalRequested
    ) -> None:
        event.stop()
        if self._can_update_original():
            await self._save_editor_state(
                event.state,
                artifact_type="prompt",
                update_original=True,
            )

    @on(PromptBlockEditor.ApplyRequested)
    async def _apply_not_available(
        self, event: PromptBlockEditor.ApplyRequested
    ) -> None:
        event.stop()
        if self._manual_apply_resolution is None:
            await self._capture_manual_apply_target()
        if self.state.mode == "edit":
            decoded = self._decoded
            source = self.state.selected_source
            identity = self.state.selected_identity
            if (
                self.state.working_copy_unsaved
                or decoded is None
                or decoded.artifact_type != "prompt"
                or not isinstance(decoded.definition, BlockArtifactDefinition)
                or source is None
                or identity is None
            ):
                return
            guard: ConsoleRecipeApplyGuard | ConsoleSavedPromptApplyGuard = (
                ConsoleSavedPromptApplyGuard(
                    source=source,
                    prompt_source_id=identity,
                    prompt_version=self.state.selected_version,
                    prompt_definition=decoded.definition,
                    prompt_fingerprint=_fingerprint_definition(decoded.definition),
                    record_usage=(
                        _fingerprint_definition(event.state.definition)
                        == _fingerprint_definition(decoded.definition)
                    ),
                    provider_resolution=self._manual_apply_resolution,
                )
            )
        elif self.state.mode == "recipe":
            definition = self._recipe_definition or replace(
                event.state.definition,
                kind="block_recipe",
            )
            guard = ConsoleRecipeApplyGuard(
                recipe_source=self._recipe_source,
                recipe_source_id=self._recipe_source_id,
                recipe_version=self._recipe_version,
                recipe_definition=definition,
                recipe_fingerprint=(
                    self._recipe_source_fingerprint
                    or _fingerprint_definition(definition)
                ),
                provider_resolution=self._manual_apply_resolution,
            )
        else:
            return
        generation = self._claim_apply_transaction()
        if generation is None:
            return
        result = self._result_for(
            user_text=event.user_prompt,
            system_text=event.system_prompt,
            apply_user=event.apply_user,
            apply_system=event.apply_system,
            captured=guard,
        )
        self.run_worker(
            self._coordinate_apply(result, guard, _generation=generation),
            exclusive=False,
            group=f"console-prompts-apply-{id(self)}",
        )

    def _cancel_improvement(self) -> None:
        if self._active_request_id is None:
            return
        self._set_improvement_status("Cancelling...")
        self._active_request_id = None
        self._sync_improve_gates()
        worker = self._improvement_worker
        if worker is not None:
            worker.cancel()

    async def _retry_persistence(self) -> None:
        result = self._pending_persistence_result
        if result is None or self._retry_improvement_persistence is None:
            return
        try:
            outcome = await _maybe_await(self._retry_improvement_persistence(result))
        except Exception:
            self._set_improvement_status(
                "Applied to this session, but could not save to the conversation."
            )
            return
        kind = str(getattr(outcome, "kind", ""))
        if kind == "applied":
            self._reset_persistence_retry()
            self.dismiss_safe_once(result)
            return
        if kind == "persistence_failed":
            self._set_improvement_status(
                "Applied to this session, but could not save to the conversation."
            )
            return
        self._reset_persistence_retry()
        self._set_improvement_status(
            str(
                getattr(outcome, "user_message", "")
                or "The live Console state changed. Review it before saving again."
            )
        )

    async def _save_editor_state(
        self,
        editor_state: PromptBlockEditorState,
        *,
        artifact_type: Literal["prompt", "recipe"],
        update_original: bool = False,
    ) -> None:
        artifact_label = artifact_type.title()
        if editor_state.issues:
            self.notify(
                f"{artifact_label} save unavailable — resolve the highlighted block errors first.",
                severity="warning",
            )
            return
        try:
            target_state = set_artifact_type(editor_state, artifact_type)
        except ValueError:
            message = (
                RECIPE_MAPPED_CONTEXT_BLOCKED_COPY
                if artifact_type == "recipe" and not editor_state.can_save_as_recipe
                else f"{artifact_label} save unavailable — the structured blocks are not valid for that artifact type."
            )
            self.notify(message, severity="warning")
            return
        if not self._supports_structured_save(artifact_type):
            source = self.state.selected_source or self.state.source
            if source not in self._capabilities_by_source:
                try:
                    self._capabilities_by_source[source] = await _maybe_await(
                        self._capabilities(source)
                    )
                except Exception:
                    pass
        if not self._supports_structured_save(artifact_type):
            self.notify(
                f"{artifact_label} save is unavailable — the selected source does not support this structured artifact kind.",
                severity="warning",
            )
            return
        record = self._selected_record or {}
        definition = target_state.definition
        payload = {
            "source": self.state.selected_source or self.state.source,
            "prompt_identifier": (
                self.state.selected_identity if update_original else None
            ),
            "expected_version": (
                self.state.selected_version if update_original else None
            ),
            "name": str(record.get("name") or "Untitled Prompt")
            + ("" if update_original else " copy"),
            "author": record.get("author"),
            "details": record.get("details"),
            "keywords": record.get("keywords"),
            "system_prompt": editor_state.compiled_system,
            "user_prompt": editor_state.compiled_user,
            "prompt_format": "structured",
            "prompt_schema_version": 2,
            "prompt_definition": _definition_mapping(definition),
            "artifact_type": artifact_type,
        }
        try:
            saved = await _maybe_await(self._save(**payload))
        except Exception:
            self.notify(
                "Prompt save failed — the working copy is unchanged. Retry after checking the selected source.",
                severity="error",
            )
            return
        if artifact_type == "recipe":
            self._show_recipe_saved_confirmation(saved)
            self.notify("Recipe saved as a new artifact.")
            return
        if not isinstance(saved, Mapping):
            self.notify(
                "Prompt saved, but its new identity was not returned. Reload the Library before updating it.",
                severity="warning",
            )
            return
        saved_record = dict(saved)
        try:
            identity = _saved_record_identifier(saved_record)
        except ValueError:
            self.notify(
                "Prompt saved, but its new identity was not returned. Reload the Library before updating it.",
                severity="warning",
            )
            return
        source_value = str(saved_record.get("backend") or "")
        selected_source: PromptSource = (
            source_value
            if source_value in {"local", "server"}
            else self.state.selected_source or self.state.source
        )  # type: ignore[assignment]
        self._selected_record = saved_record
        try:
            self._decoded = decode_prompt_artifact(saved_record)
        except (TypeError, ValueError):
            self._decoded = None
        if self._decoded is not None and not self._decoded.compatibility_stale:
            try:
                self.query_one(
                    "#console-prompts-compatibility-stale", Static
                ).display = False
            except NoMatches:
                pass
        self._editor_state = editor_state
        self.state = (
            self.state.select(
                identity=identity,
                version=_record_version(saved_record),
                source=selected_source,
                capabilities=self.state.selected_capabilities,
            )
            .as_unsaved_copy(False)
            .with_dirty(False)
        )
        self.query_one("#console-prompts-location", Static).update(
            self._location_copy(self.state.mode)
        )
        self._sync_editor_host_gates()
        self.notify("Prompt saved.")

    def _selected_draft_target(self) -> tuple[int, int]:
        """Return the selected draft's local ID and reviewed version."""

        record = self._selected_record or {}
        draft_id = record.get("draft_id")
        version = self.state.selected_version
        if type(draft_id) is not int or draft_id < 1 or type(version) is not int:
            raise ValueError("The selected draft is no longer available.")
        return draft_id, version

    def _reset_draft_delete_confirmation(self) -> None:
        """Disarm hard deletion after any non-delete editor interaction."""

        try:
            self._draft_editor().reset_delete_confirmation()
        except NoMatches:
            pass

    def _draft_editor(self) -> ConsolePromptDraftEditor:
        """Return the first-use Draft Shelf editor mounted for edit mode."""
        from .console_prompt_draft_editor import ConsolePromptDraftEditor

        return self.query_one(ConsolePromptDraftEditor)

    def _replace_cached_draft_row(self, updated: Mapping[str, Any]) -> None:
        """Keep the shelf row truthful when returning after an in-place update."""

        selected_identity = self.state.selected_identity
        if not selected_identity or self.browse_result.source != "draft_shelf":
            return
        replaced = False
        items: list[Mapping[str, Any]] = []
        for item in self.browse_result.items:
            try:
                matches = _record_identifier(item) == selected_identity
            except ValueError:
                matches = False
            if matches:
                items.append(updated)
                replaced = True
            else:
                items.append(item)
        if replaced:
            self.browse_result = replace(self.browse_result, items=tuple(items))

    async def _update_selected_draft(self) -> None:
        editor = self._draft_editor()
        editor.reset_delete_confirmation()
        if self._update_draft is None:
            editor.show_status("Draft update is unavailable.", error=True)
            return
        content = editor.content
        if not content.strip():
            editor.show_status("A saved draft cannot be empty.", error=True)
            return
        try:
            draft_id, version = self._selected_draft_target()
            raw = await _maybe_await(
                self._update_draft(
                    draft_id=draft_id,
                    content=content,
                    expected_version=version,
                )
            )
            if not isinstance(raw, Mapping):
                raise TypeError("Draft update did not return the saved revision.")
            updated = dict(raw)
            updated_version = _record_version(updated)
            if updated_version is None:
                raise ValueError("Draft update did not return a version.")
        except Exception as exc:  # noqa: BLE001 - surface backend refusal in-place
            editor.show_status(
                str(exc).strip()
                or "Draft update failed. Reload the shelf and try again.",
                error=True,
            )
            return
        self._replace_cached_draft_row(updated)
        self._selected_record = updated
        self.state = self.state.select(
            identity=_record_identifier(updated),
            version=updated_version,
            source="draft_shelf",
            capabilities=self.state.selected_capabilities,
        ).with_dirty(False)
        editor.show_status("Draft updated.")

    async def _insert_selected_draft(self) -> None:
        editor = self._draft_editor()
        editor.reset_delete_confirmation()
        if self._insert_draft is None:
            editor.show_status("Insert is unavailable.", error=True)
            return
        try:
            inserted = await _maybe_await(self._insert_draft(editor.content))
        except Exception:  # noqa: BLE001 - keep editor and composer intact on refusal
            editor.show_status(
                "The draft could not be inserted. The composer was unchanged.",
                error=True,
            )
            return
        if not inserted:
            editor.show_status(
                "The active Console changed. Reopen the shelf and try again.",
                error=True,
            )
            return
        self.state = self.state.with_dirty(False)
        self.dismiss_safe_once(None)

    async def _delete_selected_draft(self) -> None:
        editor = self._draft_editor()
        if not editor.delete_armed:
            editor.arm_delete()
            return
        if self._delete_draft is None:
            editor.reset_delete_confirmation()
            editor.show_status("Draft deletion is unavailable.", error=True)
            return
        try:
            draft_id, version = self._selected_draft_target()
            deleted = await _maybe_await(
                self._delete_draft(
                    draft_id=draft_id,
                    expected_version=version,
                )
            )
            if deleted is not True:
                raise ValueError("Draft deletion was not confirmed.")
        except Exception as exc:  # noqa: BLE001 - surface backend refusal in-place
            editor.reset_delete_confirmation()
            editor.show_status(
                str(exc).strip()
                or "Draft deletion failed. Reload the shelf and try again.",
                error=True,
            )
            return
        self.state = self.state.with_dirty(False).go_back().begin_search()
        await self._mount_mode("browse")
        await self.reload_browse(token_already_started=True)
        self.call_after_refresh(self._browse_widget_focus_search)

    async def _promote_selected_draft(self) -> None:
        editor = self._draft_editor()
        editor.reset_delete_confirmation()
        name = editor.library_name
        if not name:
            editor.show_status(
                "Add a Prompt name before saving to Library.", error=True
            )
            return
        if not editor.content.strip():
            editor.show_status(
                "Draft content must contain non-whitespace text before saving to Library.",
                error=True,
            )
            return
        try:
            saved = await _maybe_await(
                self._save(
                    source="local",
                    name=name,
                    system_prompt="",
                    user_prompt=editor.content,
                    artifact_type="prompt",
                    prompt_format="legacy",
                )
            )
            if not isinstance(saved, Mapping):
                raise TypeError("Library save did not return the new Prompt.")
            prompt_id = saved.get("local_id")
            if type(prompt_id) is not int:
                raw_id = saved.get("id")
                prompt_id = int(raw_id) if str(raw_id or "").isdecimal() else None
            if type(prompt_id) is not int or prompt_id < 1:
                raise ValueError("Library save did not return a local Prompt ID.")
        except Exception as exc:  # noqa: BLE001 - preserve draft on Library failure
            editor.show_status(
                str(exc).strip() or "The Prompt could not be saved to Library.",
                error=True,
            )
            return
        collection_id = editor.selected_collection_id
        if collection_id is not None and self._assign_draft_collection is not None:
            try:
                await _maybe_await(
                    self._assign_draft_collection(
                        prompt_id=prompt_id,
                        collection_ids=(collection_id,),
                    )
                )
            except Exception:  # noqa: BLE001 - Prompt save already committed
                editor.show_status(
                    "Prompt saved to Library, but collection assignment failed.",
                    error=True,
                )
                return
        editor.show_status("Prompt saved to Library. The Draft Shelf copy was kept.")

    def _show_recipe_saved_confirmation(self, saved: Any) -> None:
        """Expose the Library destination when a saved Recipe has an identity."""

        try:
            panel = self.query_one(
                "#console-prompts-recipe-save-confirmation-panel", Vertical
            )
            confirmation = self.query_one(
                "#console-prompts-recipe-save-confirmation", Static
            )
            open_library = self.query_one("#console-prompts-open-saved-recipe", Button)
        except NoMatches:
            return
        record = dict(saved) if isinstance(saved, Mapping) else {}
        name = str(record.get("name") or "Recipe").strip() or "Recipe"
        target: tuple[PromptSource, str] | None = None
        source_value = str(record.get("backend") or "")
        source: PromptSource = (
            source_value
            if source_value in {"local", "server"}
            else self.state.selected_source or self.state.source
        )  # type: ignore[assignment]
        local_id = record.get("local_id")
        if source == "local" and type(local_id) is int and local_id > 0:
            identity = str(local_id)
        elif source == "local" and str(record.get("id") or "").isdecimal():
            identity = str(record["id"])
        else:
            try:
                identity = _saved_record_identifier(record)
            except ValueError:
                identity = ""
        if source == "local" and identity.isdecimal():
            target = (source, identity)
        self._saved_recipe_library_target = target
        confirmation.update(f"{name} saved to Library > Prompts as a Recipe.")
        panel.display = True
        open_library.display = True
        open_library.disabled = target is None or self._open_library_prompt is None
        open_library.can_focus = not open_library.disabled
        if open_library.disabled:
            open_library.tooltip = (
                "Deep link available only for local recipes; open Library > "
                "Prompts and select its source."
                if identity
                else "Reload Library > Prompts to find this Recipe; its saved "
                "identity was not returned."
            )
            return
        open_library.tooltip = "Open the newly saved Recipe in Library > Prompts."
        self.call_after_refresh(self._focus_widget, "console-prompts-open-saved-recipe")

    @on(Button.Pressed)
    async def _shell_button(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if button_id == "console-prompt-draft-update":
            event.stop()
            await self._update_selected_draft()
        elif button_id == "console-prompt-draft-insert":
            event.stop()
            await self._insert_selected_draft()
        elif button_id == "console-prompt-draft-delete":
            event.stop()
            await self._delete_selected_draft()
        elif button_id == "console-prompt-draft-promote":
            event.stop()
            await self._promote_selected_draft()
        elif button_id == "console-prompts-back":
            event.stop()
            await self._back_internal()
        elif button_id == "console-prompts-close":
            event.stop()
            self._request_close()
        elif button_id == "console-prompts-keep-editing":
            event.stop()
            self._keep_editing()
        elif button_id == "console-prompts-discard":
            event.stop()
            self._hide_dirty_guard()
            self.state = self.state.with_dirty(False)
            await self._back_internal(discard=True)
        elif button_id == "console-prompts-structured-recipe":
            event.stop()
            await self.enter_mode("recipe")
        elif button_id == "console-prompts-auto-improve":
            event.stop()
            self._begin_improvement_activation("auto")
        elif button_id == "console-prompts-review-improve":
            event.stop()
            self._begin_improvement_activation("review")
        elif button_id == "console-prompts-configure-provider":
            event.stop()
            if self._configure_provider is not None:
                await _maybe_await(self._configure_provider())
        elif button_id == "console-prompts-improvement-cancel":
            event.stop()
            self._cancel_improvement()
        elif button_id == "console-prompts-improvement-retry":
            event.stop()
            if self._last_improvement_mode is not None:
                self._begin_improvement(self._last_improvement_mode)
        elif button_id == "console-prompts-persistence-retry":
            event.stop()
            await self._retry_persistence()
        elif button_id == "console-prompts-open-saved-recipe":
            event.stop()
            target = self._saved_recipe_library_target
            if target is None or self._open_library_prompt is None:
                return
            opened = await _maybe_await(self._open_library_prompt(*target))
            if opened:
                self.dismiss_safe_once(None)
        elif button_id == "console-prompts-review-apply":
            event.stop()
            generation = self._claim_apply_transaction()
            if generation is not None:
                self.run_worker(
                    self._apply_review_candidate(generation),
                    exclusive=False,
                    group=f"console-prompts-apply-{id(self)}",
                )
        elif button_id == "console-prompts-recipe-outcome-first":
            event.stop()
            self._recipe_source = None
            self._recipe_source_id = "builtin:outcome-first"
            self._recipe_version = 0
            definition = outcome_first_recipe()
            self._recipe_source_fingerprint = _fingerprint_definition(definition)
            await self._mount_recipe_editor(
                definition,
                initially_hidden_block_ids=_OUTCOME_FIRST_OPTIONAL_BLOCK_IDS,
            )
        elif button_id == "console-prompts-recipe-blank":
            event.stop()
            self._recipe_source = None
            self._recipe_source_id = "builtin:blank"
            self._recipe_version = 0
            definition = blank_recipe()
            self._recipe_source_fingerprint = _fingerprint_definition(definition)
            await self._mount_recipe_editor(definition)
        elif button_id == "console-prompts-recipe-saved":
            event.stop()
            self._recipe_selecting = True
            await self.enter_mode("browse", focus_id="console-prompts-search")
        elif button_id == "console-prompts-recipe-fill":
            event.stop()
            self._begin_improvement_activation("recipe")
        elif button_id == "console-prompts-convert":
            event.stop()
            record = self._selected_record or {}
            decomposition = decompose_legacy_lanes(
                str(record.get("system_prompt") or ""),
                str(record.get("user_prompt") or ""),
            )
            self._editor_state = PromptBlockEditorState.from_definition(
                artifact_type="prompt",
                definition=decomposition.definition,
                system_origin=decomposition.system_origin,
                user_origin=decomposition.user_origin,
            )
            self.state = self.state.as_unsaved_copy(True).with_dirty(False)
            await self._mount_mode("edit")

    def action_back(self) -> None:
        if self.query_one("#console-prompts-dirty-guard", Vertical).display:
            self._keep_editing()
            return
        self.run_worker(
            self._back_internal(),
            exclusive=False,
            group=f"console-prompts-back-{id(self)}",
        )


__all__ = [
    "ConsolePromptsModal",
    "ConsolePromptsResult",
    "ConsolePromptsApplyOutcome",
    "ConsoleRecipeApplyGuard",
    "ConsoleSavedPromptApplyGuard",
]
