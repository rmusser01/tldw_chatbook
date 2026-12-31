"""Session-local projector setup for the selected llama.cpp GGUF."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from rich.text import Text
from textual import on
from textual.containers import Horizontal
from textual.widgets import Button, Collapsible, Input, Label, Select, Static
from textual.worker import Worker, WorkerState

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
    GGUFSourceMode,
    GGUFSourceSelection,
    selected_gguf_identity,
)
from tldw_chatbook.LLM_Management.llamacpp_projector_sources import (
    ManagedProjectorChoice,
    ProjectorMode,
    ProjectorSelection,
    ProjectorSourceError,
    observe_external_projector,
    projector_choices,
)
from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
    LlamaCppLaunchValidationError,
)
from tldw_chatbook.Model_Artifacts import (
    ArtifactError,
    ArtifactLeaseError,
    ArtifactLeaseTimeoutError,
    ArtifactRef,
    ModelArtifactService,
)
from tldw_chatbook.Model_Artifacts.gguf_admission import (
    GGUFSourceIdentity,
    open_local_gguf,
)
from tldw_chatbook.Utils.prune_safe_select import PruneSafeSelect

if TYPE_CHECKING:
    from textual.app import App
    from textual.screen import Screen
    from textual.timer import Timer

    from tldw_chatbook.Widgets.enhanced_file_picker import EnhancedFileOpen

_UNAVAILABLE = "The model or projector changed or is unavailable. Choose a projector again or clear it."
_CHECKING = "Wait for the selected projector check to finish."
_EVIDENCE = {
    "bundle": "Declared bundle",
    "same_revision": "Same pinned revision",
    "manual": "Manual pairing",
}
_SOURCE_ERRORS = (
    ArtifactError,
    ArtifactLeaseError,
    OSError,
    RecoveryRequired,
    ValueError,
)


def active_projector_model(
    selection: GGUFSourceSelection | None,
) -> GGUFSourceSelection | None:
    """Keep only the active model authority in a projector binding."""
    if selection is not None:
        if selection.mode is GGUFSourceMode.MANAGED and selection.managed_ref:
            return GGUFSourceSelection(
                selection.mode, managed_ref=selection.managed_ref
            )
        if selection.mode is GGUFSourceMode.EXTERNAL and selection.external_path:
            return GGUFSourceSelection(
                selection.mode, external_path=selection.external_path
            )
    return None


@dataclass(frozen=True, slots=True)
class ProjectorDraft:
    """The projector and observations for one model in the current app session.

    A missing selection in a retained binding means a previously chosen
    companion became unavailable. The absence of a binding means Unset.
    """

    model: GGUFSourceSelection
    selection: ProjectorSelection | None
    model_stamp: GGUFSourceIdentity | None = field(default=None, repr=False)


class LlamaCppProjectorControls(Collapsible):
    """Choose or import a companion without starting or editing a live server."""

    def __init__(
        self,
        *,
        source: Callable[[], GGUFSourceSelection | None],
        service: Callable[[], ModelArtifactService],
        draft: ProjectorDraft | None,
        on_draft_changed: Callable[[ProjectorDraft | None], None],
        can_import: Callable[[], bool],
        on_import_lane_changed: Callable[[bool], None],
    ) -> None:
        self._status = Static(
            "",
            id="llamacpp-projector-status",
            classes="gguf-source-status",
            markup=False,
        )
        self._managed = PruneSafeSelect(
            [],
            prompt="Choose a managed projector",
            id="llamacpp-projector-managed",
            classes="form-select",
            compact=True,
            disabled=True,
        )
        selection = draft.selection if draft else None
        initial_path = selection.external_path if selection else None
        self._path = Input(
            value=str(initial_path) if initial_path else "",
            placeholder="/path/to/projector.gguf",
            id="llamacpp-projector-path",
            classes="form-input",
            disabled=True,
        )
        self._browse_button = Button(
            "Browse…", id="llamacpp-projector-browse", disabled=True
        )
        self._external_button = Button(
            "Use external projector",
            id="llamacpp-projector-use-external",
            disabled=True,
        )
        self._import_button = Button(
            "Import as managed projector",
            id="llamacpp-projector-import",
            disabled=True,
        )
        self._clear_button = Button(
            "Clear projector", id="llamacpp-projector-clear", disabled=True
        )
        self._refresh_button = Button("Refresh list", id="llamacpp-projector-refresh")
        super().__init__(
            self._status,
            Label("Managed projector", classes="form-label"),
            self._managed,
            Horizontal(self._refresh_button, self._clear_button, classes="form-row"),
            Label("External GGUF", classes="form-label"),
            self._path,
            Horizontal(self._browse_button, self._external_button, classes="form-row"),
            self._import_button,
            title="Projector",
            collapsed=True,
            id="llamacpp-projector",
        )
        self._source = source
        self._service = service
        self._on_draft_changed = on_draft_changed
        self._can_import = can_import
        self._on_import_lane_changed = on_import_lane_changed
        self._draft = draft
        self._model = draft.model if draft else None
        self._committed_text = self._path.value
        self._choices: tuple[ManagedProjectorChoice, ...] = ()
        self._rendered_choices: tuple[ManagedProjectorChoice, ...] = ()
        self._notice = ""
        self._generation = 0
        self._cancel_choice: Event | None = None
        self._cancel_import: Event | None = None
        self._import_worker: Worker[None] | None = None
        self._import_entered: Event | None = None
        self._loading_inventory = False
        self._reload_inventory = False
        self._inventory_failed = False
        self._checking = False
        self._timer: Timer | None = None
        self._picker: EnhancedFileOpen | None = None

    def on_mount(self) -> None:
        self.app.screen_change_signal.subscribe(self, self._screen_changed)
        self.call_after_refresh(self.source_changed)

    def on_unmount(self) -> None:
        self.app.screen_change_signal.unsubscribe(self)
        self._retire_view()
        self._release_unstarted_import()

    def _screen_changed(self, screen: Screen) -> None:
        if self.is_attached and screen is self.screen:
            self.call_after_refresh(self.source_changed)

    def _visible(self) -> bool:
        return (
            self.is_attached
            and self.screen is self.app.screen
            and all(node.display for node in self.ancestors_with_self)
        )

    def _interactive(self) -> bool:
        return self._visible() and not self.collapsed

    def deactivate(self) -> None:
        """Fence late work on departure while retaining the exact pairing."""
        if self._picker is not None and self.app.screen is self._picker:
            return
        self._retire_view()

    def _retire_view(self) -> None:
        self._picker = None
        self._invalidate_requests()
        self._stop_timer()
        self._reload_inventory = True

    def _invalidate_requests(self) -> None:
        self._generation += 1
        if self._cancel_choice is not None:
            self._cancel_choice.set()
            self._cancel_choice = None
            self._notice = ""
        if self._cancel_import is not None:
            self._cancel_import.set()
            self._notice = ""

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def source_changed(self) -> None:
        """Clear the pairing when its exact active model changes."""
        if not self._visible():
            return
        model = self._source()
        if model != self._model:
            had_pairing = self._model is not None or self._draft is not None
            self._invalidate_requests()
            self._model = model
            self._notice = ""
            self._choices = ()
            self._inventory_failed = False
            if had_pairing:
                self._reset_path()
                self._publish(None)
            self.refresh_inventory()
        elif self._reload_inventory and not self.collapsed:
            self.refresh_inventory()
        self._update_timer()
        self._render_controls()

    def launch_draft(
        self, source: GGUFSourceSelection | None
    ) -> tuple[ProjectorSelection | None, GGUFSourceIdentity | None]:
        """Capture the current exact pairing, refusing pending or lost choices."""
        source = active_projector_model(source)
        if source != self._model:
            # The source widgets changed before their message reached the pane.
            # Their new draft cannot inherit the old pairing.
            if source == self._source():
                return None, None
            raise LlamaCppLaunchValidationError(
                "The model selection changed. Try Start again."
            )
        selected_ref = (
            self._draft.selection.managed_ref
            if self._draft is not None and self._draft.selection is not None
            else None
        )
        requested_ref = self._managed.selection
        if self._cancel_choice is not None or (
            requested_ref is not None and requested_ref != selected_ref
        ):
            raise LlamaCppLaunchValidationError(_CHECKING)
        if self._draft is None:
            return None, None
        draft = self._draft
        if (
            draft.selection is None
            or draft.model != source
            or (
                draft.selection.mode is ProjectorMode.EXTERNAL
                and self._path.value != self._committed_text
            )
        ):
            raise LlamaCppLaunchValidationError(_UNAVAILABLE)
        return draft.selection, draft.model_stamp

    def mark_unavailable(
        self,
        source: GGUFSourceSelection,
        selection: ProjectorSelection,
        model_stamp: GGUFSourceIdentity | None,
    ) -> None:
        """Invalidate only the draft whose exact Start-time check failed."""
        current = self._draft
        if (
            current is not None
            and current.selection is selection
            and current.model == active_projector_model(source)
            and current.model_stamp == model_stamp
        ):
            self._lose_choice(current.model)

    def _lose_choice(self, model: GGUFSourceSelection, notice: str = "") -> None:
        self._notice = notice
        self._publish(ProjectorDraft(model, None))

    def _publish(self, draft: ProjectorDraft | None) -> None:
        self._draft = draft
        self._update_timer()
        self._render_controls(sync_selection=True)
        self._on_draft_changed(draft)

    def _update_timer(self) -> None:
        live = self._draft is not None and self._draft.selection is not None
        if live and self._visible():
            if self._timer is None:
                self._timer = self.set_interval(1.0, self._check_current)
        else:
            self._stop_timer()

    def _reset_path(self) -> None:
        self._committed_text = ""
        with self._path.prevent(Input.Changed):
            self._path.value = ""

    def _render_controls(self, *, sync_selection: bool = False) -> None:
        if not self.is_attached or not self.is_mounted:
            return
        choices = self._choices
        draft = self._draft
        selection = draft.selection if draft else None
        selected_ref = selection.managed_ref if selection else None
        selected = next(
            (choice for choice in choices if choice.reference == selected_ref), None
        )
        with self._managed.prevent(Select.Changed):
            changed = choices != self._rendered_choices
            requested = self._managed.selection
            if changed:
                self._managed.set_options(
                    (
                        Text(f"{_EVIDENCE[choice.evidence]} · {choice.label}"),
                        choice.reference,
                    )
                    for choice in choices
                )
                self._rendered_choices = choices
            if changed or sync_selection:
                desired = selected_ref if sync_selection else requested or selected_ref
                self._managed.value = (
                    desired
                    if desired is not None
                    and any(choice.reference == desired for choice in choices)
                    else Select.NULL
                )
        busy = self._cancel_choice is not None or self._cancel_import is not None
        has_model = self._model is not None
        has_path = bool(self._path.value.strip())
        self._managed.disabled = busy or not choices or not has_model
        self._path.disabled = self._cancel_import is not None
        self._browse_button.disabled = busy or not has_model
        self._external_button.disabled = busy or not has_model or not has_path
        self._import_button.disabled = busy or not has_path
        self._clear_button.disabled = draft is None and not busy and not has_path
        self._refresh_button.disabled = (
            self._loading_inventory or self._cancel_import is not None
        )
        if self._notice:
            message = self._notice
        elif draft is not None and selection is None:
            message = _UNAVAILABLE
        elif selected is not None:
            message = (
                f"Managed projector · {_EVIDENCE[selected.evidence]} · {selected.label}"
            )
        elif selection is not None:
            message = (
                "Managed projector selected."
                if selected_ref
                else "External GGUF selected for this session."
            )
        elif not has_model:
            message = "Select a GGUF model to pair a projector."
        elif self._inventory_failed:
            message = "Managed projector list unavailable. Refresh the list or choose an external GGUF."
        elif self._loading_inventory:
            message = "Loading managed projectors…"
        else:
            message = "Unset. Choose a projector if your model needs one."
        if str(self._status.renderable) != message:
            self._status.update(message)
        title = "Projector"
        if draft is not None:
            title += " · selected" if selection is not None else " · unavailable"
        if title != self.title:
            self.title = title

    @on(Collapsible.Toggled)
    def _toggled(self, event: Collapsible.Toggled) -> None:
        if event.collapsible is self and not self.collapsed:
            self._reload_inventory = True
            self.source_changed()

    def refresh_inventory(self) -> None:
        """Refresh suggestions without selecting one or polling the whole store."""
        if not self._interactive():
            self._reload_inventory = True
            return
        if self._loading_inventory:
            self._reload_inventory = True
            return
        self._reload_inventory = False
        self._loading_inventory = True
        self.run_worker(
            self._load_inventory(self._model, self._generation),
            group="llamacpp-projector-inventory",
            exclusive=True,
        )
        self._render_controls()

    def _read_choices(
        self, source: GGUFSourceSelection | None
    ) -> tuple[ManagedProjectorChoice, ...]:
        installed = self._service().list_installed()
        ref = source.managed_ref if source else None
        model = next(
            (
                item.descriptor
                for item in installed
                if item.ready
                and item.error is None
                and item.descriptor is not None
                and item.descriptor.reference == ref
            ),
            None,
        )
        return projector_choices(model, installed)

    async def _load_inventory(
        self, source: GGUFSourceSelection | None, generation: int
    ) -> None:
        try:
            choices = await asyncio.to_thread(self._read_choices, source)
            if self._current(source, generation):
                self._inventory_failed = False
                self._choices = choices
                draft = self._draft
                selection = draft.selection if draft else None
                if (
                    selection is not None
                    and selection.managed_ref is not None
                    and not any(
                        choice.reference == selection.managed_ref for choice in choices
                    )
                ):
                    self._lose_choice(draft.model)
        except _SOURCE_ERRORS:
            if self._current(source, generation):
                self._inventory_failed = True
                self._choices = ()
        finally:
            self._loading_inventory = False
            if self._reload_inventory and self._interactive():
                self.refresh_inventory()
            self._render_controls()

    def _current(self, source: GGUFSourceSelection | None, generation: int) -> bool:
        return (
            self._visible()
            and generation == self._generation
            and source == self._source()
        )

    @on(Select.Changed, "#llamacpp-projector-managed")
    def _choose_managed(self, event: Select.Changed) -> None:
        event.stop()
        if isinstance(event.value, ArtifactRef) and event.value == self._managed.value:
            self._choose(reference=event.value)
        elif self._managed.selection is None and self._draft is not None:
            self._render_controls(sync_selection=True)

    @on(Input.Changed, "#llamacpp-projector-path")
    def _path_changed(self, event: Input.Changed) -> None:
        event.stop()
        if event.value != self._path.value:
            return
        draft = self._draft
        selection = draft.selection if draft else None
        if (
            selection is not None
            and selection.mode is ProjectorMode.EXTERNAL
            and event.value != self._committed_text
            and self._cancel_choice is None
        ):
            self._lose_choice(
                draft.model, "Choose Use external projector to apply the edited path."
            )
        else:
            self._render_controls()

    @on(Input.Submitted, "#llamacpp-projector-path")
    @on(Button.Pressed, "#llamacpp-projector-use-external")
    def _choose_external(self, event: Input.Submitted | Button.Pressed) -> None:
        event.stop()
        self._choose(path_text=self._path.value)

    def _choose(
        self, *, reference: ArtifactRef | None = None, path_text: str = ""
    ) -> None:
        if (
            not self._interactive()
            or self._cancel_choice is not None
            or self._cancel_import is not None
        ):
            return
        self.source_changed()
        model = self._model
        if model is None or (reference is None and not path_text.strip()):
            self._render_controls()
            return
        # Freeze the replacement's authority before the async check. A Start
        # cannot fall back to the prior projector while this edit is pending.
        cancel = Event()
        self._cancel_choice = cancel
        self._notice = _CHECKING
        self._on_draft_changed(self._draft)
        self._render_controls()
        self.run_worker(
            self._check_choice(model, reference, path_text, self._generation, cancel),
            group="llamacpp-projector-choice",
            exclusive=True,
        )

    def _model_stamp(self, source: GGUFSourceSelection) -> GGUFSourceIdentity | None:
        if source.mode is GGUFSourceMode.EXTERNAL:
            return selected_gguf_identity(source, self._service)
        return None

    def _managed_stamp(
        self, reference: ArtifactRef, *, cancelled: Callable[[], bool]
    ) -> GGUFSourceIdentity:
        with self._service().acquire_llamacpp_artifacts(
            None, reference, cancelled=cancelled
        ) as lease:
            path = lease.handle.projector_path
            if path is None:
                raise ProjectorSourceError(_UNAVAILABLE)
            with open_local_gguf(path) as opened:
                return opened.identity

    def _inspect_choice(
        self,
        model: GGUFSourceSelection,
        reference: ArtifactRef | None,
        path_text: str,
        cancel: Event,
    ) -> ProjectorDraft:
        model_stamp = self._model_stamp(model)
        if reference is None:
            selection = observe_external_projector(Path(path_text), self._service())
        else:
            selection = ProjectorSelection(
                ProjectorMode.MANAGED,
                managed_ref=reference,
                managed_stamp=self._managed_stamp(reference, cancelled=cancel.is_set),
            )
        if self._model_stamp(model) != model_stamp:
            raise ProjectorSourceError(_UNAVAILABLE)
        return ProjectorDraft(model, selection, model_stamp)

    async def _check_choice(
        self,
        model: GGUFSourceSelection,
        reference: ArtifactRef | None,
        path_text: str,
        generation: int,
        cancel: Event,
    ) -> None:
        try:
            draft = await asyncio.to_thread(
                self._inspect_choice, model, reference, path_text, cancel
            )
        except _SOURCE_ERRORS as error:
            if self._current(model, generation):
                message = (
                    str(error)
                    if isinstance(error, ProjectorSourceError)
                    else _UNAVAILABLE
                )
                self._lose_choice(model, message)
        else:
            if self._current(model, generation):
                if reference is None and self._path.value != path_text:
                    self._lose_choice(
                        model, "Choose Use external projector to apply the edited path."
                    )
                else:
                    if reference is None:
                        self._committed_text = path_text
                    else:
                        self._reset_path()
                    self._notice = ""
                    self._publish(draft)
        finally:
            if self._cancel_choice is cancel:
                self._cancel_choice = None
            self._render_controls()

    @on(Button.Pressed, "#llamacpp-projector-browse")
    def _browse(self, event: Button.Pressed) -> None:
        event.stop()
        if not self._interactive() or self._picker is not None:
            return
        from tldw_chatbook.Third_Party.textual_fspicker import Filters
        from tldw_chatbook.Widgets.enhanced_file_picker import EnhancedFileOpen

        generation = self._generation
        picker = EnhancedFileOpen(
            location=Path.home(),
            title="Choose a projector GGUF",
            filters=Filters(
                ("GGUF files", lambda path: path.suffix.casefold() == ".gguf")
            ),
            context="llamacpp_projector",
            remember_location=False,
            preserve_selected_path=True,
            select_button="Choose",
        )
        self._picker = picker

        def choose(result: Path | list[Path] | None) -> None:
            if self._picker is picker:
                self._picker = None
                if isinstance(result, Path):
                    self.call_after_refresh(self._browse_result, generation, result)

        self.app.push_screen(picker, choose)

    def _browse_result(self, generation: int, path: Path) -> None:
        if generation == self._generation and self._interactive():
            with self._path.prevent(Input.Changed):
                self._path.value = str(path)
            self._choose(path_text=self._path.value)

    @on(Button.Pressed, "#llamacpp-projector-refresh")
    def _refresh_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.refresh_inventory()

    @on(Button.Pressed, "#llamacpp-projector-clear")
    def _clear(self, event: Button.Pressed) -> None:
        event.stop()
        self._invalidate_requests()
        self._reset_path()
        self._notice = ""
        self._publish(None)

    @on(Button.Pressed, "#llamacpp-projector-import")
    def _import(self, event: Button.Pressed) -> None:
        event.stop()
        if (
            not self._interactive()
            or self._cancel_import is not None
            or self._cancel_choice is not None
        ):
            return
        if not self._can_import():
            self._notice = (
                "Another model operation is running. Try again when it finishes."
            )
            self._render_controls()
            return
        value = self._path.value
        if not value.strip():
            return
        self.source_changed()
        if value != self._path.value:
            return
        cancel = Event()
        self._cancel_import = cancel
        self._notice = "Importing managed projector…"
        self._on_import_lane_changed(True)
        self._render_controls()
        entered = Event()
        self._import_entered = entered
        self._import_source = self._model
        self._import_generation = self._generation
        app = self.app
        self._import_worker = self.run_worker(
            lambda: self._copy_projector(app, Path(value), cancel, entered),
            group="llamacpp-projector-import",
            exclusive=True,
            thread=True,
            exit_on_error=False,
        )

    def _copy_projector(
        self, app: App, path: Path, cancel: Event, entered: Event
    ) -> None:
        entered.set()
        imported = False
        try:
            if not cancel.is_set():
                self._service().import_local_projector(path, cancelled=cancel.is_set)
                imported = True
        except _SOURCE_ERRORS:
            pass
        finally:
            app.call_from_thread(self._import_finished, cancel, imported)

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        if event.worker is self._import_worker and event.state is WorkerState.CANCELLED:
            self._release_unstarted_import()

    def _release_unstarted_import(self) -> None:
        if self._import_entered is not None and not self._import_entered.is_set():
            # A cancelled worker may never enter its synchronous body.
            # In that case only this view can retire the reserved host lane.
            if self._cancel_import is not None:
                self._cancel_import.set()
                self._import_finished(self._cancel_import, False)

    def _import_finished(self, cancel: Event, imported: bool) -> None:
        if self._cancel_import is not cancel:
            return
        self._cancel_import = None
        self._import_entered = None
        self._import_worker = None
        self._on_import_lane_changed(False)
        if self._current(self._import_source, self._import_generation):
            if imported:
                self._notice = (
                    "Projector imported. Choose it from the managed list to use it."
                )
                if self._draft is None or self._draft.selection is None:
                    self._reset_path()
            elif cancel.is_set():
                self._notice = ""
            else:
                self._notice = "Projector import failed. Choose a readable projector GGUF and retry."
        self.refresh_inventory()
        self._render_controls()

    def _check_current(self) -> None:
        draft = self._draft
        if (
            draft is not None
            and draft.selection is not None
            and self._visible()
            and not self._checking
            and self._cancel_choice is None
        ):
            self._checking = True
            self.run_worker(
                self._observe_current(draft, self._generation),
                group="llamacpp-projector-observe",
                exclusive=True,
            )

    def _still_available(self, draft: ProjectorDraft) -> bool:
        selection = draft.selection
        if selection is None or self._model_stamp(draft.model) != draft.model_stamp:
            return False
        if selection.external_path is not None:
            with open_local_gguf(selection.external_path) as opened:
                return opened.identity == selection.external_stamp
        ref = selection.managed_ref
        return (
            ref is not None
            and self._managed_stamp(ref, cancelled=lambda: False)
            == selection.managed_stamp
        )

    async def _observe_current(self, draft: ProjectorDraft, generation: int) -> None:
        try:
            available = await asyncio.to_thread(self._still_available, draft)
        except (ArtifactLeaseTimeoutError, RecoveryRequired):
            return
        except _SOURCE_ERRORS:
            available = False
        finally:
            self._checking = False
        if (
            not available
            and self._draft is draft
            and self._current(draft.model, generation)
        ):
            self._lose_choice(draft.model)
