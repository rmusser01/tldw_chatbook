"""Ephemeral metadata for the llama.cpp Lab's selected GGUF."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING

from textual import events, on
from textual.widgets import Button, Collapsible, Static

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
    GGUFModelDetails,
    GGUFSourceError,
    GGUFSourceSelection,
    gguf_source_failure_message,
    inspect_selected_gguf,
    selected_gguf_identity,
)
from tldw_chatbook.Model_Artifacts import (
    ArtifactError,
    ArtifactLeaseError,
    ModelArtifactService,
)
from tldw_chatbook.Model_Artifacts.gguf_admission import (
    GGUFError,
    GGUFSourceChangedError,
)

if TYPE_CHECKING:
    from textual.timer import Timer

_CHECK_INTERVAL = 1.0
_READING = "Reading the selected GGUF header…"
_UNAVAILABLE = "GGUF model details unavailable. Check the selected source and retry."


def _details_text(details: GGUFModelDetails) -> str:
    metadata = details.metadata

    def count(value: int | None, unit: str = "") -> str:
        return f"{value:,}{unit}" if value is not None else "Unknown"

    def encoder(value: bool | None) -> str:
        if value is None:
            return "Unknown"
        return "Declared" if value else "Declared absent"

    rows = [
        f"Architecture  {metadata.architecture if len(metadata.architecture) <= 64 else 'Unknown'}",
        f"GGUF file size  {count(details.identity.size_bytes, ' bytes')}",
        f"Declared model size  {metadata.size_label or 'Unknown'}",
        f"Tensor elements in this file  {count(metadata.tensor_elements)}",
        f"Training context  {count(metadata.training_context, ' tokens')}",
        f"Vision encoder hint  {encoder(metadata.vision_encoder)}",
        f"Audio encoder hint  {encoder(metadata.audio_encoder)}",
    ]
    if metadata.vision_encoder or metadata.audio_encoder:
        rows.append(
            "Check the model’s projector setup before using image or audio input."
        )
    return "\n".join(rows)


class LlamaCppModelDetails(Collapsible):
    """Keep one bounded observation for the visible, current source."""

    def __init__(
        self,
        source: Callable[[], GGUFSourceSelection | None],
        service: Callable[[], ModelArtifactService],
    ) -> None:
        self._read = Button("Read model details", id="llamacpp-read-model-details")
        self._status = Static(
            "",
            id="llamacpp-model-details-status",
            classes="gguf-source-status",
            markup=False,
        )
        super().__init__(
            self._read,
            self._status,
            title="GGUF model details",
            collapsed=True,
            id="llamacpp-model-details",
        )
        self._source = source
        self._service = service
        self._selection: GGUFSourceSelection | None = None
        self._generation = 0
        self._busy = False
        self._read_requested = False
        self._details: GGUFModelDetails | None = None
        self._message = ""
        self._identity_timer: Timer | None = None

    def on_mount(self) -> None:
        self.call_after_refresh(self.source_changed)

    def _stop_identity_checks(self) -> None:
        if self._identity_timer is not None:
            self._identity_timer.stop()
            self._identity_timer = None

    def _visible(self) -> bool:
        return (
            self.is_attached
            and not self.collapsed
            and self.screen is self.app.screen
            and all(node.display for node in self.ancestors_with_self)
        )

    def source_changed(self) -> None:
        """Clear an old source's presentation as soon as the selector changes."""
        selection = self._source()
        if selection != self._selection:
            self._selection = selection
            self.deactivate()
        else:
            self._render_details()

    def deactivate(self) -> None:
        """Revoke the observation and any pending publication."""
        self._generation += 1
        self._details = None
        self._message = ""
        self._read_requested = False
        self._stop_identity_checks()
        self._render_details()

    def on_unmount(self) -> None:
        self.deactivate()

    @on(Collapsible.Toggled)
    def _visibility_changed(self, event: Collapsible.Toggled) -> None:
        if event.collapsible is not self:
            return
        if self.collapsed:
            self.deactivate()
        else:
            self.source_changed()

    @on(events.Hide)
    def _hidden(self) -> None:
        self.deactivate()

    def _sync_source(self) -> None:
        self.source_changed()
        if not self._visible() and self._details is not None:
            self.deactivate()

    def _render_details(self) -> None:
        if not self.is_attached:
            return
        self._read.disabled = self._selection is None
        if self._selection is None:
            message = "Select a managed or external GGUF to read its details."
        elif self._details is not None:
            message = _details_text(self._details)
        else:
            message = self._message or "Read the header of the selected GGUF."
        if str(self._status.renderable) != message:
            self._status.update(message)

    @on(Button.Pressed, "#llamacpp-read-model-details")
    def _read_details(self, event: Button.Pressed) -> None:
        event.stop()
        self._sync_source()
        if self._selection is None or not self._visible():
            return
        if self._busy:
            if self._message != _READING:
                self._read_requested = True
                self._details = None
                self._message = _READING
                self._stop_identity_checks()
                self._render_details()
            return
        self._details = None
        self._message = _READING
        self._stop_identity_checks()
        self._run_check(read=True)

    def _check_current(self) -> None:
        if not self._visible() and self._details is None:
            return
        self._sync_source()
        if self._details is not None and not self._busy and self._visible():
            self._run_check(read=False)

    def _run_check(self, *, read: bool) -> None:
        if self._selection is None:
            return
        self._busy = True
        self.run_worker(
            self._check(self._selection, self._generation, read=read),
            group="llamacpp-model-details",
            exclusive=True,
        )
        self._render_details()

    async def _check(
        self, selection: GGUFSourceSelection, generation: int, *, read: bool
    ) -> None:
        try:
            if read:
                details = await asyncio.to_thread(
                    inspect_selected_gguf, selection, self._service
                )
                if not self._current(selection, generation):
                    return
                current = await asyncio.to_thread(
                    selected_gguf_identity, selection, self._service
                )
                if details.identity != current:
                    raise GGUFSourceChangedError("GGUF source changed")
                if self._current(selection, generation):
                    self._details = details
                    self._message = ""
                    self._identity_timer = self.set_interval(
                        _CHECK_INTERVAL, self._check_current
                    )
            elif self._details is not None:
                current = await asyncio.to_thread(
                    selected_gguf_identity, selection, self._service
                )
                if (
                    self._current(selection, generation)
                    and self._details is not None
                    and current != self._details.identity
                ):
                    self._source_replaced()
        except (
            GGUFError,
            GGUFSourceError,
            ArtifactError,
            ArtifactLeaseError,
            RecoveryRequired,
            OSError,
            ValueError,
        ) as error:
            if self._current(selection, generation):
                self._details = None
                if not read or isinstance(error, GGUFSourceChangedError):
                    self._source_replaced()
                else:
                    self._message = (
                        gguf_source_failure_message(error)
                        if isinstance(
                            error, (GGUFSourceError, ArtifactError, ArtifactLeaseError)
                        )
                        else _UNAVAILABLE
                    )
        finally:
            self._busy = False
            if self._read_requested:
                self._read_requested = False
                self._sync_source()
                if self._selection is not None and self._visible():
                    self._message = _READING
                    self._run_check(read=True)
            self._render_details()

    def _current(self, selection: GGUFSourceSelection, generation: int) -> bool:
        return (
            generation == self._generation
            and self._visible()
            and selection == self._source()
        )

    def _source_replaced(self) -> None:
        self._details = None
        self._stop_identity_checks()
        self._message = (
            "The selected GGUF changed or is unavailable. Read its details again."
        )
