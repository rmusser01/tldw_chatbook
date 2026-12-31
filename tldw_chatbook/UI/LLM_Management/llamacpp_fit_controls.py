"""One-launch fitting controls and source-labelled local memory guidance."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from time import monotonic
from typing import TYPE_CHECKING

from textual import on
from textual.containers import Horizontal
from textual.widgets import Button, Collapsible, Input, Label, Select, Static

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
    GGUFSourceMode,
    GGUFSourceSelection,
)
from tldw_chatbook.LLM_Management.llamacpp_fit import (
    FitLaunchDraft,
    is_reviewed_fit_model,
)
from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
    LlamaCppLaunchValidationError,
)
from tldw_chatbook.Model_Artifacts import ArtifactError, ArtifactLeaseError
from tldw_chatbook.Model_Artifacts.gguf_admission import (
    MAX_GGUF_SHARDS,
    GGUFError,
    GGUFSourceIdentity,
    inspect_gguf_structure,
    model_part_paths,
    open_local_gguf,
)
from tldw_chatbook.Model_Artifacts.machine_memory import (
    AcceleratorSource,
    MachineMemorySnapshot,
    MemoryKind,
    format_gib,
    ram_working_budget_bytes,
)
from tldw_chatbook.Utils.prune_safe_select import PruneSafeSelect

if TYPE_CHECKING:
    from textual.worker import Worker

    from tldw_chatbook.LLM_Management.llamacpp_fit import RequestedLaunchSettings
    from tldw_chatbook.LLM_Management.llamacpp_launch_preview import RuntimeLaunchDraft
    from tldw_chatbook.LLM_Management.llamacpp_observations import (
        EffectiveLaunchSettings,
    )
    from tldw_chatbook.Model_Artifacts import ModelArtifactService

_REFRESH_SECONDS = 60
_MEMORY_SOURCES = {
    AcceleratorSource.NVIDIA_SMI: "NVIDIA SMI",
    AcceleratorSource.LINUX_DRM: "Linux DRM",
}
_FIT_LABELS = (
    ("Runtime default", "default"),
    ("Manual · disable runtime fitting", "manual"),
    ("Fit on next Start", "fit"),
)
_SETTINGS = (
    ("Total context", "context_total"),
    ("Parallel slots", "slots"),
    ("K cache", "cache_type_k"),
    ("V cache", "cache_type_v"),
    ("Logical batch", "batch_size"),
    ("Physical batch", "ubatch_size"),
    ("Generation threads", "threads"),
    ("Batch threads", "threads_batch"),
    ("Flash attention", "flash_attention"),
    ("Device", "device"),
    ("GPU layers", "gpu_layers"),
)


@dataclass(frozen=True, slots=True)
class FitSelection:
    """Resolved widgets and their selected source for one Lab draft."""

    source: GGUFSourceSelection | None
    model_label: str
    projector_label: str
    projector_clear: bool
    runtime: RuntimeLaunchDraft | None
    runtime_label: str
    cpu_layers_only: bool


@dataclass(frozen=True, slots=True)
class _ModelEvidence:
    size_bytes: int
    parts: int
    training_context: int | None
    fit_identity: GGUFSourceIdentity | None


def _model_evidence(
    selection: GGUFSourceSelection, service: Callable[[], ModelArtifactService]
) -> _ModelEvidence:
    """Read the exact payload group through the existing GGUF validators."""
    with ExitStack() as acquired:
        if selection.mode is GGUFSourceMode.MANAGED:
            store = service()
            lease = acquired.enter_context(
                store.acquire_llamacpp_artifacts(selection.managed_ref, None)
            )
            parts = lease.handle.model_paths
        elif selection.external_path is not None:
            parts = tuple(
                model_part_paths(selection.external_path, max_parts=MAX_GGUF_SHARDS)
            )
        else:
            raise ValueError("No model payload")
        opened = [acquired.enter_context(open_local_gguf(part)) for part in parts]
        first = opened[0]
        metadata = inspect_gguf_structure(
            first.handle, file_size=first.identity.size_bytes
        )
        return _ModelEvidence(
            sum(part.identity.size_bytes for part in opened),
            len(opened),
            metadata.training_context,
            first.identity
            if len(opened) == 1 and is_reviewed_fit_model(metadata)
            else None,
        )


def _memory_text(
    snapshot: MachineMemorySnapshot | None, model_bytes: int | None
) -> str:
    if snapshot is None:
        return "System memory observation unavailable."
    lines = ["Observed by the OS memory probe"]
    if snapshot.total_bytes is None:
        lines.extend(
            ("Installed host RAM  Unknown", "Advisory host working budget  Unknown")
        )
    else:
        kind = " (unified pool)" if snapshot.memory_kind is MemoryKind.UNIFIED else ""
        lines.append(f"Installed host RAM{kind}  {format_gib(snapshot.total_bytes)}")
        lines.append(
            "Advisory host working budget after reserve  "
            + format_gib(ram_working_budget_bytes(snapshot.total_bytes))
        )
    available = snapshot.available_bytes
    lines.append(
        "Available host RAM at refresh  "
        + (format_gib(available) if available is not None else "Unknown")
    )
    for device in snapshot.accelerators:
        if not device.shared and device.total_bytes is not None:
            lines.append(
                f"{device.label} dedicated memory  {format_gib(device.total_bytes)} "
                f"({_MEMORY_SOURCES[device.source]}; runtime device mapping unknown)"
            )
    if not snapshot.accelerators:
        lines.append("Dedicated device memory  Unknown")
    if model_bytes is not None and available is not None and model_bytes >= available:
        lines.append(
            "The model payload is at least as large as currently available host RAM. "
            "Consider a smaller context or batch, fewer slots, or a smaller model."
        )
    return "\n".join(lines)


def _setting_text(value: int | str | None, *, unknown: str) -> str:
    if value is None:
        return unknown
    return f"{value:,}" if type(value) is int else str(value)


class LlamaCppFitControls(Collapsible):
    """Keep optional fit inputs and memory observations local to this view."""

    def __init__(
        self,
        *,
        selection: Callable[[], FitSelection],
        service: Callable[[], ModelArtifactService],
        invalidate_preview: Callable[[], None],
        requested_draft: Callable[[], RequestedLaunchSettings | None],
    ) -> None:
        self._selection_reader = selection
        self._service = service
        self._invalidate_preview = invalidate_preview
        self._requested_draft = requested_draft
        self._mode = PruneSafeSelect(
            _FIT_LABELS[:1],
            value="default",
            allow_blank=False,
            id="llamacpp-fit-mode",
            classes="form-select",
        )
        self._mode_label = Label("Fit mode", classes="form-label")
        self._minimum = Input(
            type="integer",
            placeholder="Runtime default",
            max_length=10,
            id="llamacpp-fit-minimum-context",
            classes="form-input",
        )
        self._minimum_label = Label("Minimum context (tokens)", classes="form-label")
        self._headroom = Input(
            type="integer",
            placeholder="Runtime default",
            max_length=7,
            id="llamacpp-fit-headroom",
            classes="form-input",
        )
        self._headroom_label = Label("Device headroom (MiB)", classes="form-label")
        self._summary = Static(
            "", id="llamacpp-fit-selection", classes="llamacpp-status", markup=False
        )
        self._status = Static(
            "", id="llamacpp-fit-status", classes="llamacpp-status", markup=False
        )
        self._memory = Static(
            "", id="llamacpp-fit-memory", classes="llamacpp-status", markup=False
        )
        self._requested = Static(
            "", id="llamacpp-fit-requested", classes="llamacpp-status", markup=False
        )
        self._effective = Static(
            "", id="llamacpp-fit-effective", classes="llamacpp-status", markup=False
        )
        self._refresh = Button("Refresh fit guidance", id="llamacpp-fit-refresh")
        super().__init__(
            self._summary,
            self._mode_label,
            self._mode,
            self._minimum_label,
            self._minimum,
            self._headroom_label,
            self._headroom,
            self._status,
            self._memory,
            Horizontal(self._refresh, classes="button-group"),
            self._requested,
            self._effective,
            title="Launch fit",
            id="llamacpp-fit",
            collapsed=True,
            classes="form-section-collapsible",
        )
        self._revision = 0
        self._selection: FitSelection | None = None
        self._available_modes = ("default",)
        self._shown_options: tuple[tuple[str, str], ...] = ()
        self._active = False
        self._guidance_worker: Worker | None = None
        self._observation_token = 0
        self._observed_at: datetime | None = None
        self._observed_monotonic: float | None = None
        self._model: _ModelEvidence | None = None
        self._machine: MachineMemorySnapshot | None = None

    @property
    def panel_open(self) -> bool:
        """Return whether this panel owns a visible guidance read."""
        return (
            self.is_attached
            and not self.collapsed
            and self.screen is self.app.screen
            and all(node.display for node in self.ancestors_with_self)
        )

    def invalidate_draft(self) -> None:
        """Reset the session choice while leaving the same source evidence visible."""
        self._revision += 1
        with self._mode.prevent(Select.Changed):
            if self._mode.value != "default":
                self._mode.value = "default"
        for control in (self._minimum, self._headroom):
            with control.prevent(Input.Changed):
                control.value = ""

    def deactivate(self) -> None:
        """Drop draft and observations when leaving the Lab."""
        if self.is_mounted:
            self.invalidate_draft()
        self._selection = None
        self._clear_guidance()

    def _clear_guidance(self) -> None:
        self._observation_token += 1
        self._model = None
        self._machine = None
        self._observed_at = None
        self._observed_monotonic = None
        if self._guidance_worker is not None:
            self._guidance_worker.cancel()
            self._guidance_worker = None

    def _sync_selection(self) -> None:
        selection = self._selection_reader()
        if selection == self._selection:
            return
        if self._selection is None or selection.source != self._selection.source:
            self._clear_guidance()
        self._selection = selection
        self.invalidate_draft()

    def render_draft(self, *, active: bool) -> None:
        """Paint the current draft and refresh model/memory evidence on demand."""
        if not self.panel_open:
            return
        self._sync_selection()
        self._active = active
        if (
            self._observed_monotonic is not None
            and monotonic() - self._observed_monotonic >= _REFRESH_SECONDS
        ):
            self._machine = None
        if self._observed_at is None and self._guidance_worker is None:
            self._start_guidance()
        self._paint()

    @on(Collapsible.Toggled)
    def _visibility_changed(self, event: Collapsible.Toggled) -> None:
        if event.collapsible is self:
            if self.collapsed:
                # The one-shot draft can be used while its panel is collapsed.
                # Keep its already captured evidence, and fence a pending result.
                if self._guidance_worker is not None:
                    self._observation_token += 1
                    self._guidance_worker.cancel()
                    self._guidance_worker = None
            else:
                self.render_draft(active=self._active)

    @on(Button.Pressed, "#llamacpp-fit-refresh")
    def _refresh_guidance(self, event: Button.Pressed) -> None:
        event.stop()
        self._clear_guidance()
        self.invalidate_draft()
        self._invalidate_preview()
        self.render_draft(active=self._active)

    def _start_guidance(self) -> None:
        assert self._selection is not None
        self._guidance_worker = self.run_worker(
            self._read_guidance(self._selection.source, self._observation_token),
            group="llamacpp-fit-guidance",
            exclusive=True,
        )

    async def _read_guidance(
        self, source: GGUFSourceSelection | None, token: int
    ) -> None:
        from tldw_chatbook.Model_Artifacts.machine_memory_probe import (
            observe_machine_memory,
        )

        async def read_model() -> _ModelEvidence | None:
            if source is None:
                return None
            try:
                return await asyncio.to_thread(_model_evidence, source, self._service)
            except (
                ArtifactError,
                ArtifactLeaseError,
                GGUFError,
                RecoveryRequired,
                OSError,
                ValueError,
            ):
                return None

        try:
            memory, model = await asyncio.gather(
                asyncio.to_thread(observe_machine_memory), read_model()
            )
            if (
                self.panel_open
                and token == self._observation_token
                and self._selection_reader().source == source
            ):
                self._machine = memory
                self._model = model
                self._observed_at = datetime.now().astimezone()
                self._observed_monotonic = monotonic()
        finally:
            if token == self._observation_token:
                self._guidance_worker = None
                if self.panel_open:
                    self._paint()

    def _modes(self) -> tuple[str, ...]:
        assert self._selection is not None
        runtime = self._selection.runtime
        capability = runtime.fit_capability if runtime is not None else None
        if capability is None:
            return ("default",)
        if (
            self._selection.projector_clear
            and not self._selection.cpu_layers_only
            and self._model is not None
            and self._model.fit_identity is not None
            and capability.supports_fit(runtime.device)
        ):
            return ("default", "manual", "fit")
        return ("default", "manual")

    def _paint(self) -> None:
        assert self._selection is not None
        selection = self._selection
        modes = self._modes()
        if modes != self._available_modes and self._mode.value not in modes:
            self.invalidate_draft()
            self._invalidate_preview()
        selected_mode = str(self._mode.value)
        capability = (
            selection.runtime.fit_capability if selection.runtime is not None else None
        )
        options = tuple(
            (
                "Runtime default · native fit on"
                if value == "default"
                and capability is not None
                and capability.default_on
                else label,
                value,
            )
            for label, value in _FIT_LABELS
            if value in modes
        )
        if options != self._shown_options:
            with self._mode.prevent(Select.Changed):
                self._mode.set_options(options)
                self._mode.value = (
                    selected_mode if selected_mode in modes else "default"
                )
            self._shown_options = options
        self._available_modes = modes
        self._mode_label.display = self._mode.display = len(modes) > 1
        self._mode.disabled = self._active
        for control, label, supported in (
            (
                self._minimum,
                self._minimum_label,
                capability is not None and capability.context_flag,
            ),
            (
                self._headroom,
                self._headroom_label,
                capability is not None and capability.target_flag,
            ),
        ):
            control.display = label.display = selected_mode == "fit" and bool(supported)
            control.disabled = self._active
        self._refresh.disabled = self._guidance_worker is not None
        size = (
            f"{self._model.size_bytes:,} bytes across {self._model.parts} GGUF "
            f"{'file' if self._model.parts == 1 else 'shards'}"
            if self._model is not None
            else "Unknown"
        )
        training = _setting_text(
            self._model.training_context if self._model is not None else None,
            unknown="Unknown",
        )
        device = selection.runtime.device if selection.runtime is not None else None
        self._update(
            self._summary,
            "\n".join(
                (
                    f"Selected model  {selection.model_label}",
                    f"Selected projector  {selection.projector_label}",
                    f"Selected runtime  {selection.runtime_label}",
                    f"Selected device  {device or 'Runtime default'}",
                    f"Observed model payload  {size}",
                    f"Training context (tokens)  {training}",
                )
            ),
        )
        if capability is None:
            status = "Check the selected registered executable to see its fit controls. Ordinary Start uses the current runtime settings."
        elif "fit" in modes:
            status = "Fit uses this runtime to adjust automatic settings for one Start. Explicit settings still apply."
        elif not selection.projector_clear:
            status = "Fit requires a text GGUF with the projector unset."
        elif selection.cpu_layers_only:
            status = "Fit requires the selected Metal device with GPU layers above zero or automatic."
        elif self._model is None or self._model.fit_identity is None:
            status = "Fit requires a verified single-file text GGUF. Refresh guidance after changing the model."
        else:
            status = "Fit on next Start requires the reviewed Metal runtime and an explicitly selected Metal device."
        self._update(self._status, status)
        if self._guidance_worker is not None:
            memory = "Reading selected model and machine memory…"
        elif self._machine is None and self._observed_at is not None:
            memory = "Current memory observation expired. Refresh fit guidance."
        else:
            memory = _memory_text(
                self._machine,
                self._model.size_bytes if self._model is not None else None,
            )
            if self._observed_at is not None:
                memory += f"\nRefreshed {self._observed_at:%H:%M:%S %Z}"
        self._update(self._memory, memory)
        if not self._active:
            request = self._requested_draft()
            self._update(
                self._requested,
                self._settings_text("Requested for next Start", request)
                if request is not None
                else "Requested settings unavailable. Preview launch to check the draft.",
            )
            self._update(
                self._effective,
                "Effective settings appear after a Lab launch is verified.",
            )

    @staticmethod
    def _update(widget: Static, text: str) -> None:
        if str(widget.renderable) != text:
            widget.update(text)

    @on(Select.Changed, "#llamacpp-fit-mode")
    @on(Input.Changed, "#llamacpp-fit-minimum-context")
    @on(Input.Changed, "#llamacpp-fit-headroom")
    def _edit(self, event: Select.Changed | Input.Changed) -> None:
        event.stop()
        if isinstance(event, Select.Changed) and event.value != event.select.value:
            return
        self._revision += 1
        self._invalidate_preview()
        if self.panel_open:
            self.render_draft(active=self._active)

    @staticmethod
    def _optional_int(control: Input, maximum: int, label: str) -> int | None:
        value = control.value.strip()
        if not value:
            return None
        if (
            not value.isascii()
            or not value.isdecimal()
            or not 1 <= int(value) <= maximum
        ):
            raise LlamaCppLaunchValidationError(
                f"{label} must be from 1 to {maximum:,}."
            )
        return int(value)

    def launch_draft(self) -> FitLaunchDraft | None:
        """Read the current one-shot choice without consuming it."""
        mode = self._mode.value
        if mode not in ("manual", "fit"):
            return None
        if self._selection_reader() != self._selection or mode not in self._modes():
            raise LlamaCppLaunchValidationError(
                "The launch selection changed. Refresh fit guidance and choose the fit mode again."
            )
        assert self._selection is not None and self._selection.runtime is not None
        minimum = headroom = None
        identity = None
        if mode == "fit":
            minimum = self._optional_int(
                self._minimum, 2_147_483_647, "Minimum context"
            )
            headroom = self._optional_int(self._headroom, 1_048_576, "Device headroom")
            assert self._model is not None
            identity = self._model.fit_identity
        return FitLaunchDraft(
            ref=self._selection.runtime.runtime.ref,
            mode=mode,
            minimum_context=minimum,
            headroom_mib=headroom,
            model_identity=identity,
            selection_revision=self._revision,
        )

    def consume(self, draft: FitLaunchDraft | None) -> None:
        if draft is not None and draft.selection_revision == self._revision:
            self.invalidate_draft()
            self._invalidate_preview()

    @staticmethod
    def _settings_text(title: str, settings: RequestedLaunchSettings) -> str:
        lines = [title]
        lines.extend(
            f"{label}  {_setting_text(getattr(settings, key), unknown='Runtime chooses')}"
            for label, key in _SETTINGS
        )
        lines.append(f"Fit  {_setting_text(settings.fit, unknown='Runtime chooses')}")
        return "\n".join(lines)

    def show_effective(
        self,
        *,
        label: tuple[str, str] | None,
        requested: RequestedLaunchSettings | None,
        effective: EffectiveLaunchSettings | None,
        pending: bool,
    ) -> None:
        """Render only facts scoped by the setup view to one owned launch."""
        if not self.panel_open:
            return
        if requested is None:
            self._update(
                self._effective,
                "Effective settings appear after a Lab launch is verified.",
            )
            return
        heading = "Requested for the current Lab launch"
        if label is not None:
            heading += "\n" + " · ".join(label)
        self._update(self._requested, self._settings_text(heading, requested))
        if effective is None:
            text = (
                "Waiting for owned runtime evidence…"
                if pending
                else "Effective settings unavailable."
            )
        else:
            lines = ["Effective settings from the current Lab launch"]
            for label, key in _SETTINGS:
                value = getattr(effective, key)
                desired = getattr(requested, key)
                changed = (
                    " (changed)"
                    if value is not None and desired is not None and value != desired
                    else ""
                )
                lines.append(
                    f"{label}  {_setting_text(value, unknown='Unknown')}{changed}"
                )
            fit_result = _setting_text(effective.fit_result, unknown="Unknown")
            if effective.fit_without_adjustment:
                fit_result += " (no adjustments reported)"
            lines.extend(
                (
                    f"Context per slot  {_setting_text(effective.per_slot, unknown='Unknown')}",
                    f"Backend  {_setting_text(effective.backend, unknown='Unknown')}",
                    f"Native fit result  {fit_result}",
                )
            )
            text = "\n".join(lines)
        self._update(self._effective, text)
