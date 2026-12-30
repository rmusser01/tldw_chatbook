"""Mount the device-local llama.cpp runtime choices in the Lab."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, ContextManager

from textual import on
from textual.app import ComposeResult
from textual.containers import HorizontalGroup, VerticalGroup
from textual.css.query import QueryError
from textual.screen import Screen
from textual.widgets import Button, Collapsible, Input, Label, Select, Static
from textual.worker import Worker

from tldw_chatbook.LLM_Management.llamacpp_launch_preview import RuntimeLaunchDraft
from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import (
    DEVICE_OPTIONS,
    ProbeEvidence,
    probe_runtime,
)
from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
    RuntimeCatalog,
    RuntimeRef,
    RuntimeRegistryError,
    RuntimeRepository,
    RuntimeView,
)
from tldw_chatbook.Utils.prune_safe_select import PruneSafeSelect, is_retired
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

from .llamacpp_runtime_install_panel import LlamaCppRuntimeInstallPanel

if TYPE_CHECKING:
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        QualificationContext,
        RuntimeQualificationHistory,
        RuntimeQualificationReceipt,
    )

_MANUAL = "manual"
_DEFAULT_DEVICE = "default"
_HELP_RESULT_LIMIT = 12
_OPTION_DESCRIPTIONS = {
    "--help": "Show options and usage",
    "--ctx-size": "Prompt context size",
    "-c": "Prompt context size",
    "--threads": "CPU threads for generation",
    "-t": "CPU threads for generation",
    "--parallel": "Concurrent server slots",
    "--batch-size": "Logical batch size",
    "--ubatch-size": "Physical batch size",
    "--gpu-layers": "Layers to offload",
    "--n-gpu-layers": "Layers to offload",
    "-ngl": "Layers to offload",
    "--flash-attn": "Flash Attention",
    "--cache-type-k": "Key cache data type",
    "--cache-type-v": "Value cache data type",
    "--device": "Device to use for offloading",
    "-dev": "Device to use for offloading",
    "--list-devices": "List available devices and exit",
    "--split-mode": "How to split model work across devices",
    "--tensor-split": "Relative allocation across devices",
}

_STATUS = {
    "registered": "Registered · Executable unchecked",
    "executable": "Executable",
    "changed": "Executable changed · Register the new file",
    "unavailable": "Executable unavailable · Browse for a file",
}
_MANAGED_STATUS = {
    "registered": "Installed · Executable unchecked",
    "executable": "Installed · Executable checked",
    "changed": "Installed bundle changed · Install the release again",
    "unavailable": "Installed bundle unavailable · Install the release again",
}


class LlamaCppRuntimeControls(VerticalGroup):
    """Keep the inspected entry separate from the persisted next-launch choice."""

    def __init__(
        self,
        repository: RuntimeRepository,
        *,
        executable_path: Callable[[], str],
        on_selection: Callable[[], None],
    ) -> None:
        super().__init__(id="llamacpp-runtime-controls")
        self.repository = repository
        self._executable_path = executable_path
        self._on_selection = on_selection
        self._catalog = RuntimeCatalog()
        self._ready = False
        self._manual_fallback = False
        self._attempted_load = False
        self._busy = False
        self._probe_cancel: Event | None = None
        self._checking_ref: RuntimeRef | None = None
        self._inspection = _MANUAL
        self._observation: ProbeEvidence | None = None
        self._devices: tuple[str, ...] = ()
        self._device: str | None = None
        self._notice = ""
        self._history_notice = ""
        self._runtime_options = [("Manual executable", _MANUAL)]
        self._history_options: list[tuple[str, str]] = []
        self._running_ref: RuntimeRef | None = None
        self._runtime_live = False
        self._confirmation: ConfirmationDialog | None = None
        self._confirmation_suspend = False
        self._install_panel = LlamaCppRuntimeInstallPanel(
            repository, self.apply_catalog_update
        )

    def compose(self) -> ComposeResult:
        with Collapsible(
            title="Registered runtimes", collapsed=True, id="llamacpp-runtime-picker"
        ):
            yield PruneSafeSelect(
                [("Manual executable", _MANUAL)],
                allow_blank=False,
                value=_MANUAL,
                id="llamacpp-runtime-select",
                disabled=True,
            )
            yield Static(
                "Loading runtimes…", id="llamacpp-runtime-status", markup=False
            )
            with HorizontalGroup():
                yield Button(
                    "Register file",
                    id="llamacpp-runtime-register",
                    disabled=True,
                    tooltip="Remember the file supplied by the executable field on this device.",
                )
                yield Button(
                    "Select for Start", id="llamacpp-runtime-use", disabled=True
                )
            with HorizontalGroup():
                yield Button(
                    "Check executable",
                    id="llamacpp-runtime-check",
                    disabled=True,
                    tooltip="Runs this native code with your OS permissions using fixed capability arguments.",
                )
                yield Button(
                    "Cancel check", id="llamacpp-runtime-cancel", disabled=True
                )
            with HorizontalGroup(classes="button-group"):
                yield Button(
                    "Unregister", id="llamacpp-runtime-unregister", disabled=True
                )
                yield Button(
                    "Remove installation…",
                    id="llamacpp-runtime-remove",
                    disabled=True,
                )
                yield Button("Reload", id="llamacpp-runtime-reload", disabled=True)
            yield Button(
                "Recover previous", id="llamacpp-runtime-recover", disabled=True
            )
            yield Button(
                "Use manual for this session",
                id="llamacpp-runtime-manual",
                disabled=True,
                tooltip="Use the executable field while the saved runtime selection is unavailable.",
            )

        with Collapsible(
            title="Qualification history",
            collapsed=True,
            id="llamacpp-runtime-history",
        ):
            yield PruneSafeSelect(
                [],
                prompt="Choose a model and configuration",
                id="llamacpp-runtime-context",
                classes="form-select",
                disabled=True,
            )
            yield Static(
                "",
                id="llamacpp-runtime-history-status",
                classes="llamacpp-status",
                markup=False,
            )
            with HorizontalGroup(classes="button-group"):
                yield Button(
                    "Rollback for next Start",
                    id="llamacpp-runtime-rollback",
                    disabled=True,
                )
                yield Button(
                    "Forget history…", id="llamacpp-runtime-forget", disabled=True
                )

        yield self._install_panel

        with Collapsible(
            title="Advanced help and device",
            collapsed=True,
            id="llamacpp-args-help-collapsible",
        ):
            yield Label("Device for next launch")
            yield PruneSafeSelect(
                [("Runtime default", _DEFAULT_DEVICE)],
                allow_blank=False,
                value=_DEFAULT_DEVICE,
                id="llamacpp-device-select",
                disabled=True,
            )
            yield Static("", id="llamacpp-device-status", markup=False)
            yield Static(
                "Help unknown. Loading runtimes…",
                id="llamacpp-runtime-help-status",
                markup=False,
            )
            yield Input(
                placeholder="Search options and descriptions",
                id="llamacpp-runtime-help-search",
                max_length=64,
                disabled=True,
            )
            yield Static("", id="llamacpp-args-help-display", markup=False)

    def on_mount(self) -> None:
        self.app.screen_change_signal.subscribe(
            self, self._confirmation_screen_changed, immediate=True
        )
        self.run_worker(
            self._action("reload"), group="llamacpp-runtime", exclusive=True
        )
        self.set_interval(1, self._refresh_selected_runtime)

    def on_unmount(self) -> None:
        self.app.screen_change_signal.unsubscribe(self)
        self._confirmation = None
        self.cancel_probe()

    def deactivate(self) -> None:
        """Cancel work bound to this presentation when the Lab is left."""
        self._confirmation = None
        self._confirmation_suspend = False
        self.cancel_probe()
        self._install_panel.deactivate()

    def owns_confirmation_suspend(self) -> bool:
        """Recognize the one suspension caused by this control's own prompt."""
        expected = self._confirmation_suspend and (
            self._confirmation is not None
            and self.is_attached
            and self.app.screen is self._confirmation
            and all(node.display for node in self.ancestors_with_self)
        )
        self._confirmation_suspend = False
        return expected

    def _in_view(self) -> bool:
        return (
            self.is_attached
            and self.screen is self.app.screen
            and all(node.display for node in self.ancestors_with_self)
        )

    def _confirmation_screen_changed(self, screen: Screen) -> None:
        prompt = self._confirmation
        if prompt is None or screen is prompt:
            return
        self._confirmation_suspend = False
        if screen is not self.screen or prompt.result is None:
            self._confirmation = None

    @property
    def available_revision(self) -> int | None:
        """Return the loaded revision when a qualification can be recorded."""
        return self._catalog.revision if self._ready and not self._busy else None

    @property
    def qualification_history(self) -> tuple[RuntimeQualificationHistory, ...]:
        """Return the loaded evidence without opening the registry on the UI thread."""
        return self._catalog.history

    def set_running(self, ref: RuntimeRef | None, *, live: bool = True) -> None:
        """Present the live or retained launch claim independently of selection."""
        if (ref, live) != (self._running_ref, self._runtime_live):
            self._running_ref = ref
            self._runtime_live = live
            self._render_choices()

    def cancel_probe(self) -> None:
        """Signal the active probe worker when the user cancels or leaves the Lab."""
        if self._probe_cancel is not None:
            self._probe_cancel.set()

    def selected_ref(self) -> RuntimeRef | None:
        """Capture the next-launch choice without opening files on the UI thread."""
        if not self._attempted_load or self._busy or self._checking_selected():
            raise RuntimeRegistryError(
                "Wait for the runtime action to finish, then try again."
            )
        return None if self._manual_fallback else self._catalog.selected

    @property
    def association_catalog(self) -> RuntimeCatalog:
        """Expose the path-free catalog used by the saved setup status."""
        return self._catalog

    async def select_remembered_runtime(
        self,
        ref: RuntimeRef,
        *,
        expected_revision: int,
        publication_scope: Callable[[], ContextManager[None]],
    ) -> RuntimeCatalog:
        """Commit the exact next-Start choice while the runtime panel is busy."""
        if (
            not self._ready
            or self._busy
            or self._probe_cancel is not None
            or self._catalog.revision != expected_revision
        ):
            raise RuntimeRegistryError(
                "Runtime selection changed. Reload and try again."
            )
        self._busy = True
        self._render_choices()
        try:
            return await asyncio.to_thread(
                self.repository.select_next,
                ref,
                expected_revision=expected_revision,
                publication_scope=publication_scope,
            )
        finally:
            self._busy = False
            if self.is_attached:
                self._render_choices()

    def apply_remembered_runtime(self, catalog: RuntimeCatalog) -> bool:
        """Reflect an accepted Recall alongside its tuning in the same UI turn."""
        if catalog.revision < self._catalog.revision or catalog.selected is None:
            return False
        self._set_catalog(catalog, catalog.selected.runtime_id, notify_selection=False)
        self._render_choices()
        return True

    def launch_draft(self) -> RuntimeLaunchDraft | None:
        """Capture the selected generation and current device in one UI read."""
        ref = self.selected_ref()
        if ref is None:
            return None
        runtime = self._selected()
        if runtime is None:
            raise RuntimeRegistryError(
                "The selected runtime is unavailable. Reload the list."
            )
        return RuntimeLaunchDraft(runtime, self._observation, self._device)

    def _checking_selected(self) -> bool:
        return (
            self._checking_ref is not None
            and self._checking_ref == self._catalog.selected
        )

    def _selected(self) -> RuntimeView | None:
        if self._manual_fallback:
            return None
        return next(
            (row for row in self._catalog.records if row.ref == self._catalog.selected),
            None,
        )

    @staticmethod
    def label(ref: RuntimeRef, catalog: RuntimeCatalog) -> str:
        """Label an exact runtime reference without exposing its locator."""
        short = ref.runtime_id[:8]
        if sum(row.ref.runtime_id.startswith(short) for row in catalog.records) > 1:
            short = ref.runtime_id
        tag = next((row.release_tag for row in catalog.records if row.ref == ref), None)
        if tag:
            return f"{tag} · Runtime {short}"
        return f"Runtime {short}"

    def _inspected(self) -> RuntimeView | None:
        return next(
            (
                row
                for row in self._catalog.records
                if row.ref.runtime_id == self._inspection
            ),
            None,
        )

    def _history_entry(self) -> RuntimeQualificationHistory | None:
        value = self.query_one("#llamacpp-runtime-context", Select).selection
        return next(
            (entry for entry in self._catalog.history if entry.context.key == value),
            None,
        )

    @staticmethod
    def qualification_label(receipt: RuntimeQualificationReceipt) -> str:
        """Describe a path-free model and settings pair."""
        context = receipt.context
        parts = [f"GGUF {context.model_sha256[:8]}", "CPU"]
        if receipt.context_tokens is not None:
            parts.append(f"{receipt.context_tokens} tokens")
        if receipt.slots is not None:
            parts.append(f"{receipt.slots} {'slot' if receipt.slots == 1 else 'slots'}")
        parts.append(f"Settings {context.settings_sha256[:8]}")
        return " · ".join(parts)

    def show_qualified_context(self, context: QualificationContext) -> None:
        """Show the model and settings just checked by the running process."""
        if context.key not in {key for _, key in self._history_options}:
            return
        selector = self.query_one("#llamacpp-runtime-context", Select)
        with selector.prevent(Select.Changed):
            selector.value = context.key
        self._history_notice = ""
        self._render_history()

    def _render_history(self) -> None:
        selector = self.query_one("#llamacpp-runtime-context", Select)
        entries = self._catalog.history
        labels = [self.qualification_label(entry.receipts[0]) for entry in entries]
        counts = Counter(labels)
        options = [
            (
                f"{label} · {entry.context.key[:8]}" if counts[label] > 1 else label,
                entry.context.key,
            )
            for label, entry in zip(labels, entries, strict=True)
        ]
        if options != self._history_options:
            selected = selector.selection
            if selected not in {key for _, key in options}:
                selected = options[0][1] if len(options) == 1 else Select.NULL
            with selector.prevent(Select.Changed):
                selector.set_options(options)
                selector.value = selected
            self._history_options = options

        entry = self._history_entry()
        disabled = not self._ready or self._busy
        selector.disabled = disabled or not options
        rollback = self.query_one("#llamacpp-runtime-rollback", Button)
        self.query_one("#llamacpp-runtime-forget", Button).disabled = (
            disabled or entry is None
        )
        usable = {
            row.ref
            for row in self._catalog.records
            if row.status in {"registered", "executable"}
        }
        candidate = None
        if entry is None:
            message = (
                "Choose the model and settings for this rollback."
                if options
                else "Start a registered runtime, verify the connection, then choose Qualify with this model."
            )
        else:
            lines = [self.qualification_label(entry.receipts[0])]
            for index, receipt in enumerate(entry.receipts):
                title = "Last known good" if index == 0 else "Previous qualified"
                state = "" if receipt.ref in usable else " · Unavailable"
                lines.append(
                    f"{title} · {self.label(receipt.ref, self._catalog)} · {receipt.build}{state}"
                )
                if (
                    candidate is None
                    and receipt.ref != self._catalog.selected
                    and receipt.ref in usable
                ):
                    candidate = receipt.ref
            lines.append(
                f"Rollback selects {self.label(candidate, self._catalog)} for the next Start."
                if candidate is not None
                else "No usable alternate for this configuration. Choose a runtime under Registered runtimes."
            )
            message = "\n".join(lines)
        if self._history_notice:
            message = f"{message}\n{self._history_notice}"
        rollback.disabled = disabled or candidate is None
        status = self.query_one("#llamacpp-runtime-history-status", Static)
        if str(status.renderable) != message:
            status.update(message)

    def _render_choices(self) -> None:
        selector = self.query_one("#llamacpp-runtime-select", Select)
        selector.disabled = self._busy or not self._ready
        row = self._inspected()
        usable = row is not None and row.status in {"registered", "executable"}
        managed = row is not None and row.release_tag is not None
        ref = row.ref if row is not None else None
        selected = self._catalog.selected
        retained = {
            receipt.ref for entry in self._catalog.history for receipt in entry.receipts
        }
        disabled = self._busy or not self._ready
        for action, blocked in {
            "register": disabled,
            "use": disabled or selected == ref or (ref is not None and not usable),
            "check": disabled or not usable or self._probe_cancel is not None,
            "unregister": disabled
            or ref is None
            or ref in {selected, self._running_ref}
            or ref in retained
            or managed,
            "remove": disabled
            or not managed
            or ref in {selected, self._running_ref}
            or ref in retained,
            "cancel": self._probe_cancel is None or self._probe_cancel.is_set(),
            "reload": self._busy,
            "recover": self._busy or self._ready,
            "manual": self._busy or self._manual_fallback or self._ready,
        }.items():
            self.query_one(f"#llamacpp-runtime-{action}", Button).disabled = blocked
        self.query_one("#llamacpp-runtime-unregister", Button).display = not managed
        self.query_one("#llamacpp-runtime-remove", Button).display = managed
        self.query_one("#llamacpp-runtime-recover", Button).display = (
            self._attempted_load and not self._ready
        )
        self.query_one("#llamacpp-runtime-manual", Button).display = (
            not self._ready and selected is not None
        )
        choice = (
            self.label(selected, self._catalog)
            if selected is not None and not self._manual_fallback
            else "Manual executable"
        )
        header = f"Registered runtimes · Next Start: {choice}"
        self.query_one("#llamacpp-runtime-picker", Collapsible).title = header
        lines = []
        if self._running_ref is not None:
            state = "Running" if self._runtime_live else "Process claim held"
            lines.append(f"{state} · {self.label(self._running_ref, self._catalog)}")
        if row is not None:
            evidence = (_MANAGED_STATUS if managed else _STATUS)[row.status]
            if row.build:
                evidence += f" · {row.build}"
            qualification = (
                "In Qualification history"
                if ref in retained
                else "Model qualification pending"
            )
            lines.extend((evidence, qualification))
            if ref is not None and ref == self._running_ref:
                lines.append(
                    "Stop this runtime to release its files."
                    if self._runtime_live
                    else "Its files are protected until the process claim clears."
                )
            elif ref in retained:
                lines.append(
                    "Forget the matching qualification history to release this runtime."
                )
            elif managed and ref == selected:
                lines.append("Select another runtime to enable removal.")
        if self._catalog.pending_removals:
            lines.append("Installation cleanup pending. Reload to retry.")
        if self._notice:
            lines.append(self._notice)
        message = "\n".join(lines)
        status = self.query_one("#llamacpp-runtime-status", Static)
        if str(status.renderable) != message:
            status.update(message)
        self._render_history()

    def _set_catalog(
        self,
        catalog: RuntimeCatalog,
        inspection: str,
        *,
        manual_fallback: bool = False,
        notify_selection: bool = True,
    ) -> None:
        selected_before = self._selected()
        was_manual_fallback = self._manual_fallback
        self._manual_fallback = manual_fallback
        self._catalog = catalog
        self._ready = True
        selected = self._selected()
        if (
            selected_before != selected
            or selected is None
            or selected.status not in {"registered", "executable"}
        ):
            self._observation = None
        self._render_capabilities(notify_selection=notify_selection)
        if notify_selection and (
            selected_before != selected or was_manual_fallback != manual_fallback
        ):
            self._on_selection()
        options = [
            ("Manual executable", _MANUAL),
            *(
                (self.label(row.ref, catalog), row.ref.runtime_id)
                for row in catalog.records
            ),
        ]
        self._inspection = (
            inspection if inspection in {value for _, value in options} else _MANUAL
        )
        selector = self.query_one("#llamacpp-runtime-select", Select)
        with selector.prevent(Select.Changed):
            if options != self._runtime_options:
                selector.set_options(options)
                self._runtime_options = options
            selector.value = self._inspection

    def apply_catalog_update(self, catalog: RuntimeCatalog) -> None:
        """Accept a newer installer or qualification result."""
        if catalog.revision > self._catalog.revision:
            self._set_catalog(
                catalog, self._inspection, manual_fallback=self._manual_fallback
            )
            self._render_choices()

    def _refresh_selected_runtime(self) -> None:
        if (
            self._busy
            or (not self._catalog.records and not self._catalog.pending_removals)
            or not self._ready
            or self._probe_cancel is not None
            or self.screen is not self.app.screen
            or any(not node.display for node in self.ancestors_with_self)
            or self._active_refresh() is not None
        ):
            return
        self.run_worker(
            self._load_current_catalog(self._catalog), group="llamacpp-runtime-refresh"
        )

    async def _load_current_catalog(self, before: RuntimeCatalog) -> None:
        # Observe the registry and file stamp without running the executable.
        try:
            catalog = await asyncio.to_thread(self.repository.observe)
        except RuntimeRegistryError as error:
            if (
                not is_retired(self)
                and not self._busy
                and before is self._catalog
                and self._ready
            ):
                self._registry_unavailable(str(error))
            return
        if (
            not is_retired(self)
            and not self._busy
            and before is self._catalog
            and catalog != before
        ):
            inspection = self._inspection
            if catalog.selected != before.selected:
                self.cancel_probe()
                inspection = (
                    catalog.selected.runtime_id if catalog.selected else _MANUAL
                )
            self._notice = ""
            self._set_catalog(catalog, inspection)
            self._render_choices()

    def _registry_unavailable(self, notice: str) -> None:
        was_selected = self._catalog.selected is not None
        self.cancel_probe()
        self._catalog = RuntimeCatalog(selected=self._catalog.selected)
        self._ready = False
        self._observation = None
        self._notice = notice
        self._history_notice = ""
        self._render_capabilities()
        self._render_choices()
        if was_selected:
            self._on_selection()

    def _render_capabilities(self, *, notify_selection: bool = True) -> None:
        runtime = self._selected()
        flags = (runtime.flags or ()) if runtime else ()
        observation = self._observation
        device_status = (
            "Device support unknown. Select and check a registered executable."
        )
        devices = ()
        if runtime is not None and runtime.status in {"registered", "executable"}:
            if any(flag in flags for flag in DEVICE_OPTIONS):
                if observation is not None and observation.ref == runtime.ref:
                    devices = observation.devices or ()
                device_status = (
                    "Start rechecks the chosen device."
                    if devices
                    else "Device list unknown. Check the selected executable or use Additional Arguments."
                )
            elif runtime.flags_complete:
                device_status = "This runtime does not advertise a device option. Use Runtime default."
        choice = self.query_one("#llamacpp-device-select", Select)
        if devices != self._devices:
            before = self._device
            self._device = before if before in devices else None
            self._devices = devices
            with choice.prevent(Select.Changed):
                choice.set_options(
                    [
                        ("Runtime default", _DEFAULT_DEVICE),
                        *((name, name) for name in devices),
                    ]
                )
                choice.value = self._device or _DEFAULT_DEVICE
            if notify_selection and self._device != before:
                self._on_selection()
        choice.disabled = not devices or self._busy or self._checking_selected()
        self.query_one("#llamacpp-device-status", Static).update(device_status)
        self._render_help()

    def _render_help(self) -> None:
        runtime = self._selected()
        search = self.query_one("#llamacpp-runtime-help-search", Input)
        status = self.query_one("#llamacpp-runtime-help-status", Static)
        results = self.query_one("#llamacpp-args-help-display", Static)
        search.disabled = runtime is None or not runtime.flags
        if search.disabled:
            if self._catalog.selected is None or self._manual_fallback:
                message = "Help unknown for manual executables. Register and check to see options."
            elif runtime is None or runtime.status in {"changed", "unavailable"}:
                message = (
                    "Help unknown. The selected executable changed or is unavailable."
                )
            else:
                message = "Help unknown. Check the selected executable."
            status.update(
                message + " To try an unverified option, use Additional Arguments."
            )
            results.update("")
            return
        assert runtime is not None and runtime.flags is not None
        if runtime.flags_complete:
            message = f"{runtime.build} · {len(runtime.flags)} observed options"
        else:
            message = (
                f"{runtime.build} · Partial help. Support for unlisted options is unknown. "
                "To try one, use Additional Arguments."
            )
        status.update(message)
        query = search.value.strip().casefold()
        matches = []
        for flag in runtime.flags:
            description = _OPTION_DESCRIPTIONS.get(flag, "")
            if query in flag.casefold() or query in description.casefold():
                matches.append(f"{flag}  {description}" if description else flag)
        lines = matches[:_HELP_RESULT_LIMIT]
        if not matches:
            lines.append("No observed options match.")
        elif len(matches) > _HELP_RESULT_LIMIT:
            lines.append(
                f"Showing {_HELP_RESULT_LIMIT} of {len(matches)} matches. Refine the search."
            )
        results.update("\n".join(lines))

    @on(Input.Changed, "#llamacpp-runtime-help-search")
    def _search_help(self, event: Input.Changed) -> None:
        event.stop()
        self._render_help()

    @on(Select.Changed, "#llamacpp-device-select")
    def _select_device(self, event: Select.Changed) -> None:
        event.stop()
        if event.value != event.select.value:
            return
        value = str(event.value)
        device = value if value in self._devices else None
        if device != self._device:
            self._device = device
            self._on_selection()

    @on(Select.Changed, "#llamacpp-runtime-select")
    def _inspect(self, event: Select.Changed) -> None:
        event.stop()
        if self._busy or not self._ready or event.value != event.select.value:
            return
        inspection = str(event.value)
        if inspection != self._inspection:
            self.cancel_probe()
            self._notice = ""
        self._inspection = inspection
        self._render_choices()

    @on(Select.Changed, "#llamacpp-runtime-context")
    def _choose_history(self, event: Select.Changed) -> None:
        event.stop()
        if event.value == event.select.value:
            self._history_notice = ""
            self._render_history()

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        action = event.button.id or ""
        if not action.startswith("llamacpp-runtime-"):
            return
        event.stop()
        action = action.removeprefix("llamacpp-runtime-")
        if action == "cancel":
            self.cancel_probe()
            self._notice = "Cancelling the executable check…"
            self._render_choices()
        elif action == "manual":
            self._manual_fallback = True
            self._notice = "Using the executable field for this session. Reload to restore the saved choice."
            self._render_choices()
            self._render_capabilities()
            self._on_selection()
        elif action == "check":
            if not self._busy and self._probe_cancel is None:
                self.run_worker(self._check(), group="llamacpp-runtime-check")
        elif action == "remove":
            self._confirm_remove()
        elif action == "forget":
            self._confirm_forget()
        elif not self._busy:
            self.run_worker(
                self._action(action), group="llamacpp-runtime", exclusive=True
            )

    def _confirm_remove(self) -> None:
        row = self._inspected()
        if (
            not self._in_view()
            or self._confirmation is not None
            or not self._ready
            or self._busy
            or row is None
            or row.release_tag is None
            or self.query_one("#llamacpp-runtime-remove", Button).disabled
        ):
            return
        ref = row.ref
        revision = self._catalog.revision
        label = self.label(ref, self._catalog)
        self._confirm_action(
            ConfirmationDialog(
                title="Remove installation?",
                message=f"Permanently delete the installed files for {label}?",
                confirm_label="Remove",
            ),
            "remove",
            revision,
            ref=ref,
        )

    def _confirm_forget(self) -> None:
        entry = self._history_entry()
        if (
            not self._in_view()
            or self._confirmation is not None
            or entry is None
            or self.query_one("#llamacpp-runtime-forget", Button).disabled
        ):
            return
        context = entry.context
        select = self.query_one("#llamacpp-runtime-context", Select)
        label = next(
            (label for label, key in self._history_options if key == select.selection),
            self.qualification_label(entry.receipts[0]),
        )
        builds = ", ".join(
            self.label(receipt.ref, self._catalog) for receipt in entry.receipts
        )
        self._confirm_action(
            ConfirmationDialog(
                title="Forget qualification history?",
                message=(
                    f"{label}\n\nRemove the rollback records for {builds}. "
                    "This clears the recorded inference checks for this model and configuration."
                ),
                confirm_label="Forget history",
            ),
            "forget",
            self._catalog.revision,
            context=context,
        )

    def _confirm_action(
        self,
        prompt: ConfirmationDialog,
        action: str,
        revision: int,
        *,
        ref: RuntimeRef | None = None,
        context: QualificationContext | None = None,
    ) -> None:
        self._confirmation = prompt
        self._confirmation_suspend = True

        def finish(confirmed: bool | None) -> None:
            if self._confirmation is not prompt:
                return
            self._confirmation = None
            if confirmed is True and self._in_view():
                self.run_worker(
                    self._action(
                        action,
                        confirmed_revision=revision,
                        confirmed_ref=ref,
                        confirmed_context=context,
                    ),
                    group="llamacpp-runtime",
                    exclusive=True,
                )

        self.app.push_screen(prompt, finish)

    def _active_refresh(self) -> Worker | None:
        return next(
            (
                worker
                for worker in self.workers
                if worker.node is self and worker.group == "llamacpp-runtime-refresh"
            ),
            None,
        )

    async def _check(self) -> None:
        row = self._inspected()
        if self._busy or self._probe_cancel is not None or row is None:
            return
        ref = row.ref
        selected_when_started = self._catalog.selected
        cancel = self._probe_cancel = Event()
        self._checking_ref = ref
        previous_device = self._device
        if selected_when_started == ref:
            self._observation = None
            self._render_capabilities()
            self._on_selection()
        self._notice = "Checking executable…"
        self._render_choices()
        try:
            evidence = await asyncio.to_thread(
                probe_runtime,
                self.repository,
                ref,
                cancel,
                expected_revision=self._catalog.revision,
            )
            if cancel.is_set() or evidence.cancelled:
                self._notice = ""
                return
            catalog = await asyncio.to_thread(self.repository.load)
            if (
                not self.is_mounted
                or self._busy
                or cancel.is_set()
                or catalog.revision < self._catalog.revision
            ):
                return
            self._set_catalog(catalog, self._inspection)
            current = self._selected()
            if (
                selected_when_started == ref
                and current is not None
                and current.ref == evidence.ref
                and current.status == "executable"
                and current.flags == evidence.flags
                and current.flags_complete == evidence.flags_complete
            ):
                self._observation = evidence
                if previous_device in (evidence.devices or ()) and any(
                    flag in (current.flags or ()) for flag in DEVICE_OPTIONS
                ):
                    self._device = previous_device
            if evidence.build is None:
                self._notice = "Version evidence unavailable."
            elif evidence.flags is None:
                self._notice = "Help evidence unavailable."
            else:
                self._notice = ""
            self._render_capabilities()
        except RuntimeRegistryError as error:
            if not cancel.is_set() and not self._busy:
                self._notice = str(error)
        except QueryError:
            return
        finally:
            cancel.set()
            self._probe_cancel = None
            self._checking_ref = None
            if self.is_mounted:
                try:
                    self._render_capabilities()
                    self._render_choices()
                except QueryError:
                    pass

    async def _action(
        self,
        action: str,
        *,
        confirmed_revision: int | None = None,
        confirmed_ref: RuntimeRef | None = None,
        confirmed_context: QualificationContext | None = None,
    ) -> None:
        if self._busy or (not self._ready and action not in {"reload", "recover"}):
            return
        if action in {"rollback", "remove", "forget"} and not self._in_view():
            return
        self._busy = True
        self.cancel_probe()
        self._notice = ""
        self._history_notice = ""
        focus_after: str | None = None
        try:
            self._render_choices()
            row = self._inspected()
            ref = row.ref if row is not None else None
            inspection = self._inspection
            revision = self._catalog.revision
            history = self._history_entry()
            context = history.context if history is not None else None
            if action in {"remove", "forget"} and revision != confirmed_revision:
                raise RuntimeRegistryError(
                    "Runtime storage changed. Reload and try again."
                )
            if action == "register":
                path = self._executable_path().strip()
                if not path:
                    raise RuntimeRegistryError(
                        "Enter, browse for or detect an executable first."
                    )
                ref = await asyncio.to_thread(
                    self.repository.register_custom,
                    Path(path),
                    expected_revision=revision,
                )
                inspection = ref.runtime_id
                catalog = await asyncio.to_thread(self.repository.load)
            elif action == "use":
                catalog = await asyncio.to_thread(
                    self.repository.select_next, ref, expected_revision=revision
                )
            elif action == "unregister" and row is not None and row.release_tag is None:
                catalog = await asyncio.to_thread(
                    self.repository.unregister, row.ref, expected_revision=revision
                )
                self._notice = (
                    "Registration removed. The executable file is still on disk."
                )
            elif action == "rollback" and context is not None:
                catalog = await asyncio.to_thread(
                    self.repository.rollback, context, expected_revision=revision
                )
                assert catalog.selected is not None
                inspection = catalog.selected.runtime_id
                self._history_notice = (
                    f"Next Start · {self.label(catalog.selected, catalog)}."
                )
                if self._running_ref is not None:
                    self._history_notice += (
                        " Stop the running server when you’re ready to switch."
                    )
            elif action == "remove" and ref is not None and ref == confirmed_ref:
                catalog = await asyncio.to_thread(
                    self.repository.remove_owned, ref, expected_revision=revision
                )
                self._notice = (
                    "Installation removal recorded."
                    if catalog.pending_removals
                    else "Installation removed."
                )
                inspection = _MANUAL
            elif (
                action == "forget"
                and context is not None
                and context == confirmed_context
            ):
                catalog = await asyncio.to_thread(
                    self.repository.forget_history, context, expected_revision=revision
                )
                self._history_notice = "Qualification history forgotten."
            elif action == "recover":
                await asyncio.to_thread(self.repository.recover)
                catalog = await asyncio.to_thread(self.repository.reconcile_removals)
                inspection = (
                    catalog.selected.runtime_id if catalog.selected else _MANUAL
                )
                self._notice = "Recovered the previous registry contents."
            elif action == "reload":
                catalog = await asyncio.to_thread(self.repository.load)
                if catalog.pending_removals:
                    catalog = await asyncio.to_thread(
                        self.repository.reconcile_removals
                    )
                inspection = (
                    catalog.selected.runtime_id if catalog.selected else _MANUAL
                )
            else:
                return
            if (
                self.is_mounted
                and catalog.revision >= self._catalog.revision
                and (action not in {"rollback", "remove", "forget"} or self._in_view())
            ):
                self._set_catalog(catalog, inspection)
                if action == "remove":
                    focus_after = "#llamacpp-runtime-select"
                elif action == "forget":
                    focus_after = (
                        "#llamacpp-runtime-context"
                        if self._catalog.history
                        else "#llamacpp-runtime-history CollapsibleTitle"
                    )
        except RuntimeRegistryError as error:
            if action in {"rollback", "forget"}:
                self._history_notice = str(error)
            else:
                self._notice = str(error)
            if action in {"reload", "recover"} and not is_retired(self):
                self._registry_unavailable(self._notice)
        except QueryError:
            # Navigation can remove the view while a worker is settling.
            return
        finally:
            self._attempted_load = True
            self._busy = False
            if self.is_mounted:
                try:
                    self._render_capabilities()
                    self._render_choices()
                    if focus_after is not None and self._in_view():
                        self.query_one(focus_after).focus()
                except QueryError:
                    pass
