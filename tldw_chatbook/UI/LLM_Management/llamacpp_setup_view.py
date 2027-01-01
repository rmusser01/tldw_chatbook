"""Focused llama.cpp tuning, readiness, and verified navigation controls."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Mapping
from hashlib import sha256
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.css.query import QueryError
from textual.widgets import Button, Collapsible, Input, Label, Select, Static

from tldw_chatbook.LLM_Management.llamacpp_connection import (
    LlamaCppConnectionTarget,
    canonical_base_url,
    connection_owner,
    probe_llamacpp_target,
)
from tldw_chatbook.LLM_Management.llamacpp_profiles import (
    LlamaCppLaunchProfileV1,
    LlamaCppProfileDocumentV1,
    LlamaCppProfileError,
    LlamaCppProfileRepository,
    LlamaCppTuning,
)

from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
    RuntimeRegistryError,
    RuntimeRepository,
)
from tldw_chatbook.Utils.prune_safe_select import PruneSafeSelect

from .llamacpp_fit_controls import FitSelection, LlamaCppFitControls
from .llamacpp_runtime_controls import LlamaCppRuntimeControls

if TYPE_CHECKING:
    from textual.worker import Worker

    from .llamacpp_comparison_panel import ComparisonSource

    from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
        ManagedGGUFChoice,
    )
    from tldw_chatbook.LLM_Management.llamacpp_associations import (
        LlamaCppAssociationRepository,
    )
    from tldw_chatbook.LLM_Management.llamacpp_fit import (
        FitLaunchDraft,
        RequestedLaunchSettings,
    )
    from tldw_chatbook.LLM_Management.llamacpp_observations import (
        EffectiveLaunchSettings,
        RuntimeObservation,
        ServingProperties,
    )
    from tldw_chatbook.Event_Handlers.LLM_Management_Events.llamacpp_runtime_qualification import (
        QualificationSubmission,
    )
    from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
        ServerLaunchClaim,
    )
    from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
        LlamaCppLaunchOptions,
    )
    from tldw_chatbook.Model_Artifacts import ArtifactRef, ModelArtifactService


_FIELDS = {
    "context_size": "Context size",
    "gpu_layers": "GPU layers (-1 = all)",
    "threads": "CPU threads",
    "parallel": "Parallel slots",
    "flash_attention": "Flash attention (on / off / auto)",
    "cache_type_k": "K cache type",
    "cache_type_v": "V cache type",
    "batch_size": "Logical batch size",
    "ubatch_size": "Physical batch size",
}
_TEXT_FIELDS = {"flash_attention", "cache_type_k", "cache_type_v"}
_OBSERVATIONS_GROUP = "llamacpp-observations"
_STATUS = {
    "unsupported_transport": (
        "Automatic verification is unavailable for these transport options. "
        "Enter the exact HTTP(S) endpoint and choose Check connection. "
        "TLS requires a trusted certificate; snapshots remain unavailable."
    ),
    "not_configured": "Connection unchecked.",
    "target_changed": "Target changed. Check again.",
    "checking": "Checking API health and model identity…",
    "ready": "API and model verified. Ready to use in Console.",
    "loading_model": "Model is loading. Check again after loading completes.",
    "choose_model": "Select a model, then check again.",
    "process_unavailable": "Local process is stopped or unavailable.",
    "credential_required": "Authentication required. Configure credentials for this exact endpoint in Settings, then check again.",
    "unsafe_model_id": "Server model ID is unsafe. Configure a non-path --alias and check again.",
    "model_missing": "Expected model is unavailable. Check the server alias and model.",
    "timeout": "Connection check timed out. Check the endpoint and try again.",
    "connection_failed": "Connection failed. Check the endpoint and server.",
    "health_failed": "Health check failed. Check the server configuration.",
    "invalid_models_response": "Server returned an unsupported model list.",
    "invalid_endpoint": "Enter an HTTP(S) endpoint without credentials, query, or fragment.",
    "screen_detached": "Connection unchecked. Check again before use.",
}


class LlamaCppSetupView(Vertical):
    """Session-local launch draft with device-local tuning profiles."""

    BUNDLED_CSS = """
    LlamaCppSetupView { height: auto; }
    LlamaCppSetupView Horizontal { height: auto; }
    LlamaCppSetupView .llamacpp-status { height: auto; }
    """

    def __init__(
        self,
        app_instance,
        *,
        repository=None,
        launch_options: Callable[[], LlamaCppLaunchOptions] | None = None,
        executable_path: Callable[[], str] | None = None,
        runtime_repository: RuntimeRepository | None = None,
        selected_managed_model: Callable[[], ArtifactRef | None] | None = None,
        managed_choices: Callable[[], tuple[ManagedGGUFChoice, ...]] | None = None,
        artifact_service: Callable[[], ModelArtifactService] | None = None,
        association_repository: LlamaCppAssociationRepository | None = None,
        fit_selection: Callable[[], FitSelection] | None = None,
        comparison_selection: Callable[[], ComparisonSource] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(id="llamacpp-setup-view", **kwargs)
        self.app_instance = app_instance
        self._launch_options = launch_options
        self._runtime_controls = (
            LlamaCppRuntimeControls(
                runtime_repository
                if runtime_repository is not None
                else RuntimeRepository(),
                executable_path=executable_path,
                on_selection=self.launch_draft_changed,
            )
            if executable_path is not None
            else None
        )
        self._associations = None
        if (
            self._runtime_controls is not None
            and selected_managed_model is not None
            and managed_choices is not None
            and artifact_service is not None
        ):
            from tldw_chatbook.LLM_Management.llamacpp_associations import (
                LlamaCppAssociationRepository,
            )

            from .llamacpp_association_controls import LlamaCppAssociationControls

            self._associations = LlamaCppAssociationControls(
                self,
                self._runtime_controls,
                association_repository or LlamaCppAssociationRepository(),
                selected_model=selected_managed_model,
                model_choices=managed_choices,
                artifact_service=artifact_service,
            )
        self._fit = (
            LlamaCppFitControls(
                selection=fit_selection,
                invalidate_preview=self._invalidate_preview,
                requested_draft=self._fit_requested_draft,
                service=artifact_service,
            )
            if fit_selection is not None and artifact_service is not None
            else None
        )
        self._comparison = None
        if (
            comparison_selection is not None
            and self._runtime_controls is not None
            and artifact_service is not None
        ):
            from .llamacpp_comparison_panel import LlamaCppComparisonPanel

            self._comparison = LlamaCppComparisonPanel(
                selection=comparison_selection,
                profiles=self._comparison_profiles,
                tuning=self.tuning,
                runtimes=self._runtime_controls.repository,
                service=artifact_service,
            )
        self._fit_selection_reader = fit_selection
        self._fit_binding: (
            tuple[ServerLaunchClaim, LlamaCppConnectionTarget, bytes] | None
        ) = None
        self._fit_properties: ServingProperties | None = None
        self._fit_observed_at: float | None = None
        self._fit_worker: Worker[None] | None = None
        self._fit_requested_revision = -1
        self._fit_requested_cache: RequestedLaunchSettings | None = None
        self._preview_revision = 0
        self._preview_text: str | None = None
        self._current_preview_text: str | None = None
        self.owner = connection_owner(app_instance)
        self.repository = repository or LlamaCppProfileRepository()
        self._profiles = LlamaCppProfileDocumentV1(version=1, revision=0, profiles=())
        self._profiles_loaded = False
        self._profile_busy = False
        self._hydrating = True
        self._local_claim = None
        self._local_url = None
        self._departing = None
        self._staged = None
        self._last_models = ()
        self._last_diagnostics = None
        self._last_refresh_gate: tuple[Any, ...] | None = None
        self._verified_observation_key: (
            tuple[LlamaCppConnectionTarget, bytes] | None
        ) = None
        self._observation_binding: tuple[LlamaCppConnectionTarget, bytes] | None = None
        self._observation: RuntimeObservation | None = None
        self._observation_worker: Worker[None] | None = None
        self._observation_cancelled = False
        self._qualification_cancel: QualificationSubmission | None = None
        self._qualifying_target: LlamaCppConnectionTarget | None = None
        self._qualification_result: tuple[LlamaCppConnectionTarget, str] | None = None
        self._draft = getattr(app_instance, "_llamacpp_lab_draft", {})
        if hasattr(app_instance, "_llm_server_lifecycle_lock"):
            from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
                current_server_claim,
            )

            claim = current_server_claim(app_instance, "llamacpp")
            if claim is not None and claim.purpose == "serving":
                self._local_claim = claim
                self._local_url = claim._connection_url

    def compose(self) -> ComposeResult:
        with Collapsible(title="Tuning and launch profiles", collapsed=True):
            yield PruneSafeSelect(
                [("Runtime defaults", "defaults")],
                value="defaults",
                allow_blank=False,
                id="llamacpp-profile-select",
            )
            yield Input(
                value=self._draft.get("name", ""),
                placeholder="Profile name",
                id="llamacpp-profile-name",
            )
            with Horizontal():
                for action in ("save", "delete", "reload"):
                    yield Button(
                        action.title(), id=f"llamacpp-profile-{action}", disabled=True
                    )
            yield Static(
                "Loading profiles…",
                id="llamacpp-profile-status",
                classes="llamacpp-status",
            )
            for field, label in _FIELDS.items():
                yield Label(label)
                yield Input(
                    value=self._draft.get(field, ""),
                    placeholder="Runtime default",
                    id="llamacpp-" + field.replace("_", "-"),
                )
        if self._runtime_controls is not None:
            yield self._runtime_controls
        if self._associations is not None:
            yield self._associations
        if self._fit is not None:
            yield self._fit
        if self._comparison is not None:
            yield self._comparison
        with Collapsible(
            title="Launch preview", collapsed=True, id="llamacpp-launch-preview"
        ):
            yield Static(
                "",
                id="llamacpp-current-launch",
                classes="llamacpp-status",
                markup=False,
            )
            yield Static(
                "Launch draft", id="llamacpp-preview-title", classes="section-title"
            )
            yield Static(
                "Preview the current launch settings before starting.",
                id="llamacpp-preview-command",
                classes="llamacpp-status",
                markup=False,
            )
            with Horizontal(classes="llamacpp-preview-actions"):
                yield Button("Preview launch", id="llamacpp-preview-launch")
                yield Button("Copy redacted", id="llamacpp-copy-launch", disabled=True)
        yield Label("Verified connection", classes="section-title")
        yield Input(
            value=self._draft.get("endpoint", ""),
            placeholder="Existing server URL, e.g. http://127.0.0.1:8080",
            id="llamacpp-existing-url",
        )
        yield PruneSafeSelect(
            [],
            prompt="Verified server model",
            id="llamacpp-connection-model",
            disabled=True,
        )
        with Horizontal():
            yield Button("Check connection", id="llamacpp-check")
            yield Button("Use in Console", id="llamacpp-use-console", disabled=True)
            yield Button("Make default…", id="llamacpp-make-default", disabled=True)
        yield Static(
            "Connection unchecked.",
            id="llamacpp-connection-status",
            classes="llamacpp-status",
        )
        if self._runtime_controls is not None:
            with Horizontal(classes="button-group"):
                yield Button(
                    "Qualify with this model", id="llamacpp-qualify", disabled=True
                )
                yield Button(
                    "Cancel qualification", id="llamacpp-qualify-cancel", disabled=True
                )
            yield Static(
                "",
                id="llamacpp-qualification-status",
                classes="llamacpp-status",
                markup=False,
            )
        yield Static("", id="llamacpp-bind-status", classes="llamacpp-status")
        yield Static(
            "Make default opens Settings for review and Save.",
            classes="llamacpp-status",
        )
        with Collapsible(
            title="Runtime observations", collapsed=True, id="llamacpp-observations"
        ):
            with Horizontal(classes="button-group"):
                yield Button(
                    "Refresh observations", id="llamacpp-observe", disabled=True
                )
                yield Button("Cancel", id="llamacpp-observe-cancel", disabled=True)
            yield Static(
                "Check the connection and select a verified model to view observations.",
                id="llamacpp-observation-status",
                classes="llamacpp-status",
                markup=False,
            )

    def on_mount(self) -> None:
        self.run_worker(
            self.profile_action("reload"), group="llamacpp-profiles", exclusive=True
        )
        self.call_after_refresh(self._finish_hydration)
        self.set_interval(0.5, self.refresh_state)
        self.refresh_state()

    def _finish_hydration(self) -> None:
        self._hydrating = False

    def _remember(self) -> None:
        if not self.is_mounted:
            return
        draft = {
            field: self.query_one("#llamacpp-" + field.replace("_", "-"), Input).value
            for field in _FIELDS
        }
        draft["name"] = self.query_one("#llamacpp-profile-name", Input).value
        try:
            draft["endpoint"] = canonical_base_url(
                self.query_one("#llamacpp-existing-url", Input).value
            )
        except ValueError:
            draft["endpoint"] = ""
        draft["profile_id"] = str(
            self.query_one("#llamacpp-profile-select", Select).value
        )
        self.app_instance._llamacpp_lab_draft = draft

    def tuning(self) -> LlamaCppTuning:
        values = {}
        for field in _FIELDS:
            value = self.query_one(
                "#llamacpp-" + field.replace("_", "-"), Input
            ).value.strip()
            values[field] = (
                (value if field in _TEXT_FIELDS else int(value)) if value else None
            )
        return LlamaCppTuning(**values)

    def _apply_tuning(self, tuning: LlamaCppTuning) -> None:
        for field in _FIELDS:
            widget = self.query_one("#llamacpp-" + field.replace("_", "-"), Input)
            value = getattr(tuning, field)
            with widget.prevent(Input.Changed):
                widget.value = "" if value is None else str(value)
        self.launch_draft_changed()
        self._remember()

    @property
    def profile_catalog(self) -> LlamaCppProfileDocumentV1:
        """Return the mounted profile projection for saved setup status."""
        return self._profiles

    def _comparison_profiles(self) -> LlamaCppProfileDocumentV1 | None:
        if not self._profiles_loaded or self._profile_busy or self.association_busy:
            return None
        return self._profiles

    @property
    def association_busy(self) -> bool:
        """Keep Start and profile writes from overlapping an accepted Recall."""
        return self._associations is not None and self._associations.recalling

    def association_profile_id(self) -> str | None:
        """Read the selected saved profile, or the runtime-defaults choice."""
        if not self._profiles_loaded or self._profile_busy:
            raise LlamaCppProfileError("Wait for tuning profiles to finish loading.")
        selection = self.query_one("#llamacpp-profile-select", Select).value
        return None if selection == "defaults" else str(selection)

    def association_draft_inputs(self) -> tuple[object, ...]:
        """Capture live widget values to fence events still queued at acceptance."""
        return (
            self._profile_busy,
            self.query_one("#llamacpp-profile-select", Select).value,
            self.query_one("#llamacpp-profile-name", Input).value,
            *self._tuning_input_values(),
        )

    def _tuning_input_values(self) -> tuple[str, ...]:
        return tuple(
            self.query_one("#llamacpp-" + field.replace("_", "-"), Input).value
            for field in _FIELDS
        )

    def association_tuning_changes(self, tuning: LlamaCppTuning) -> tuple[str, ...]:
        """Describe which mounted tuning fields the recalled profile would change."""
        target = tuple(
            "" if value is None else str(value)
            for value in (getattr(tuning, field) for field in _FIELDS)
        )
        return tuple(
            label
            for label, existing, desired in zip(
                _FIELDS.values(), self._tuning_input_values(), target, strict=True
            )
            if existing.strip() != desired
        )

    def _show_profiles(
        self, document: LlamaCppProfileDocumentV1, selection: object
    ) -> None:
        self._profiles = document
        self._profiles_loaded = True
        options = [
            ("Runtime defaults", "defaults"),
            *((profile.name, profile.profile_id) for profile in document.profiles),
        ]
        selector = self.query_one("#llamacpp-profile-select", Select)
        with selector.prevent(Select.Changed):
            selector.set_options(options)
            selector.value = (
                selection
                if selection in {value for _, value in options}
                else "defaults"
            )

    def apply_recalled_profile(
        self,
        document: LlamaCppProfileDocumentV1,
        profile_id: str | None,
        tuning: LlamaCppTuning,
    ) -> None:
        """Apply the current saved tuning to the next-launch draft."""
        self._show_profiles(document, profile_id or "defaults")
        name = self.query_one("#llamacpp-profile-name", Input)
        with name.prevent(Input.Changed):
            name.value = next(
                (
                    item.name
                    for item in document.profiles
                    if item.profile_id == profile_id
                ),
                "",
            )
        self._apply_tuning(tuning)

    def association_source_changed(self) -> None:
        """Refresh saved setup status when model authority or inventory changes."""
        if self._associations is not None:
            self._associations.refresh_owner_state()

    def _active(self) -> bool:
        from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
            server_is_active,
        )

        if not hasattr(self.app_instance, "_llm_server_lifecycle_lock"):
            return False
        return server_is_active(self.app_instance, "llamacpp")

    async def profile_action(self, action: str) -> None:
        if (
            (self.association_busy and action != "reload")
            or self._profile_busy
            or (action != "reload" and not self._profiles_loaded)
        ):
            return
        self._profile_busy = True
        self.refresh_state()
        try:
            selected = self.query_one("#llamacpp-profile-select", Select).value
            if not self._profiles_loaded:
                selected = self._draft.get("profile_id", selected)
            if action == "save":
                profile = LlamaCppLaunchProfileV1(
                    profile_id=str(uuid4())
                    if selected == "defaults"
                    else str(selected),
                    name=self.query_one("#llamacpp-profile-name", Input).value,
                    tuning=self.tuning(),
                )
                document = await asyncio.to_thread(
                    self.repository.save,
                    profile,
                    expected_revision=self._profiles.revision,
                )
                selected = profile.profile_id
            elif action == "delete":
                if selected == "defaults":
                    return
                document = await asyncio.to_thread(
                    self.repository.delete,
                    str(selected),
                    expected_revision=self._profiles.revision,
                )
                selected = "defaults"
            else:
                document = await asyncio.to_thread(self.repository.load)
            if not self.is_mounted:
                return
            self._show_profiles(document, selected)
            self._remember()
            self.query_one("#llamacpp-profile-status", Static).update(
                "Profiles loaded."
                if action == "reload"
                else "Profile saved."
                if action == "save"
                else "Profile deleted; current tuning kept as a draft."
            )
        except (LlamaCppProfileError, ValueError, OSError, QueryError):
            # QueryError: TASK-32800.1 contract -- a post-await lookup can
            # find the subtree removed; treat it as the action ending with
            # the view gone rather than letting NoMatches exit the app.
            if self.is_mounted:
                try:
                    self.query_one("#llamacpp-profile-status", Static).update(
                        "Profile action failed. Check values and name, then Reload before retrying. Existing profiles were preserved."
                    )
                except QueryError:
                    pass
        finally:
            self._profile_busy = False
            if self.is_mounted:
                self.refresh_state()

    @on(Select.Changed, "#llamacpp-profile-select")
    def _profile_selected(self, event: Select.Changed) -> None:
        event.stop()
        if self._hydrating or not self._profiles_loaded:
            return
        profile = next(
            (p for p in self._profiles.profiles if p.profile_id == event.value), None
        )
        self._apply_tuning(profile.tuning if profile else LlamaCppTuning())
        name = self.query_one("#llamacpp-profile-name", Input)
        with name.prevent(Input.Changed):
            name.value = profile.name if profile else ""
        self._remember()

    @on(Input.Changed)
    def _input_changed(self, event: Input.Changed) -> None:
        if event.input not in self.query(Input):
            return
        event.stop()
        if self._hydrating:
            return
        self._remember()
        if event.input.id == "llamacpp-profile-name" and self._associations is not None:
            self._associations.draft_changed()
        if event.input.id != "llamacpp-profile-name":
            if event.input.id != "llamacpp-existing-url":
                self.launch_draft_changed()
            else:
                self.invalidate()
            if event.input.id == "llamacpp-existing-url":
                if not self._active():
                    self._local_claim = None
                self._local_url = None
                self._last_models = ()
                selector = self.query_one("#llamacpp-connection-model", Select)
                with selector.prevent(Select.Changed):
                    selector.set_options([])
                    selector.value = Select.NULL
                self.refresh_state()

    @on(Select.Changed, "#llamacpp-connection-model")
    def _model_selected(self, event: Select.Changed) -> None:
        event.stop()
        self.invalidate(keep_models=True)

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        action = event.button.id or ""
        if event.button not in self.query(Button):
            return
        event.stop()
        if action in {"llamacpp-preview-launch", "llamacpp-copy-launch"}:
            if self.preview_launch() and action == "llamacpp-copy-launch":
                self.app_instance.copy_to_clipboard(self._preview_text)
                self.app_instance.notify("Redacted launch preview copied.")
            # The summary may grow above the invoking action. Scroll only after
            # its new layout exists so keyboard focus remains on screen.
            self.call_after_refresh(event.button.scroll_visible, animate=False)
        elif action.startswith("llamacpp-profile-"):
            self.run_worker(
                self.profile_action(action.removeprefix("llamacpp-profile-")),
                group="llamacpp-profiles",
                exclusive=True,
            )
        elif action == "llamacpp-check":
            self.run_worker(
                self.check_connection(), group="llamacpp-readiness", exclusive=True
            )
        elif action == "llamacpp-observe":
            self._start_observation()
        elif action == "llamacpp-observe-cancel":
            self._clear_observation(cancelled=True)
            self.refresh_state()
            self.query_one("#llamacpp-observe", Button).focus()
        elif action == "llamacpp-qualify":
            self._start_qualification()
        elif action == "llamacpp-qualify-cancel":
            self._cancel_qualification()
            self.refresh_state()
            qualify = self.query_one("#llamacpp-qualify", Button)
            if not qualify.disabled:
                qualify.focus()
        elif action in {
            "llamacpp-use-console",
            "llamacpp-make-default",
        } and not self.stage_handoff(default=action == "llamacpp-make-default"):
            self.app_instance.notify(
                "Connection changed. Check again before use.", severity="warning"
            )

    def runtime_controls(self) -> LlamaCppRuntimeControls | None:
        """Expose the mounted runtime selection to the Lab's Start handler."""
        return self._runtime_controls

    def launch_draft_changed(self) -> None:
        """Fence a stale preview without invalidating a different, live launch."""
        if self._associations is not None:
            self._associations.draft_changed()
        if self._fit is not None and self._fit.is_mounted:
            self._fit.invalidate_draft()
        self._invalidate_preview()
        if self._active():
            self.refresh_state()
        else:
            self.invalidate()

    def _invalidate_preview(self) -> None:
        self._preview_revision += 1
        self._preview_text = None
        if self.is_mounted:
            self.query_one("#llamacpp-preview-command", Static).update(
                "Launch settings changed. Preview again before copying."
            )
            self.query_one("#llamacpp-copy-launch", Button).disabled = True

    def _fit_requested_draft(self) -> RequestedLaunchSettings | None:
        from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
            LlamaCppLaunchValidationError,
        )

        if self._fit_requested_revision != self._preview_revision:
            self._fit_requested_cache = None
            self._fit_requested_revision = self._preview_revision
            if self._launch_options is not None:
                try:
                    self._fit_requested_cache = (
                        self._launch_options().requested_settings
                    )
                except (
                    LlamaCppLaunchValidationError,
                    RuntimeRegistryError,
                    ValueError,
                ):
                    pass
        return self._fit_requested_cache

    def fit_draft(self) -> FitLaunchDraft | None:
        """Capture the optional checked request without consuming it."""
        return self._fit.launch_draft() if self._fit is not None else None

    def fit_admitted(self, draft: FitLaunchDraft) -> None:
        """Retire the one-shot request that crossed worker admission."""
        if self._fit is not None:
            self._fit.consume(draft)

    def preview_launch(self) -> bool:
        """Render a fresh side-effect-free, redacted launch draft."""
        from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
            INVALID_TUNING_MESSAGE,
            LlamaCppLaunchValidationError,
        )

        self._preview_text = None
        try:
            if self._launch_options is None:
                raise LlamaCppLaunchValidationError(
                    "Launch controls are unavailable. Reopen Models and try again."
                )
            self._preview_text = self._launch_options().preview
            message = self._preview_text
        except (LlamaCppLaunchValidationError, RuntimeRegistryError) as error:
            message = str(error)
        except (ValueError, TypeError):
            message = INVALID_TUNING_MESSAGE
        self.query_one("#llamacpp-preview-command", Static).update(message)
        self.query_one("#llamacpp-copy-launch", Button).disabled = (
            self._preview_text is None
        )
        self._render_launch_state()
        return self._preview_text is not None

    def _render_launch_state(self) -> None:
        """Read the exact claim's sanitized summary; never rebuild it from edits."""
        from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
            current_server_claim,
        )

        active = self._active()
        claim = current_server_claim(self.app_instance, "llamacpp") if active else None
        if claim is not None and claim.purpose == "comparison":
            active = False
        current = getattr(claim, "_launch_preview", None)
        runtime = getattr(claim, "_runtime_ref", None)
        if current is not None and runtime is not None:
            current = f"Runtime {runtime.runtime_id[:8]}\n{current}"
        message = (
            "Current launch\n" + (current or "Preview unavailable for this launch.")
            if active
            else ""
        )
        widget = self.query_one("#llamacpp-current-launch", Static)
        widget.display = active
        if message != self._current_preview_text:
            self._current_preview_text = message
            widget.update(message)
        title = self.query_one("#llamacpp-preview-title", Static)
        title_copy = (
            "Next launch — current server unchanged" if active else "Launch draft"
        )
        if str(title.renderable) != title_copy:
            title.update(title_copy)

    def _in_view(self) -> bool:
        return (
            self.is_attached
            and self.screen is self.app.screen
            and all(node.display for node in self.ancestors_with_self)
        )

    def _can_qualify(
        self, target: LlamaCppConnectionTarget | None, claim: ServerLaunchClaim | None
    ) -> bool:
        return (
            target is not None
            and target.runtime_owner == "lab_process"
            and claim is not None
            and claim is self._local_claim
            and claim._runtime_ref is not None
            and getattr(claim, "_qualification_launch", None) is not None
            and not claim.cancel_event.is_set()
        )

    def _render_qualification(
        self, target: LlamaCppConnectionTarget | None, claim: ServerLaunchClaim | None
    ) -> None:
        controls = self._runtime_controls
        if controls is None:
            return
        eligible = self._can_qualify(target, claim)
        if self._qualification_cancel is not None and (
            not eligible or target != self._qualifying_target
        ):
            self._cancel_qualification(report=False)
        busy = self._qualification_cancel is not None
        self.query_one("#llamacpp-qualify", Button).disabled = (
            busy or not eligible or controls.available_revision is None
        )
        cancel = self.query_one("#llamacpp-qualify-cancel", Button)
        cancel.display = busy
        cancel.disabled = not busy
        result = self._qualification_result
        if busy:
            message = "Waiting for a model response…"
        elif result is not None and result[0] == target:
            message = result[1]
        elif eligible:
            message = (
                "Sends one short test prompt and records this configuration for rollback."
                if controls.available_revision is not None
                else "Load Registered runtimes to record qualification."
            )
        elif target is not None and target.runtime_owner == "lab_process":
            message = (
                getattr(claim, "_qualification_notice", None)
                or "Select a registered runtime for Start, then verify the launched server."
            )
        else:
            message = "Start a registered runtime and verify its connection to qualify."
        status = self.query_one("#llamacpp-qualification-status", Static)
        if str(status.renderable) != message:
            status.update(message)

    def _start_qualification(self) -> None:
        controls = self._runtime_controls
        claim = self._local_claim
        target = self.owner.snapshot().target
        if (
            controls is None
            or claim is None
            or target is None
            or self._qualification_cancel is not None
            or not self._in_view()
            or not self._can_qualify(target, claim)
        ):
            return
        revision = controls.available_revision
        if revision is None:
            return
        from tldw_chatbook.Event_Handlers.LLM_Management_Events.llamacpp_runtime_qualification import (
            QualificationSubmission,
        )

        cancel = self._qualification_cancel = QualificationSubmission()
        self._qualifying_target = target
        self._qualification_result = None
        self._render_qualification(target, claim)
        self.run_worker(
            self._qualify(claim, target, controls, revision, cancel),
            group="llamacpp-qualification",
            exclusive=True,
        )

    async def _qualify(
        self,
        claim: ServerLaunchClaim,
        target: LlamaCppConnectionTarget,
        controls: LlamaCppRuntimeControls,
        revision: int,
        cancel: QualificationSubmission,
    ) -> None:
        from tldw_chatbook.Event_Handlers.LLM_Management_Events.llamacpp_runtime_qualification import (
            qualify_running_runtime,
        )

        try:
            before = controls.qualification_history
            catalog = await qualify_running_runtime(
                self.app_instance,
                claim,
                self.owner,
                target,
                controls.repository,
                expected_revision=revision,
                credential=self._credential(target.base_url),
                submission=cancel,
                is_current=lambda: not cancel.is_cancelled(),
            )
            if self._in_view() and not cancel.is_cancelled():
                controls.apply_catalog_update(catalog)
                if self.owner.is_current(target):
                    details = ""
                    resources = claim._runtime_resources
                    if resources is not None:
                        process_id = resources.runtime.marker.claim_id
                        receipt = next(
                            (
                                entry.receipts[0]
                                for entry in catalog.history
                                if entry.receipts[0].claim_id == process_id
                                and entry not in before
                            ),
                            None,
                        )
                        if receipt is not None:
                            details = f" {controls.qualification_label(receipt)}."
                            controls.show_qualified_context(receipt.context)
                    self._qualification_result = (
                        target,
                        f"Model response verified.{details} See Qualification history.",
                    )
        except RuntimeRegistryError as error:
            if (
                self._in_view()
                and not cancel.is_cancelled()
                and self.owner.is_current(target)
            ):
                self._qualification_result = (target, str(error))
        finally:
            if self._qualification_cancel is cancel:
                self._qualification_cancel = None
                self._qualifying_target = None
                self.refresh_state()

    def _cancel_qualification(self, *, report: bool = True) -> None:
        if self._qualification_cancel is not None:
            if not self._qualification_cancel.cancel():
                return
            self._qualification_cancel = None
            self._qualifying_target = None
            self.workers.cancel_group(self, "llamacpp-qualification")
            if report:
                target = self.owner.snapshot().target
                if target is not None:
                    self._qualification_result = (target, "Qualification cancelled.")

    def invalidate(self, *, keep_models: bool = False) -> None:
        self._departing = None
        self.owner.invalidate(keep_models=keep_models)
        self.refresh_state()

    def launch_started(self, host: str, port: str, claim) -> None:
        if self._fit_selection_reader is not None:
            selection = self._fit_selection_reader()
            claim._fit_launch_label = selection.model_label, selection.runtime_label
        self._clear_fit_observation()
        self._local_claim = claim
        self._local_url = claim._connection_url
        widget = self.query_one("#llamacpp-existing-url", Input)
        with widget.prevent(Input.Changed):
            widget.value = self._local_url or ""
        self.invalidate()
        self._remember()
        if self._local_url is None:
            self.owner.invalidate("unsupported_transport")
            self.refresh_state()
            return
        self.run_worker(
            self.check_connection(local=True),
            group="llamacpp-readiness",
            exclusive=True,
        )

    def _credential(self, base_url: str) -> str | None:
        # Never forward a configured secret to a newly entered endpoint.
        from tldw_chatbook.Chat.provider_readiness import resolve_provider_credential

        config = getattr(self.app_instance, "app_config", {})
        api_settings = (
            config.get("api_settings", {}) if isinstance(config, Mapping) else {}
        )
        settings = (
            api_settings.get("llama_cpp", {})
            if isinstance(api_settings, Mapping)
            else {}
        )
        if not isinstance(settings, Mapping):
            return None
        configured = (
            settings.get("api_base")
            or settings.get("api_url")
            or settings.get("base_url")
        )
        if not isinstance(configured, str):
            return None
        try:
            if canonical_base_url(configured) != base_url:
                return None
        except ValueError:
            return None
        return resolve_provider_credential("llama_cpp", settings, environ=os.environ)[0]

    @staticmethod
    def _credential_digest(credential: str | None) -> bytes:
        return sha256((credential or "").encode("utf-8", "surrogatepass")).digest()

    def _observation_visible(self) -> bool:
        if not self._in_view():
            return False
        panel = self.query("#llamacpp-observations")
        return bool(panel) and not panel.first(Collapsible).collapsed

    @on(Collapsible.Expanded, "#llamacpp-observations")
    @on(Collapsible.Collapsed, "#llamacpp-observations")
    def _observation_visibility_changed(self) -> None:
        self.refresh_state()

    def _clear_observation(self, *, cancelled: bool = False) -> None:
        if self._observation_worker is not None:
            self._observation_worker.cancel()
            self._observation_worker = None
        self._observation_binding = None
        self._observation = None
        self._observation_cancelled = cancelled

    def _observation_key(
        self, target: LlamaCppConnectionTarget | None
    ) -> tuple[LlamaCppConnectionTarget, bytes] | None:
        if target is None or not self._observation_visible():
            return None
        if target.runtime_owner == "external_server":
            try:
                url = self.query_one("#llamacpp-existing-url", Input).value
                model = self.query_one("#llamacpp-connection-model", Select).value
                if (
                    canonical_base_url(url) != target.base_url
                    or model != target.model_id
                ):
                    return None
            except (ValueError, QueryError):
                return None
        key = (target, self._credential_digest(self._credential(target.base_url)))
        return key if key == self._verified_observation_key else None

    def _start_observation(self) -> None:
        target = self.owner.snapshot().target
        key = self._observation_key(target)
        if key is None or self._observation_worker is not None:
            return
        self._clear_observation()
        self._observation_binding = key
        self._observation_worker = self.run_worker(
            self._observe(key), group=_OBSERVATIONS_GROUP, exclusive=True
        )
        self.refresh_state()

    async def _observe(self, key: tuple[LlamaCppConnectionTarget, bytes]) -> None:
        from textual.worker import get_current_worker

        from tldw_chatbook.LLM_Management.llamacpp_observations import observe_runtime

        worker = get_current_worker()
        target, digest = key
        credential = self._credential(target.base_url)

        def current() -> bool:
            return (
                self._observation_worker is worker
                and not worker.is_cancelled
                and self._observation_key(self.owner.snapshot().target) == key
            )

        try:
            if self._credential_digest(credential) == digest and current():
                observation = await observe_runtime(
                    target, credential=credential, current=current
                )
                if current():
                    self._observation = observation
        finally:
            if self._observation_worker is worker:
                self._observation_worker = None
                self.refresh_state()

    def _clear_fit_observation(self) -> None:
        if self._fit_worker is not None:
            self._fit_worker.cancel()
            self._fit_worker = None
        self._fit_binding = None
        self._fit_properties = None
        self._fit_observed_at = None

    @on(Collapsible.Toggled, "#llamacpp-fit")
    def _fit_visibility_changed(self) -> None:
        self.refresh_state()

    def _fit_observation_key(
        self,
        target: LlamaCppConnectionTarget | None,
        claim: ServerLaunchClaim | None,
    ) -> tuple[ServerLaunchClaim, LlamaCppConnectionTarget, bytes] | None:
        from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
            snapshot_claim_is_live,
        )

        if (
            self._fit is None
            or not self._fit.panel_open
            or target is None
            or target.runtime_owner != "lab_process"
            or claim is None
            or claim is not self._local_claim
            or claim._process_pin is None
            or not snapshot_claim_is_live(self.app_instance, claim)
        ):
            return None
        key = target, self._credential_digest(self._credential(target.base_url))
        if key != self._verified_observation_key:
            return None
        return claim, *key

    async def _observe_fit_properties(
        self, binding: tuple[ServerLaunchClaim, LlamaCppConnectionTarget, bytes]
    ) -> None:
        from textual.worker import get_current_worker

        from tldw_chatbook.LLM_Management.llamacpp_observations import (
            observe_owned_properties,
        )

        worker = get_current_worker()
        claim, target, _digest = binding
        marker = claim._process_pin

        def current() -> bool:
            return (
                not worker.is_cancelled
                and self._fit_worker is worker
                and self._fit_observation_key(
                    self.owner.snapshot().target, self._local_claim
                )
                == binding
                and claim._process_pin is marker
            )

        try:
            if marker is None or not current():
                return
            if not await asyncio.to_thread(self._fit_sources_current, claim):
                if current():
                    self._fit_properties = None
                return
            if current():
                properties = await observe_owned_properties(
                    target,
                    marker,
                    credential=self._credential(target.base_url),
                    current=current,
                )
                if current():
                    self._fit_properties = properties
        finally:
            if self._fit_worker is worker:
                self._fit_observed_at = monotonic()
                self._fit_worker = None
                self.refresh_state()

    @staticmethod
    def _fit_sources_current(claim: ServerLaunchClaim) -> bool:
        for verify in (claim._runtime_revalidate, claim._fit_model_revalidate):
            if verify is not None:
                try:
                    verify()
                except (RuntimeRegistryError, OSError, ValueError):
                    return False
        return True

    def _render_fit(
        self, target: LlamaCppConnectionTarget | None, claim: ServerLaunchClaim | None
    ) -> None:
        if self._fit is None:
            return
        self._fit.render_draft(active=claim is not None)
        key = self._fit_observation_key(target, claim)
        if key != self._fit_binding:
            self._clear_fit_observation()
            self._fit_binding = key
        if (
            key is not None
            and self._fit_worker is None
            and (
                self._fit_observed_at is None
                or monotonic() - self._fit_observed_at >= 10
            )
        ):
            self._fit_worker = self.run_worker(
                self._observe_fit_properties(key),
                group="llamacpp-fit-properties",
                exclusive=True,
            )
        effective: EffectiveLaunchSettings | None = None
        if (
            key is not None
            and claim is not None
            and claim._diagnostics is not None
            and self._fit_properties is not None
        ):
            from tldw_chatbook.LLM_Management.llamacpp_observations import (
                project_effective_settings,
            )

            effective = project_effective_settings(
                claim._diagnostics, self._fit_properties
            )
        self._fit.show_effective(
            label=claim._fit_launch_label if claim is not None else None,
            requested=claim._requested_settings if claim is not None else None,
            effective=effective,
            pending=claim is not None
            and (target is None or self._fit_worker is not None),
        )

    def _render_observations(
        self, target: LlamaCppConnectionTarget | None, claim: ServerLaunchClaim | None
    ) -> None:
        if not self._observation_visible():
            if self._observation_worker is not None or self._observation is not None:
                self._clear_observation()
            return
        key = self._observation_key(target)
        if key is None or self._observation_binding not in (None, key):
            self._clear_observation()
        busy = self._observation_worker is not None
        self.query_one("#llamacpp-observe", Button).disabled = key is None or busy
        self.query_one("#llamacpp-observe-cancel", Button).disabled = not busy
        if target is None:
            text = (
                "Check the connection and select a verified model to view observations."
            )
        elif key is None:
            text = "Check the connection again to refresh observations."
        elif busy:
            text = "Reading runtime properties and available metrics…"
        elif self._observation_cancelled:
            text = "Observation cancelled."
        elif self._observation is None:
            text = "Refresh to read this server’s runtime observations."
        else:
            owned = target.runtime_owner == "lab_process" and claim is self._local_claim
            sink = claim._diagnostics if owned and claim is not None else None
            text = self._observation_text(
                self._observation,
                configured=claim._configured_context
                if owned and claim is not None
                else None,
                total=sink.context_total() if sink is not None else None,
            )
        status = self.query_one("#llamacpp-observation-status", Static)
        if str(status.renderable) != text:
            status.update(text)

    @staticmethod
    def _observation_text(
        observation: RuntimeObservation, *, configured: int | None, total: int | None
    ) -> str:
        def tokens(value: int | None) -> str:
            return f"{value:,} tokens" if value is not None else "Unknown"

        def rate(value: float | None) -> str:
            return f"{value:,.2f} tokens/s" if value is not None else "Unavailable"

        props, metrics = observation.properties, observation.metrics
        rows = [
            f"Observed {observation.checked_at.astimezone():%Y-%m-%d %H:%M:%S %Z}",
            f"Configured context  {tokens(configured)}",
            f"Context per slot  {tokens(props.per_slot if props else None)}",
            f"Total runtime context  {tokens(total)}",
            f"Server slots  {props.slots if props and props.slots is not None else 'Unknown'}",
        ]
        if metrics is None:
            rows.append("Metrics unavailable")
        else:
            rows.extend(
                (
                    f"Reported prompt rate  {rate(metrics.prompt_rate)}",
                    f"Reported generation rate  {rate(metrics.decode_rate)}",
                    "KV cache occupancy  "
                    + (
                        f"{metrics.kv_usage:.1%}"
                        if metrics.kv_usage is not None
                        else "Unavailable"
                    ),
                )
            )
            if metrics.kv_tokens is not None:
                rows.append(f"Reported KV cache  {tokens(metrics.kv_tokens)}")
        return "\n".join(rows)

    async def check_connection(self, *, local: bool = False) -> None:
        from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
            current_server_claim,
            snapshot_claim_is_live,
        )

        if local and self._local_url is None:
            self.owner.invalidate("unsupported_transport")
            self.refresh_state()
            return
        local = local or (self._local_claim is not None and self._local_url is not None)
        claim = self._local_claim
        try:
            endpoint = (
                self._local_url
                if local
                else self.query_one("#llamacpp-existing-url", Input).value
            )
            selected = self.query_one("#llamacpp-connection-model", Select).value
            request = self.owner.begin(
                endpoint,
                runtime_owner="lab_process" if local else "external_server",
                model_id=None if local or selected is Select.NULL else str(selected),
                live_check=(lambda: snapshot_claim_is_live(self.app_instance, claim))
                if local
                else None,
            )
        except (TypeError, ValueError):
            self.owner.invalidate("invalid_endpoint")
            try:
                self.query_one("#llamacpp-connection-status", Static).update(
                    "Enter a valid HTTP(S) endpoint without credentials, query, or fragment."
                )
            except QueryError:
                pass
            return
        self._departing = None
        self.refresh_state()
        for attempt in range(60 if local else 1):
            if not self.is_mounted or self.owner.snapshot().request is not request:
                return
            credential = self._credential(request.base_url)
            result = await probe_llamacpp_target(request, credential=credential)
            if (
                self.owner.snapshot().request is request
                and self._credential(request.base_url) != credential
            ):
                self.invalidate(keep_models=True)
                return
            if not self.is_mounted or not self.owner.accept(result):
                return
            target = self.owner.snapshot().target
            if target is not None:
                self._verified_observation_key = (
                    target,
                    self._credential_digest(credential),
                )
            self.refresh_state()
            if result.code == "ready" or not local:
                return
            if (
                claim.cancel_event.is_set()
                or current_server_claim(self.app_instance, "llamacpp") is not claim
            ):
                return
            if result.code not in {
                "loading_model",
                "connection_failed",
                "process_unavailable",
                "timeout",
            }:
                return
            if attempt < 59:
                await asyncio.sleep(1)

    def refresh_state(self) -> None:
        # TASK-32800.1 posture: async workers reach here from finally
        # blocks, outside their own guarded try -- on a slow machine the
        # subtree can already be gone, and an escaping NoMatches would
        # fail the worker (observed on the macos GGUF lane). There is
        # nothing left to refresh in that case.
        try:
            self._refresh_state_locked()
        except QueryError:
            return

    def _refresh_state_locked(self) -> None:
        if not self.is_mounted:
            return
        active = self._active()
        snapshot = self.owner.snapshot()
        # Equality gate (task-34916): everything painted below derives from
        # these inputs, so the 2Hz timer skips the whole DOM walk while idle.
        # snapshot fields are read as values because the owner mutates its
        # cached snapshot in place. Diagnostics keeps its own identity gate
        # and runs on every tick regardless.
        from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
            current_server_claim,
            snapshot_claim_is_live,
        )

        claim = current_server_claim(self.app_instance, "llamacpp") if active else None
        if claim is not None and claim.purpose == "comparison":
            claim = None
        if self._comparison is not None:
            self._comparison.refresh_state()
        if self._runtime_controls is not None:
            self._runtime_controls.set_running(
                claim._runtime_ref if claim is not None else None,
                live=claim is not None
                and snapshot_claim_is_live(self.app_instance, claim),
            )
            self._render_qualification(snapshot.target, claim)
        self.association_source_changed()
        self._render_fit(snapshot.target, claim)
        gate = (
            active,
            self._profile_busy,
            self._profiles_loaded,
            snapshot.code,
            snapshot.state,
            snapshot.target,
            tuple(snapshot.model_ids or ()),
            getattr(claim, "_launch_preview", None),
            getattr(claim, "_runtime_ref", None),
            getattr(self._local_claim, "_connection_exposed", False),
            self._local_claim is not None and self._local_claim.cancel_event.is_set(),
        )
        if gate == self._last_refresh_gate:
            self._render_observations(snapshot.target, claim)
            self._render_diagnostics()
            return
        self._last_refresh_gate = gate
        self._render_launch_state()
        self.query_one("#llamacpp-profile-select", Select).disabled = (
            self._profile_busy or not self._profiles_loaded
        )
        for action in ("save", "delete", "reload"):
            self.query_one("#llamacpp-profile-" + action, Button).disabled = (
                self._profile_busy or (action != "reload" and not self._profiles_loaded)
            )
        status = _STATUS.get(snapshot.code, "Connection unavailable. Check again.")
        if (
            active
            and claim is not None
            and claim._connection_url is None
            and snapshot.state == "not_configured"
        ):
            status = _STATUS["unsupported_transport"]
        if (
            snapshot.code == "process_unavailable"
            and active
            and self._local_claim is not None
            and not self._local_claim.cancel_event.is_set()
        ):
            status = "Starting process. Waiting for API readiness…"
        connection_status = self.query_one("#llamacpp-connection-status", Static)
        if str(connection_status.renderable) != status:
            connection_status.update(status)
        bind_status = self.query_one("#llamacpp-bind-status", Static)
        exposed = active and bool(
            getattr(self._local_claim, "_connection_exposed", False)
        )
        bind_status.display = exposed
        bind_copy = (
            "Server listens beyond loopback. Review server authentication and network access."
            if exposed
            else ""
        )
        if str(bind_status.renderable) != bind_copy:
            bind_status.update(bind_copy)
        for action in ("use-console", "make-default"):
            self.query_one("#llamacpp-" + action, Button).disabled = (
                snapshot.target is None
            )
        self.query_one("#llamacpp-check", Button).disabled = (
            snapshot.state == "checking"
        )
        automatic_local = (
            active and claim is not None and claim._connection_url is not None
        )
        self.query_one("#llamacpp-existing-url", Input).disabled = automatic_local
        model = self.query_one("#llamacpp-connection-model", Select)
        if snapshot.model_ids != self._last_models:
            self._last_models = snapshot.model_ids
            with model.prevent(Select.Changed):
                model.set_options([(value, value) for value in snapshot.model_ids])
        if snapshot.target and model.value != snapshot.target.model_id:
            with model.prevent(Select.Changed):
                model.value = snapshot.target.model_id
        model.disabled = automatic_local or not self._last_models
        self._render_observations(snapshot.target, claim)
        self._render_diagnostics()

    def _render_diagnostics(self) -> None:
        from textual.widgets import RichLog

        claim = getattr(self.app_instance, "_llamacpp_diagnostics_claim", None)
        sink = getattr(claim, "_diagnostics", None)
        entries = sink.snapshot() if sink is not None else ()
        identity = (claim, entries)
        if identity == self._last_diagnostics:
            return
        self._last_diagnostics = identity
        try:
            log = self.parent.query_one("#llamacpp-log-output", RichLog)
        except (QueryError, AttributeError):
            return
        log.clear()
        for entry in entries:
            log.write(entry)

    def stage_handoff(self, *, default: bool) -> bool:
        from tldw_chatbook.Constants import TAB_CHAT, TAB_SETTINGS
        from tldw_chatbook.UI.Navigation.llamacpp_handoff import (
            LlamaCppConsoleIntent,
            LlamaCppDefaultIntent,
        )
        from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
        from tldw_chatbook.UI.Navigation.pending_handoff_store import (
            HandoffChannel,
            PendingHandoffStore,
        )

        target = self.owner.snapshot().target
        store = getattr(self.app_instance, "pending_handoffs", None)
        if (
            not self.is_attached
            or target is None
            or type(store) is not PendingHandoffStore
        ):
            return False
        intent = (
            LlamaCppDefaultIntent if default else LlamaCppConsoleIntent
        ).from_target(target)
        channel = (
            HandoffChannel.LLAMACPP_DEFAULT
            if default
            else HandoffChannel.LLAMACPP_CONSOLE
        )
        try:
            revision = store.stage(channel, intent)
        except (ValueError, TypeError, RuntimeError):
            return False
        self._departing = target
        self._staged = (channel, revision, intent)
        try:
            posted = self.owner.is_current(target) and self.post_message(
                NavigateToScreen(
                    TAB_SETTINGS if default else TAB_CHAT,
                    {"category": "providers-models"} if default else None,
                )
            )
        except Exception:  # noqa: BLE001 - failed UI dispatch must discard its exact intent
            posted = False
        if posted:
            return True
        store.discard_pending_exact(channel, revision, intent)
        self._departing = None
        self._staged = None
        return False

    def owns_comparison_confirmation_suspend(self) -> bool:
        """Preserve comparison confirmation on the Lab's own modal suspend."""
        return (
            self._comparison is not None
            and self._comparison.owns_confirmation_suspend()
        )

    def deactivate(self) -> None:
        if self._associations is not None:
            if self._associations.owns_confirmation_suspend():
                return
            self._associations.deactivate()
        if self._comparison is not None:
            self._comparison.deactivate()
        self._clear_observation()
        self._clear_fit_observation()
        if self._fit is not None:
            self._fit.deactivate()
        self._cancel_qualification(report=False)
        self._qualification_result = None
        if self._runtime_controls is not None:
            if self._runtime_controls.owns_confirmation_suspend():
                return
            self._runtime_controls.deactivate()
        if self.query(Input):
            self._remember()
        store = getattr(self.app_instance, "pending_handoffs", None)
        preserve = False
        if (
            self._staged is not None
            and self._departing is not None
            and self.owner.is_current(self._departing)
        ):
            channel, revision, _intent = self._staged
            preserve = store.exact_revision_status(channel, revision) in {
                "pending",
                "in_flight",
            }
        if not preserve:
            self.owner.invalidate("screen_detached")
        self.workers.cancel_group(self, "llamacpp-readiness")

    def on_unmount(self) -> None:
        self.deactivate()
