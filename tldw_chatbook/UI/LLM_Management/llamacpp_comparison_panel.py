"""Explicit A/B launch selection, run status, and device-local history."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.widgets import Button, Collapsible, Label, Select, Static

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
    release_server_claim,
    reserve_server_launch,
    server_is_active,
    sync_current_llm_destination,
)
from tldw_chatbook.LLM_Management.llamacpp_comparison_lock import (
    comparison_host_supported,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events.llamacpp_comparison_owner import ComparisonOwner
from tldw_chatbook.LLM_Management.llamacpp_comparison_store import (
    ComparisonCatalog,
    ComparisonRepository,
    ComparisonStoreError,
)
from tldw_chatbook.LLM_Management.llamacpp_profile_comparison import (
    RUN_TIMEOUT_SECONDS,
    SAMPLE_ORDER,
    CapturedProfile,
    ComparisonError,
    ComparisonProgress,
    ComparisonRequest,
    ComparisonResult,
    ComparisonSubmission,
    run_comparison,
    runtime_supports_comparison,
    validate_comparison,
)
from tldw_chatbook.Utils.prune_safe_select import PruneSafeSelect
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

if TYPE_CHECKING:
    from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
        ServerLaunchClaim,
    )
    from tldw_chatbook.LLM_Management.llamacpp_profiles import (
        LlamaCppProfileDocumentV1,
        LlamaCppTuning,
    )
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        RuntimeRepository,
        RuntimeView,
    )
    from tldw_chatbook.Model_Artifacts import ArtifactRef, ModelArtifactService


_FIELDS = (
    ("context_size", "Context"),
    ("threads", "CPU and batch threads"),
    ("batch_size", "Logical batch"),
    ("ubatch_size", "Physical batch"),
)
_PHASES = {
    "starting": "Checking and starting the child",
    "warmup": "Warming the process",
    "measuring": "Measuring the fixed request",
    "cleanup": "Stopping the child",
}
_COMMON_SETTINGS = (
    "CPU only, 0 GPU layers, one slot, Flash Attention off, f16 K/V, "
    "Fit off, projector unset. Comparison uses its own launch arguments."
)
_INPUT_HELP = (
    "Select two saved profiles or capture the launch tuning for each arm. "
    "Set all nine tuning fields explicitly. Use 512–4,096 context tokens, "
    "1–64 CPU threads within your machine’s logical CPU count, "
    "and batches up to 1,024 tokens. "
    "Physical batch ≤ logical batch ≤ context."
)


@dataclass(frozen=True)
class ComparisonSource:
    """The selected shared sources and their bounded confirmation label."""

    runtime: RuntimeView
    model_ref: ArtifactRef
    model_label: str


def _tuning_text(tuning: LlamaCppTuning) -> str:
    return ", ".join(
        f"{label} {value if (value := getattr(tuning, field)) is not None else 'default'}"
        for field, label in _FIELDS
    )


def _result_text(result: ComparisonResult) -> str:
    summary = result.summary()
    lines = [
        f"Managed GGUF {result.model_ref.artifact_id} · {result.model_ref.variant}",
        f"Model SHA-256 {result.model_sha256}",
        f"Runtime {result.runtime_ref.runtime_id[:8]} · {result.runtime_build}",
        f"Bundle SHA-256 {result.runtime_ref.fingerprint}",
        "Four measurements per arm. Median [min–max] and signed B − A.",
    ]
    for label, key, units in (
        ("First-token latency", "ttft_ms", "ms"),
        ("Prompt throughput", "prompt_tps", "tok/s"),
        ("Decode throughput", "decode_tps", "tok/s"),
    ):
        a, b = getattr(summary.a, key), getattr(summary.b, key)
        delta = getattr(summary.delta, key)
        lines.append(
            f"{label} ({units})\n"
            f"  A {a.median:,.2f} [{a.minimum:,.2f}–{a.maximum:,.2f}]\n"
            f"  B {b.median:,.2f} [{b.minimum:,.2f}–{b.maximum:,.2f}]\n"
            f"  B − A {delta:+,.2f}"
        )
    for arm, evidence in (("A", result.a), ("B", result.b)):
        profile = evidence.profile
        identity = (
            f"profile {profile.profile_id[:8]}" if profile.profile_id else "draft"
        )
        effective = evidence.effective
        lines.append(
            f"{arm} · {identity}\n"
            f"  Verified {_tuning_text(profile.tuning)} · {effective.context_per_slot} tokens per slot"
        )
    lines.extend(
        (
            "Verified CPU only, one slot, Flash Attention off, f16 K/V.",
            "Warm process, zero reported prompt reuse. OS cache and system load can vary.",
        )
    )
    return "\n".join(lines)


class LlamaCppComparisonPanel(Collapsible):
    """Run the fixed workload on the exact shared Lab selection."""

    def __init__(
        self,
        *,
        selection: Callable[[], ComparisonSource],
        profiles: Callable[[], LlamaCppProfileDocumentV1 | None],
        tuning: Callable[[], LlamaCppTuning],
        runtimes: RuntimeRepository,
        service: Callable[[], ModelArtifactService],
    ) -> None:
        self._selection = selection
        self._profiles = profiles
        self._tuning = tuning
        self._runtimes = runtimes
        self._service = service
        self._repository = ComparisonRepository()
        self._arms = {
            arm: PruneSafeSelect(
                [], prompt="Choose a profile", id=f"llamacpp-comparison-{arm}"
            )
            for arm in ("a", "b")
        }
        self._capture = {
            arm: Button(
                Text(f"Capture draft for {arm.upper()}"),
                id=f"llamacpp-comparison-capture-{arm}",
            )
            for arm in self._arms
        }
        self._captured: dict[str, CapturedProfile] = {}
        self._profile_options: tuple[tuple[str, str], ...] | None = None
        self._availability = Static("", classes="llamacpp-status", markup=False)
        self._status = Static(
            "", id="llamacpp-comparison-status", classes="llamacpp-status", markup=False
        )
        self._start = Button(
            "Review comparison",
            id="llamacpp-comparison-start",
            variant="primary",
            disabled=True,
        )
        self._cancel = Button(
            "Cancel comparison", id="llamacpp-comparison-cancel", disabled=True
        )
        self._history_select = PruneSafeSelect(
            [],
            prompt="Select a saved result",
            id="llamacpp-comparison-history",
            disabled=True,
        )
        self._history = ComparisonCatalog()
        self._result = Static(
            "", id="llamacpp-comparison-result", classes="llamacpp-status", markup=False
        )
        self._reload = Button("Reload results", id="llamacpp-comparison-reload")
        self._delete = Button(
            "Delete result",
            id="llamacpp-comparison-delete",
            variant="error",
            disabled=True,
        )
        self._history_status = Static(
            "",
            id="llamacpp-comparison-history-status",
            classes="llamacpp-status",
            markup=False,
        )
        self._history_pending = True
        self._history_busy = False
        self._notice = ""
        self._preferred_result: str | None = None
        self._confirmation: ConfirmationDialog | None = None
        self._confirmation_suspend = False
        self._submission: ComparisonSubmission | None = None
        self._cancelling = False
        self._view_revision = 0
        super().__init__(
            title="Compare profiles", collapsed=True, id="llamacpp-comparison"
        )

    def compose(self) -> ComposeResult:
        yield Label(_INPUT_HELP)
        yield Label(_COMMON_SETTINGS)
        for arm in self._arms:
            yield Label(f"Profile {arm.upper()}")
            yield self._arms[arm]
            yield self._capture[arm]
        yield self._availability
        yield self._start
        yield self._cancel
        yield self._status
        yield Label("Results on this device")
        yield self._history_select
        yield self._reload
        yield self._delete
        yield self._history_status
        yield self._result

    @property
    def panel_open(self) -> bool:
        """Whether this view can accept a comparison action."""
        return (
            self.is_attached
            and not self.collapsed
            and self.screen is self.app.screen
            and all(node.display for node in self.ancestors_with_self)
        )

    def owns_confirmation_suspend(self) -> bool:
        """Keep the exact confirmation alive through the Lab's modal suspend."""
        expected = (
            self._confirmation_suspend
            and self._confirmation is not None
            and self.app.screen is self._confirmation
            and all(node.display for node in self.ancestors_with_self)
        )
        self._confirmation_suspend = False
        return expected

    def deactivate(self) -> None:
        """Cancel the owned run and fence callbacks when leaving the Lab."""
        self._view_revision += 1
        self._confirmation = None
        self._confirmation_suspend = False
        if self._submission is not None:
            self._submission.cancel()
        self._notice = ""
        self._preferred_result = None
        self._history_pending = True
        if self.is_attached:
            self._text(self._status, "")

    def on_unmount(self) -> None:
        self.deactivate()

    @staticmethod
    def _text(widget: Static, value: str) -> None:
        if str(widget.renderable) != value:
            widget.update(value)

    def _populate_profiles(self) -> None:
        document = self._profiles()
        if document is None:
            return
        options = tuple((p.name, p.profile_id) for p in document.profiles)
        if options == self._profile_options:
            return
        self._profile_options = options
        for arm in self._arms:
            self._populate_arm(arm)

    def _populate_arm(self, arm: str, *, captured: bool = False) -> None:
        select = self._arms[arm]
        value = "draft" if captured else select.selection
        options = list(self._profile_options or ())
        if arm in self._captured:
            options.insert(
                0,
                (
                    f"Captured draft · {_tuning_text(self._captured[arm].tuning)}",
                    "draft",
                ),
            )
        with select.prevent(Select.Changed):
            select.set_options([(Text(label), key) for label, key in options])
            if value is not None and any(key == value for _, key in options):
                select.value = value

    def _request(self) -> tuple[ComparisonRequest, ComparisonSource]:
        if not comparison_host_supported():
            raise ValueError("Comparison requires a macOS arm64 host.")
        source = self._selection()
        if not runtime_supports_comparison(source.runtime):
            raise ValueError(
                "Select the reviewed b13144 install and check its executable."
            )
        document = self._profiles()
        if document is None:
            raise ValueError("Wait for the launch profiles to finish loading.")
        profiles = {p.profile_id: p for p in document.profiles}
        arms = []
        for arm, select in self._arms.items():
            selected = select.selection
            if selected == "draft":
                current = self._captured.get(arm)
            else:
                profile = profiles.get(selected)
                current = (
                    CapturedProfile(profile.tuning, profile.profile_id)
                    if profile
                    else None
                )
            if current is None:
                raise ValueError(
                    f"Choose a saved profile or capture a draft for {arm.upper()}."
                )
            arms.append(current)
        request = ComparisonRequest(source.runtime.ref, source.model_ref, *arms)
        validate_comparison(request)
        return request, source

    def refresh_state(self) -> None:
        """Refresh only the visible panel from mounted state, with no disk I/O."""
        if not self.panel_open:
            return
        self._populate_profiles()
        active = server_is_active(self.app, "llamacpp")
        busy = self._submission is not None
        available = False
        if busy:
            availability = ""
        elif active:
            availability = "Stop the active llama.cpp run before comparing."
        else:
            try:
                self._request()
            except (ComparisonError, ValueError) as exc:
                availability = str(exc)
            else:
                availability = "Both profiles are ready to review."
                available = True
        self._text(self._availability, availability)
        self._text(self._status, self._notice)
        self._start.disabled = not available
        self._cancel.disabled = not busy or self._cancelling
        for arm in self._arms:
            self._arms[arm].disabled = busy
            self._capture[arm].disabled = busy
        if self._history_pending and not self._history_busy and not busy:
            self._history_pending = False
            self._history_busy = True
            self.run_worker(self._history_action(), group="llamacpp-comparison-history")
        self._history_select.disabled = (
            self._history_busy or busy or not self._history.results
        )
        self._reload.disabled = self._history_busy or busy
        self._delete.disabled = (
            self._history_busy or busy or self._history_select.selection is None
        )

    @on(Collapsible.Toggled)
    def _toggled(self, event: Collapsible.Toggled) -> None:
        if event.collapsible is self:
            self.refresh_state()

    @on(Select.Changed)
    def _selected(self, event: Select.Changed) -> None:
        if event.select is self._history_select:
            event.stop()
            self._show_result()
        elif event.select in self._arms.values():
            event.stop()
            self.refresh_state()

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        action = event.button
        if not self.panel_open or action.disabled:
            return
        if action is self._cancel:
            event.stop()
            self._cancel_run()
        elif action is self._start:
            event.stop()
            self._review()
        elif action is self._reload:
            event.stop()
            self._history_pending = True
        elif action is self._delete:
            event.stop()
            self._review_delete()
        else:
            for arm, control in self._capture.items():
                if action is control:
                    event.stop()
                    self._capture_draft(arm)
                    break
        self.refresh_state()

    def _capture_draft(self, arm: str) -> None:
        try:
            self._captured[arm] = CapturedProfile(self._tuning())
        except (ComparisonError, ValueError):
            self._notice = f"Correct the launch tuning before capturing {arm.upper()}."
            return
        self._populate_arm(arm, captured=True)
        self._notice = f"Captured the current tuning for {arm.upper()}."

    def _confirm(
        self, title: str, message: str, label: str, accept: Callable[[], None]
    ) -> None:
        if self._confirmation in self.app.screen_stack:
            return
        dialog = ConfirmationDialog(title=title, message=message, confirm_label=label)
        self._confirmation = dialog
        self._confirmation_suspend = True

        def confirmed(answer: bool | None) -> None:
            if self._confirmation is dialog:
                self._confirmation = None
                self._confirmation_suspend = False
                if answer is True and self.panel_open:
                    accept()

        self.app.push_screen(dialog, confirmed)

    def _review(self) -> None:
        try:
            request, source = self._request()
        except (ComparisonError, ValueError) as exc:
            self._notice = str(exc)
            return
        a, b = request.a.tuning, request.b.tuning
        differences = "\n".join(
            f"{label} · A {getattr(a, field)} / B {getattr(b, field)}"
            for field, label in _FIELDS
            if getattr(a, field) != getattr(b, field)
        )
        ref = source.model_ref
        message = (
            f"Shared GGUF · {source.model_label}\n"
            f"{ref.artifact_id} · {ref.revision} · {ref.variant}\n"
            f"Shared runtime · {source.runtime.build} · {source.runtime.ref.runtime_id[:8]}\n\n"
            f"Profile differences\n{differences}\n\n"
            f"A · {_tuning_text(a)}\nB · {_tuning_text(b)}\n"
            f"{_COMMON_SETTINGS}\n\n"
            f"{len(SAMPLE_ORDER)} fresh launches in order AB / BA / BA / AB. "
            "Each launch warms up once and measures one identical fixed request "
            "with 64 generated tokens and zero prompt reuse. "
            f"Allow up to {RUN_TIMEOUT_SECONDS // 60} minutes. "
            "Completed results stay on this device."
        )
        self._confirm(
            "Run this profile comparison?",
            message,
            "Run comparison",
            lambda: self._begin(request),
        )

    def _begin(self, request: ComparisonRequest) -> None:
        try:
            current, _ = self._request()
        except (ComparisonError, ValueError):
            current = None
        if current != request:
            self._notice = "The comparison selection changed. Review it again."
            self.refresh_state()
            return
        app = self.app
        claim = reserve_server_launch(app, "llamacpp", purpose="comparison")
        if claim is None:
            self._notice = "Another llama.cpp run is active."
            self.refresh_state()
            return
        submission = ComparisonSubmission()
        self._submission = submission
        self._cancelling = False
        with self._history_select.prevent(Select.Changed):
            self._history_select.clear()
        self._show_result()
        self._notice = "Verifying the shared runtime and model…"
        run = self._run(claim, submission, request, self._view_revision)
        try:
            app.run_worker(run, group="llamacpp-profile-comparison")
        except RuntimeError:
            run.close()
            release_server_claim(app, "llamacpp", claim)
            self._submission = None
            self._notice = "Comparison could not start. Measurements unavailable."
        sync_current_llm_destination(app, "llamacpp")
        self.refresh_state()
        if self._submission is submission:
            self._cancel.focus()

    def _cancel_run(self) -> None:
        if self._submission is not None and self._submission.cancel():
            self._cancelling = True
            self._notice = "Cancelling comparison. Waiting for its process to stop…"

    async def _run(
        self,
        claim: ServerLaunchClaim,
        submission: ComparisonSubmission,
        request: ComparisonRequest,
        view_revision: int,
    ) -> None:
        app = self.app
        owner = None

        def progress(step: ComparisonProgress) -> None:
            if view_revision == self._view_revision and not self._cancelling:
                self._notice = (
                    f"Sample {step.index} of {len(SAMPLE_ORDER)} · {step.arm}\n"
                    f"{_PHASES[step.phase]}…"
                )
                if self.panel_open:
                    self._text(self._status, self._notice)

        try:
            root = await asyncio.to_thread(lambda: self._repository.root)
            submission.check()
            if claim.cancel_event.is_set():
                raise ComparisonError("cancelled")
            owner = ComparisonOwner(
                app, claim, self._runtimes, self._service, root=root
            )
            outcome = await run_comparison(
                request,
                owner,
                submission,
                progress=progress,
                publish=ComparisonRepository(root).publish,
            )
            if view_revision == self._view_revision:
                if outcome.result is None:
                    self._notice = f"{outcome.reason or 'Comparison failed.'} Measurements unavailable."
                    if outcome.code == "cleanup_pending":
                        self._notice += (
                            " Use Stop in the llama.cpp pane to retry cleanup."
                        )
                else:
                    self._notice = "Comparison completed. Result saved on this device."
                    self._preferred_result = outcome.result.result_id
                    self._history_pending = True
        except (OSError, RecoveryRequired, ComparisonError) as exc:
            if view_revision == self._view_revision:
                reason = (
                    str(exc)
                    if isinstance(exc, ComparisonError)
                    else "Private comparison storage is unavailable."
                )
                self._notice = f"{reason} Measurements unavailable."
        finally:
            if owner is None:
                release_server_claim(app, "llamacpp", claim)
            else:
                owner.release_unstarted()
            self._submission = None
            self._cancelling = False
            sync_current_llm_destination(app, "llamacpp")
            self.refresh_state()

    def _show_result(self) -> None:
        selection = self._history_select.selection
        result = next(
            (row for row in self._history.results if row.result_id == selection), None
        )
        self._text(self._result, "" if result is None else _result_text(result))
        self._delete.disabled = (
            result is None or self._history_busy or self._submission is not None
        )

    def _review_delete(self) -> None:
        selected = self._history_select.selection
        revision = self._history.revision
        if selected is None or self._history_busy or self._submission is not None:
            return

        def delete() -> None:
            if (
                self._history_busy
                or self._submission is not None
                or self._history_select.selection != selected
                or self._history.revision != revision
            ):
                return
            self._history_busy = True
            self.run_worker(
                self._history_action(delete_id=selected, expected_revision=revision),
                group="llamacpp-comparison-history",
            )
            self.refresh_state()

        self._confirm(
            "Delete this comparison?",
            "This permanently removes the selected result from this device.",
            "Delete result",
            delete,
        )

    async def _history_action(
        self, *, delete_id: str | None = None, expected_revision: int = 0
    ) -> None:
        revision = self._view_revision
        try:
            if delete_id is None:
                history = await asyncio.to_thread(self._repository.list)
            else:
                history = await asyncio.to_thread(
                    self._repository.delete,
                    delete_id,
                    expected_revision=expected_revision,
                )
        except ComparisonStoreError as exc:
            notice = str(exc)
            history = ComparisonCatalog()
        else:
            notice = "Result deleted." if delete_id else ""
            if not history.results:
                notice = notice or "No saved comparisons."
        finally:
            self._history_busy = False
        if revision == self._view_revision and self.is_attached:
            self._history = history
            options = [
                (
                    f"{row.started_at:%Y-%m-%d %H:%M:%S} UTC · {row.result_id[:8]}",
                    row.result_id,
                )
                for row in history.results
            ]
            available = {key for _, key in options}
            selection = self._history_select.selection
            if self._preferred_result in available:
                selection = self._preferred_result
                self._preferred_result = None
            with self._history_select.prevent(Select.Changed):
                self._history_select.set_options(options)
                if selection is not None and selection in available:
                    self._history_select.value = selection
            self._text(self._history_status, notice)
            self._show_result()
        self.refresh_state()
