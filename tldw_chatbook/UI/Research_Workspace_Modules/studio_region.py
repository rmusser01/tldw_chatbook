"""Workspace-scoped Studio generation, history, and recovery controls."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from uuid import uuid4

from loguru import logger
from textual import on
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.events import DescendantFocus
from textual.message import Message
from textual.widgets import Button, Input, Select, Static

from ...app_services import read_research_scope
from ...Research_Workspace.action_registry import (
    ResearchActionContext,
    ResearchActionProbes,
    project_research_actions,
)
from ...Research_Workspace.contracts import CapabilityUnavailableError, WorkspaceDataSource
from ...Research_Workspace.egress_consent import ResearchEgressConsentService
from ...Research_Workspace.layout_state import ResearchPanePreferences
from ...Research_Workspace.overlay_store import OverlayConflictError
from ...Research_Workspace.studio_generation import StudioRetryUnavailable
from ...Research_Workspace.studio_provenance import (
    current_source_versions,
    sources_changed,
)
from ...Research_Workspace.studio_mapping import (
    SERVER_NATIVE_OWNERS,
    STUDIO_OUTPUT_MAPPINGS,
    project_studio_availability,
)
from ...Research_Workspace.studio_models import (
    PRIMARY_RESEARCH_OUTPUT_KINDS,
    ResearchOutputKind,
    ResearchStudioRequest,
    StudioOwnerKind,
)
from ...Research_Workspace.studio_service import ResearchStudioService
from ...Widgets.confirmation_dialog import ConfirmationDialog
from .chat_region import ResearchChatRegion
from .more_outputs_dialog import ResearchMoreOutputs
from .quick_notes_section import ResearchQuickNotesSection
from .saved_outputs_section import ResearchSavedOutputsSection
from .studio_dialogs import ResearchStudioActions, ResearchStudioOptions
from .studio_output_history import ResearchStudioHistory, StudioHistoryRow, history_key
from .studio_output_card import ResearchStudioOutputCard, output_label


# A port without a Studio service keeps nothing.
_NO_OPERATIONS = ResearchStudioService(None, None)


class ResearchStudioRegion(VerticalScroll):
    """Keep one in-flight operation and a bounded page of canonical references."""

    can_focus = True

    class OwnerAction(Message):
        def __init__(self, action: str, row: StudioHistoryRow) -> None:
            super().__init__()
            self.action = action
            self.row = row

    class LaunchResearch(Message):
        def __init__(self, row: StudioHistoryRow | None = None) -> None:
            super().__init__()
            self.row = row

    def __init__(self, *, controller=None, overlay_store=None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.controller = controller
        self.overlay_store = overlay_store
        self.ref = None
        self._availability = {}
        self._action_probes = None
        self._probe_capture = None
        self._probed_fields = None
        self._capabilities = {}
        self._offset = 0
        self._refresh_revision = 0
        self._cancel = None
        self._retry = None
        self._last_saved = None
        self._dialog_open = False
        self._deep_research_available = False

    def compose(self) -> ComposeResult:
        yield Static(
            "Studio", id="research-studio-heading", classes="research-pane-title"
        )
        yield Button("Quick Notes", id="research-studio-quick-notes", compact=True)
        yield Button(
            "Deep Research",
            id="research-studio-deep-research",
            compact=True,
            disabled=True,
        )
        yield Input(placeholder="Provider", id="research-studio-provider")
        yield Input(placeholder="Model", id="research-studio-model")
        yield Button(
            "Check processing route",
            id="research-studio-check-route",
            compact=True,
            disabled=True,
        )
        yield Static("Select a workspace.", id="research-studio-route", markup=False)
        yield Static("", id="research-studio-status", markup=False)
        yield Button(
            "Stop generation", id="research-studio-stop", compact=True, disabled=True
        )
        yield Button(
            "Retry output", id="research-studio-retry", compact=True, disabled=True
        )
        yield Button(
            "Reopen saved output",
            id="research-studio-reopen-last",
            compact=True,
            disabled=True,
        )
        for kind in PRIMARY_RESEARCH_OUTPUT_KINDS:
            yield ResearchStudioOutputCard(kind)
        yield Button(
            "More outputs…",
            id="research-studio-more-outputs",
            compact=True,
            disabled=True,
        )
        yield ResearchStudioHistory()
        yield ResearchSavedOutputsSection()
        yield ResearchQuickNotesSection(id="research-quick-notes-section")

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        """Keep keyboard-selected Studio actions inside the scrolled viewport."""

        event.widget.scroll_visible(animate=False, immediate=True, force=True)

    @property
    def history(self) -> ResearchStudioHistory:
        return self.query_one(ResearchStudioHistory)

    @property
    def is_busy(self) -> bool:
        return self._cancel is not None

    def allow_leave(self) -> bool:
        if self.is_busy:
            self._status(
                "Stop the active Studio generation before leaving this workspace."
            )
            self.notify(
                "Stop the active Studio generation before leaving this workspace.",
                severity="warning",
            )
            return False
        return True

    def set_workspace(self, ref) -> None:
        if ref == self.ref:
            return
        self.ref = ref
        self._availability = {}
        self._action_probes = self._probe_capture = self._probed_fields = None
        self._capabilities = {}
        self._deep_research_available = False
        self._retry = self._last_saved = None
        self._offset = 0
        self.history.sync_page(())
        for field in ("provider", "model"):
            self.query_one(f"#research-studio-{field}", Input).value = ""
        self._status(self._offer_retry(ref) if ref else "")
        self.query_one("#research-studio-route", Static).update(self._route_label(None))
        self._sync_controls()

    def _kept_operations(self, ref):
        """Return the Studio service, whose operations outlive this screen."""
        service = getattr(self._port(ref), "studio", None) if self.controller else None
        return service or _NO_OPERATIONS

    def _offer_retry(self, ref, *, after=None) -> str:
        """Point Retry at the operation kept for this workspace and describe it.

        ``after`` is a request that just ended unsaved. It keeps Retry unless only
        an earlier operation still holds a result or a job.
        """
        operations = self._kept_operations(ref)
        kept = operations.pending(ref)
        if after is not None:
            own = operations.attempt(after)
            if (own and own.resumable) or not (kept and kept.resumable):
                return ""
        self._retry = (
            (kept.request, kept.replace_output, kept.supersedes) if kept else None
        )
        if kept is None:
            return ""
        label = output_label(kept.request.output_kind)
        return (
            f"{label} was not saved. Retry continues it. "
            "It is kept until you close the app."
            if kept.resumable
            else f"{label} was not finished. Retry sends it to the provider again."
        )

    def _status(self, text: str) -> None:
        self.query_one("#research-studio-status", Static).update(text)

    def _sync_controls(self) -> None:
        for card in self.query(ResearchStudioOutputCard):
            card.sync_availability(
                self._availability.get(card.kind),
                busy=self.is_busy or self._dialog_open,
            )
        request = self._retry[0] if self._retry else None
        self.query_one("#research-studio-stop", Button).label = (
            "Stop waiting" if request and request.output_kind is ResearchOutputKind.AUDIO_SUMMARY
            and request.workspace.data_source.value == "server" else "Stop"
        )
        for key, enabled in (
            (
                "deep-research",
                self._deep_research_available
                and not self.is_busy
                and not self._dialog_open,
            ),
            ("check-route", self.ref is not None and not self.is_busy),
            (
                "more-outputs",
                self.ref is not None and not self.is_busy and not self._dialog_open,
            ),
            ("stop", self.is_busy and not self._cancel.is_set()),
            (
                "retry",
                self._retry is not None and not self.is_busy and not self._dialog_open,
            ),
            ("reopen-last", self._last_saved is not None and not self.is_busy),
        ):
            self.query_one(f"#research-studio-{key}", Button).disabled = not enabled

    def _port(self, ref):
        return self.controller.port_for_data_source(ref.data_source)

    def forget_output(self, output) -> None:
        if self._last_saved and history_key(self._last_saved.output) == history_key(
            output
        ):
            self._last_saved = None
            self._sync_controls()

    @on(Button.Pressed, "#research-studio-quick-notes")
    def jump_to_quick_notes(self) -> None:
        section = self.query_one(ResearchQuickNotesSection)
        section.scroll_visible(animate=False, top=True, immediate=True, force=True)
        title = section.query_one("#research-quick-note-title", Input)
        if not title.disabled:
            title.focus()

    def _route_fields(self) -> tuple[str, str]:
        provider = self.query_one("#research-studio-provider", Input).value.strip()
        model = self.query_one("#research-studio-model", Input).value.strip()
        return provider, model

    @on(Input.Changed, "#research-studio-provider")
    @on(Input.Changed, "#research-studio-model")
    def invalidate_processing_route(self) -> None:
        if self._probed_fields is None or self._probed_fields == self._route_fields():
            return
        self._availability = {}
        self._action_probes = self._probe_capture = self._probed_fields = None
        self.query_one("#research-studio-route", Static).update(self._route_label(None))
        self._sync_controls()

    @staticmethod
    def _route_label(route) -> str:
        if route is None:
            return "Choose a provider and model to check the processing route."
        method = route.endpoint_class.replace("_", " ") or route.processor
        return f"{method} · {route.provider or 'server default'} / {route.model}"

    def _current(self, capture) -> bool:
        return (
            self.is_mounted
            and self.ref == capture.ref
            and self.controller.is_current_request(capture)
        )

    def _showing(self, ref) -> bool:
        """Whether this workspace is still on screen, however often it was reapplied."""
        return (
            self.is_mounted and self.ref == ref and self.controller.selected_ref == ref
        )

    async def _changed_outputs(self, port, ref, outputs, selected) -> set:
        """Find outputs whose sources have a new version. Flag none when unknown."""
        try:
            current = await current_source_versions(port, ref, outputs, selected)
        except Exception as exc:
            logger.debug("Studio source versions unavailable ({})", type(exc).__name__)
            return set()
        return {row for row in outputs if sources_changed(row, current)}

    def refresh_studio(self, *, preferred="") -> None:
        if self.ref is None or self.controller.selected_ref != self.ref:
            return
        self.run_worker(
            self._refresh(preferred=preferred),
            group="research-studio-view",
            exclusive=True,
            exit_on_error=False,
        )

    async def _refresh(self, *, preferred="") -> None:
        capture = self.controller.capture_request()
        fields = self._route_fields()
        port = self._port(capture.ref)
        self._refresh_revision += 1
        revision = self._refresh_revision
        if port is None or not hasattr(port, "capture_chat_sources"):
            return
        route_label = self.query_one("#research-studio-route", Static)
        history = self.history
        history_detail = history.query_one("#research-studio-history-detail", Static)
        capabilities = {}
        sources, route = None, None
        try:
            if (
                studio_capabilities := getattr(port, "studio_capabilities", None)
            ) is not None:
                capabilities = await studio_capabilities(capture.ref)
            sources = await port.capture_chat_sources(capture.ref)
            route = await port.resolve_chat_route(capture.ref, *fields)
        except Exception as exc:
            # History must still load when sources cannot be read.
            if self._current(capture):
                logger.debug(
                    "Research Studio readiness failed (error_type={})",
                    type(exc).__name__,
                )
        if route is not None and (native_probe := getattr(port, "native_studio_capabilities", None)):
            try:
                capabilities.update(await native_probe(capture.ref, route, sources or ()))
            except Exception as exc:
                logger.debug("Studio native capability unavailable ({})", type(exc).__name__)
        research_available = (
            self.overlay_store is not None
            and read_research_scope(self.app) is not None
            and any(source.ready_modes for source in sources or ())
        )
        if research_available and capture.ref.data_source.value == "server":
            try:
                research_available = await port.deep_research_available(capture.ref)
            except Exception as exc:
                logger.debug(
                    "Workspace Research capability unavailable ({})", type(exc).__name__
                )
                research_available = False
        if (
            not self._current(capture)
            or revision != self._refresh_revision
            or fields != self._route_fields()
        ):
            return
        self._deep_research_available = research_available
        self._capabilities = capabilities
        self._availability = project_studio_availability(
            capture.ref, sources or (), route, capabilities
        )
        capability_revision = capture.capability_revision
        if not capability_revision:
            owner_revisions = {
                capability.capability_revision
                for capability in capabilities.values()
                if capability.capability_revision
            }
            if len(owner_revisions) == 1:
                capability_revision = owner_revisions.pop()
        context = ResearchActionContext(
            capture.ref, capability_revision, route, sources or ()
        )
        self._action_probes = ResearchActionProbes(context, capabilities)
        self._probe_capture = capture
        self._probed_fields = fields
        route_label.update(self._route_label(route))
        self._sync_controls()
        if not hasattr(port, "list_outputs"):
            return
        try:
            list_records = getattr(port, "list_output_records", None)
            if callable(list_records):
                page, records = await list_records(capture.ref, offset=self._offset)
            else:
                page, records = (
                    await port.list_outputs(capture.ref, offset=self._offset),
                    None,
                )
            changed = (
                await self._changed_outputs(port, capture.ref, page.items, sources)
                if sources is not None
                else set()
            )
            rows = []
            for output in page.items:
                if output.workspace != capture.ref:
                    raise ValueError("Output history belongs to a different workspace")
                record = (
                    records[output]
                    if records is not None
                    else await port.resolve_output(output)
                )
                rows.append(StudioHistoryRow(output, record, output in changed))
            if self._current(capture) and self._refresh_revision == revision:
                history.sync_page(
                    rows,
                    preferred=preferred,
                    offset=self._offset,
                    has_more=page.has_more,
                    incomplete=callable(list_records) and page.total is None,
                )
        except Exception as exc:
            if self._current(capture) and self._refresh_revision == revision:
                logger.debug(
                    "Research Studio history failed (error_type={})", type(exc).__name__
                )
                history.sync_page(())
                history_detail.update(
                    "Output history is unavailable. Check the selected owner and retry."
                )

    @on(Button.Pressed, "#research-studio-check-route")
    def check_route(self) -> None:
        self.refresh_studio()

    @on(Button.Pressed, "#research-studio-deep-research")
    def launch_deep_research(self) -> None:
        if self._deep_research_available and not self.is_busy:
            self.post_message(self.LaunchResearch())

    def _read_action_probes(self, capture):
        if (
            self._probe_capture == capture
            and self._probed_fields == self._route_fields()
        ):
            return self._action_probes
        return None

    @on(Button.Pressed, "#research-studio-more-outputs")
    def more_outputs(self) -> None:
        if self.ref is None or self.is_busy or self._dialog_open:
            return
        self._dialog_open = True
        self._sync_controls()
        self.run_worker(self._choose_extended_output(), exit_on_error=False)

    async def _choose_extended_output(self) -> None:
        capture = self.controller.capture_request()
        probes = self._read_action_probes(capture)
        context = (
            probes.context
            if probes
            else ResearchActionContext(
                capture.ref, capture.capability_revision, None, ()
            )
        )
        try:
            kind = await self.app.push_screen_wait(
                ResearchMoreOutputs(
                    capture.ref, project_research_actions(context, probes)
                )
            )
        finally:
            self._dialog_open = False
            if self.is_mounted:
                self._sync_controls()
        if (
            kind is not None
            and self._current(capture)
            and probes == self._read_action_probes(capture)
        ):
            self._configure(kind)

    @on(Button.Pressed, ".research-studio-create")
    def create(self, event: Button.Pressed) -> None:
        self._configure(event.button.parent.kind)

    def _configure(
        self, kind, *, replace_output=None, supersedes=None, title=""
    ) -> None:
        if self.is_busy or self._dialog_open or not self._can_generate(kind):
            return
        self._dialog_open = True
        self._sync_controls()
        self.run_worker(
            self._configure_and_generate(
                kind,
                replace_output=replace_output,
                supersedes=supersedes,
                title=title,
            ),
            group="research-studio-generation",
            exit_on_error=False,
        )

    def _can_generate(self, kind) -> bool:
        if kind in PRIMARY_RESEARCH_OUTPUT_KINDS:
            status = self._availability.get(kind)
            return bool(status and status.available)
        probes = self._read_action_probes(self.controller.capture_request())
        return (
            probes is not None
            and project_research_actions(probes.context, probes)[kind.value].available
        )

    async def _configure_and_generate(
        self, kind, *, replace_output, supersedes, title
    ) -> None:
        capture = None
        try:
            capture = self.controller.capture_request()
            port = self._port(capture.ref)
            sources = await port.capture_chat_sources(capture.ref)
            route = await port.resolve_chat_route(capture.ref, *self._route_fields())
            if not self._current(capture):
                return
            if kind not in PRIMARY_RESEARCH_OUTPUT_KINDS:
                probes = self._read_action_probes(capture)
                if probes is None or (route, sources) != (
                    probes.context.processing_route,
                    probes.context.source_snapshot,
                ):
                    raise ValueError(
                        "Studio sources or processing changed. Check the route and reopen More outputs."
                    )
            mapping = STUDIO_OUTPUT_MAPPINGS[capture.ref.data_source, kind]
            action = (
                "Replace output"
                if replace_output
                else "Generate new version"
                if supersedes
                else "Generate"
            )
            styles = (
                await port.studio_slide_styles(capture.ref)
                if kind is ResearchOutputKind.SLIDES
                else ()
            )
            speech_choices = (
                await port.studio_speech_choices(capture.ref)
                if kind is ResearchOutputKind.AUDIO_SUMMARY
                else ()
            )
            if kind is ResearchOutputKind.AUDIO_SUMMARY and not speech_choices:
                raise ValueError("The selected authority has no available speech voice. Refresh its provider catalog.")
            if not self._current(capture):
                return
            preview_owner = getattr(port, "preview_studio_voice", None) if speech_choices else None
            previous = replace_output or supersedes

            async def preview_voice(choice, speed):
                if not self._current(capture):
                    raise ValueError("The workspace changed. Reopen Audio Summary options.")
                sample = await preview_owner(capture.ref, choice, speed)
                if not self._current(capture):
                    raise ValueError("The workspace changed. Reopen Audio Summary options.")
                return sample

            options = await self.app.push_screen_wait(
                ResearchStudioOptions(
                    kind,
                    mapping.owner_label,
                    self._route_label(route),
                    len(sources),
                    action=action,
                    slide_styles=styles,
                    speech_choices=speech_choices,
                    speech_preview=preview_voice if callable(preview_owner) else None,
                    title=" ".join(title.split())[:120],
                    initial=self._kept_operations(capture.ref).options_for(previous)
                    if previous
                    else None,
                    local=capture.ref.data_source is WorkspaceDataSource.LOCAL,
                )
            )
            if (
                options is None
                or not self._current(capture)
                or not self._can_generate(kind)
            ):
                return
            request = ResearchStudioRequest(
                uuid4().hex,
                capture.ref,
                kind,
                sources,
                options,
                route,
                capture.context_revision,
            )
            if not await self._approve_route(request) or not self._current(capture):
                return
            self._retry = (request, replace_output, supersedes)
            await self._generate(request, replace_output, supersedes)
        except Exception as exc:
            if self.is_mounted and (capture is None or self._current(capture)):
                self._show_error(exc)
        finally:
            self._dialog_open = False
            if self.is_mounted:
                self._sync_controls()

    async def _approve_route(self, request) -> bool:
        store = self.overlay_store
        consent = ResearchEgressConsentService()
        previous = (
            await asyncio.to_thread(store.load, request.workspace) if store else None
        )
        preflight = consent.preflight(
            request, previous.chat_egress_consents if previous else ()
        )
        if preflight is None:
            return True
        if store is None:
            raise ValueError("Device storage is required to approve remote processing.")
        confirm = ConfirmationDialog(
            title="Send Local source evidence?",
            message=f"Send {preflight.source_body_mode} from {preflight.source_count} selected sources to {preflight.provider} on the {preflight.endpoint_class.replace('_', ' ')}. Redaction policy is {preflight.redaction_policy}.",
            confirm_label="Continue",
            cancel_label="Cancel",
        )
        if await self.app.push_screen_wait(confirm) is not True:
            return False

        def save():
            for _ in range(3):
                current = store.load(request.workspace)
                try:
                    return store.save(
                        request.workspace,
                        current.preferences if current else ResearchPanePreferences(),
                        expected_revision=current.revision if current else 0,
                        chat_egress_consents=consent.approve(
                            preflight, current.chat_egress_consents if current else ()
                        ),
                    )
                except OverlayConflictError:
                    continue
            raise ValueError(
                "The route approval changed in another session. Retry after refreshing."
            )

        saved = await asyncio.to_thread(save)
        self.post_message(ResearchChatRegion.OverlayUpdated(saved))
        return True

    async def _generate(self, request, replace_output, supersedes) -> None:
        ref = request.workspace
        self._cancel = asyncio.Event()
        self._sync_controls()
        label = output_label(request.output_kind)
        route = self._route_label(request.processing_route)
        self._status(f"Generating {label} · {route}")
        try:
            port = self._port(ref)
            output = await port.generate_output(
                request,
                lambda _chunk: None,
                self._cancel,
                replace_output=replace_output,
                supersedes=supersedes,
            )
            if not self._showing(ref):
                return
            if output.status == "complete":
                record = await port.resolve_output(output)
                changed = await self._changed_outputs(port, ref, (output,), ())
                if not self._showing(ref):
                    return
                if not record:
                    raise ValueError(
                        "The canonical owner could not reopen the saved result."
                    )
                row = StudioHistoryRow(output, record, bool(changed))
                self._last_saved = row
                self._offset = 0
                owner = STUDIO_OUTPUT_MAPPINGS[
                    ref.data_source, request.output_kind
                ].owner_label
                attempt = self._kept_operations(ref).attempt(request)
                notes = [f"Saved to {owner}"]
                if attempt and attempt.target_changed:
                    notes[0] += (
                        " as a new output, because the original was edited or deleted"
                    )
                if row.evidence:
                    notes.append(
                        f"Excerpts from {len(output.source_snapshot)} of "
                        f"{len(request.source_snapshot)} selected sources"
                    )
                if attempt and attempt.truncated:
                    notes.append(
                        "Cut off at the Max output tokens limit. Raise it and generate again"
                    )
                if changed:
                    notes.append("Sources changed since generation")
                saved = " · ".join((*notes, route))
                # An earlier output of this workspace may still wait to be saved.
                earlier = self._offer_retry(ref)
                self._status(f"{saved}. {earlier}" if earlier else saved)
                self.refresh_studio(preferred=history_key(output))
            else:
                earlier = self._offer_retry(ref, after=request)
                self._status(
                    "Stopped waiting for Server Speech. "
                    + (earlier or "Retry reconnects to the same job if queued.")
                    if request.output_kind is ResearchOutputKind.AUDIO_SUMMARY
                    and ref.data_source.value == "server"
                    else f"{label} generation stopped. "
                    + (earlier or "Retry is available.")
                )
        except Exception as exc:
            if self._showing(ref):
                self._show_error(exc, request)
        finally:
            self._cancel = None
            if self.is_mounted:
                self._sync_controls()

    def _show_error(self, exc, request=None) -> None:
        logger.warning(
            "Research Studio action failed (error_type={})", type(exc).__name__
        )
        if isinstance(exc, CapabilityUnavailableError):
            text = (
                f"{exc.capability.user_message} {exc.capability.recovery_action}".strip()
            )
        elif isinstance(exc, ValueError):
            text = str(exc)
        else:
            text = "Studio could not complete the action. Check the selected owner and retry."
        earlier = ""
        if isinstance(exc, StudioRetryUnavailable):
            earlier = self._offer_retry(self.ref)
        elif request is not None:
            earlier = self._offer_retry(self.ref, after=request)
        self._status(f"{text.rstrip('.')}. {earlier}" if earlier else text)

    @on(Button.Pressed, "#research-studio-stop")
    def stop(self) -> None:
        if self._cancel:
            self._cancel.set()
            self._status("Stopping generation…")
            self._sync_controls()

    @on(Button.Pressed, "#research-studio-retry")
    def retry(self) -> None:
        if self._retry is None or self.is_busy or self._dialog_open:
            return
        capture = self.controller.capture_request()
        request, target, previous = self._retry
        # The request keeps its own source versions, and the generator checks them.
        if request.workspace != capture.ref:
            self._retry = None
            self._sync_controls()
            self._status("The workspace changed. Start a new generation.")
            return
        self._dialog_open = True
        self._sync_controls()
        self.run_worker(
            self._retry_generation(request, target, previous),
            group="research-studio-generation",
            exit_on_error=False,
        )

    async def _retry_generation(self, request, target, previous) -> None:
        try:
            await self._generate(request, target, previous)
        finally:
            self._dialog_open = False
            if self.is_mounted:
                self._sync_controls()

    @on(Select.Changed, "#research-studio-history")
    def selected_history(self) -> None:
        self.history.sync_selection()

    @on(Button.Pressed, "#research-studio-previous")
    @on(Button.Pressed, "#research-studio-next")
    def page_history(self, event: Button.Pressed) -> None:
        self._offset = max(
            0, self._offset + (20 if event.button.id.endswith("-next") else -20)
        )
        self.refresh_studio()

    @on(Button.Pressed, "#research-studio-output-actions")
    @on(Button.Pressed, "#research-studio-reopen-last")
    def open_actions(self, event: Button.Pressed) -> None:
        row = (
            self._last_saved
            if event.button.id.endswith("-last")
            else self.history.current
        )
        if row and not self.is_busy and not self._dialog_open:
            self._dialog_open = True
            self._sync_controls()
            self.run_worker(
                self._show_actions(row, reopen=event.button.id.endswith("-last")),
                group="research-studio-actions",
                exit_on_error=False,
            )

    async def _show_actions(self, row: StudioHistoryRow, *, reopen=False) -> None:
        try:
            action = await self._select_action(row, reopen=reopen)
        finally:
            self._dialog_open = False
            if self.is_mounted:
                self._sync_controls()
        if action is None:
            return
        key, row = action
        output = row.output
        if key == "replace":
            self._configure(output.output_kind, replace_output=output, title=row.title)
        elif key == "new-version":
            self._configure(output.output_kind, supersedes=output, title=row.title)
        elif key == "deep-research":
            self.post_message(self.LaunchResearch(row))
        else:
            self.post_message(self.OwnerAction(key, row))

    async def open_output_reference(self, output, *, reopen: bool = False) -> None:
        """Open the exact owner from a workspace search result or Deep Research return."""
        if output.workspace == self.ref and not self.is_busy and not self._dialog_open:
            self._dialog_open = True
            self._sync_controls()
            await self._show_actions(StudioHistoryRow(output, None, False), reopen=reopen)

    async def _select_action(self, row: StudioHistoryRow, *, reopen: bool):
        capture = self.controller.capture_request()
        output = row.output
        if capture.ref != output.workspace:
            return
        notes = self.query_one(ResearchQuickNotesSection)
        owner = STUDIO_OUTPUT_MAPPINGS[output.workspace.data_source, output.output_kind]
        try:
            record = await self._port(output.workspace).resolve_output(output)
        except Exception as exc:
            if self.is_mounted and (capture is None or self._current(capture)):
                self._show_error(exc)
            return
        if not self._current(capture):
            return
        version = record.get(owner.version_field) if record else None
        if type(version) is int and version != output.owner_version:
            # The dialog shows this record, so its actions apply to this version.
            output = replace(output, owner_version=version)
        row = StudioHistoryRow(output, record, row.sources_changed)
        if reopen and record and owner.reopen_destination != "research_workspace":
            return "reopen", row
        actions = {}
        if row.owner_state in {"changed", "unreadable"}:
            limits = (
                f"This item changed in {owner.owner_label} since generation. "
                "Open it there to view the current version."
                if row.owner_state == "changed"
                else f"{owner.owner_label} could not be read. The item may still exist."
            )
            if self._can_generate(output.output_kind):
                actions["new-version"] = "Regenerate as new version"
        elif record:
            if owner.reopen_destination != "research_workspace":
                actions["reopen"] = f"Open in {owner.reopen_destination.title()}"
            replace_capability = self._capabilities.get(owner.replace_capability)
            if row.content:
                actions["discuss"] = "Discuss in Grounded Chat"
                if self._deep_research_available and output.owner_kind in {
                    StudioOwnerKind.LOCAL_CHATBOOK,
                    StudioOwnerKind.SERVER_ARTIFACT,
                }:
                    actions["deep-research"] = "Launch Deep Research"
                if notes.can_save_note:
                    actions["note"] = "Save to a new Quick Note"
                if notes.can_append_note:
                    actions["append"] = "Append to Quick Note"
                if replace_capability and replace_capability.available:
                    actions["edit"] = "Edit output"
            if self._can_generate(output.output_kind):
                actions["new-version"] = "Regenerate as new version"
                if replace_capability and replace_capability.available:
                    actions["replace"] = "Regenerate and replace"
            delete_capability = self._capabilities.get(owner.delete_capability)
            if delete_capability and delete_capability.available and hasattr(
                self._port(output.workspace), "delete_output"
            ):
                actions["delete"] = "Delete output"
            if row.content and hasattr(self._port(output.workspace), "export_output"):
                if output.owner_kind is StudioOwnerKind.LOCAL_CHATBOOK:
                    actions["export"] = "Download as Markdown"
                elif replace_capability and replace_capability.available:
                    if record.get("review_state") == "accepted":
                        actions["export"] = "Export accepted Markdown"
                    elif record.get("review_state") in {"draft", "reviewing"}:
                        actions["accept"] = "Accept reviewed version"
            if output.owner_kind is StudioOwnerKind.SERVER_DATA_TABLE and hasattr(
                self._port(output.workspace), "export_output"
            ):
                actions.update({f"export-{fmt.lower()}": f"Download {fmt}" for fmt in ("CSV", "JSON", "XLSX")})
            if output.owner_kind is StudioOwnerKind.SERVER_SLIDES and hasattr(
                self._port(output.workspace), "export_output"
            ):
                actions.update({
                    "export-revealjs": "Download Reveal.js ZIP",
                    "export-markdown": "Download Markdown",
                    "export-json": "Download JSON",
                })
            if output.owner_kind in {StudioOwnerKind.SERVER_AUDIO, StudioOwnerKind.LOCAL_AUDIO} and hasattr(
                self._port(output.workspace), "export_output"
            ):
                actions["export-audio"] = f"Download {record['format'].upper()} audio"
            limits = (
                "Undo requires a restorable version from the owner."
                if "delete" in actions
                else f"Manage deletion in {owner.owner_label}."
            )
        else:
            limits = "The saved owner version is unavailable."
            update = self._capabilities.get("update_workspace_artifact")
            can_unlink = output.workspace.data_source is WorkspaceDataSource.LOCAL or (
                output.owner_kind in SERVER_NATIVE_OWNERS and update and update.available
            )
            if can_unlink and hasattr(self._port(output.workspace), "unlink_output"):
                actions["unlink"] = "Remove missing link"
        action = await self.app.push_screen_wait(
            ResearchStudioActions(row, actions, limits, owner.owner_label)
        )
        if action is None or not self._current(capture):
            return None
        return action, row
