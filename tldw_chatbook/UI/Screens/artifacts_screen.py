"""Artifacts destination shell for generated outputs and Chatbooks."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from html import escape as html_escape
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger
from rich.console import Group
from rich.markdown import Markdown
from tldw_chatbook.Utils.input_validation import escape_markup
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.events import Click
from textual.widgets import Button, Static
from textual.worker import Worker, WorkerState

from ...Chat.answer_citations import summarize_citation_artifact_metadata
from ...Constants import (
    TAB_WATCHLISTS_COLLECTIONS,
    WATCHLISTS_NAV_CONTEXT_BACKEND,
    WATCHLISTS_NAV_CONTEXT_BRIEFING_ID,
    WATCHLISTS_NAV_CONTEXT_SECTION,
)
from ...Subscriptions.briefing_audio import briefing_audio_dir
from ...Subscriptions.briefing_export import (
    BriefingExportError,
    briefing_markdown_document,
    default_briefing_filename,
)
from ...Subscriptions.briefing_keep import KeepRefused, keep_briefing
from ...Subscriptions.daily_reports_view import format_report_timestamp
from ...Subscriptions.briefing_service import (
    STATUS_COMPLETE,
    STATUS_EMPTY,
    STATUS_FAILED,
    STATUS_GENERATING,
)
from ...Subscriptions.html_text import strip_control_characters
from ...Third_Party.textual_fspicker import FileSave
from ..file_output_attempt import FileOutputSurface
from ...Utils.input_validation import sanitize_string, validate_text_input
from ...Utils.path_validation import validate_path, validate_path_simple
from ...Widgets.destination_workbench import DestinationModeStrip
from ..Navigation.base_app_screen import BaseAppScreen
from ..Navigation.main_navigation import NavigateToScreen
from ..Navigation.pending_handoff_store import (
    ARTIFACT_CHATBOOK_RECORD_PREFIX,
    HandoffChannel,
    HandoffClaim,
)
from .destination_recovery import DestinationRecoveryState

if TYPE_CHECKING:
    # Import-time cost matters: the share chain pulls the whole Web_Server
    # module set, and the UI-ready module census ratchets against exactly
    # that growth (ADR-097). Import share pieces lazily at call sites.
    from ...Web_Server.artifact_share import ShareStatus


logger = logger.bind(module="ArtifactsScreen")
CHATBOOK_SERVICE_ERROR_COPY = "Chatbook service unavailable; retry Artifacts later."
CHATBOOK_TARGET_MISSING_COPY = "The requested local Chatbook artifact no longer exists."
DANGEROUS_TEXT_PATTERNS = ("javascript:", "onclick=", "onerror=")
CHATBOOK_OUTCOME_SUCCESS = "success"
CHATBOOK_OUTCOME_EMPTY = "empty"
CHATBOOK_OUTCOME_MISSING = "missing"
CHATBOOK_OUTCOME_TRANSIENT = "transient"
#: How many Daily Report rows the Artifacts list paints (Qodo #6: the one
#: named constant driving the slice, the overflow check, and the "+ N more"
#: count -- previously three separate `5` literals that could drift).
REPORT_DISPLAY_LIMIT = 5
#: The Daily Report demo control's tooltip -- rendered both as the
#: empty-state "Create Your First Daily Report" CTA and, after a failed brief
#: (TASK-31801), as the "Run the Daily Report demo again" retry affordance
#: that the failure toast ("...then run the demo again") points users to --
#: is `Subscriptions.daily_report_demo.daily_report_demo_tooltip()`, the
#: same shared consequence copy the Library Reports consent block renders
#: (TASK-34000.23). It names the persisted provider · model, so
#: `compose_content` resolves it where the button is yielded, never at
#: import time (the former `DAILY_REPORT_DEMO_TOOLTIP` literal is gone).
ARTIFACTS_EMPTY_CHATBOOK_RECOVERY = DestinationRecoveryState(
    status_label="Select an artifact",
    unavailable_what="Console launch for Chatbook artifacts",
    why="no local Chatbook artifact exists",
    next_action="Create or import a Chatbook artifact before opening it in Console.",
    recovery_action="Artifacts",
    authority_owner="local Chatbook service",
    stable_selector="artifacts-console-unavailable",
    disabled_tooltip="Create or import a Chatbook artifact before opening it in Console.",
)
ARTIFACTS_CHATBOOK_SERVICE_UNAVAILABLE_RECOVERY = DestinationRecoveryState(
    status_label="Service unavailable",
    unavailable_what="Console launch for Chatbook artifacts",
    why="the local Chatbook service is unavailable",
    next_action="Retry Artifacts after the local Chatbook service is available.",
    recovery_action="Retry Artifacts",
    authority_owner="local Chatbook service",
    stable_selector="artifacts-console-unavailable",
    disabled_tooltip="Retry Artifacts after the local Chatbook service is available.",
)
ARTIFACTS_CHATBOOK_TARGET_MISSING_RECOVERY = DestinationRecoveryState(
    status_label="Artifact not found",
    unavailable_what="The requested local Chatbook artifact",
    why="the requested local Chatbook artifact no longer exists",
    next_action="Return to Console and choose an available Chatbook artifact.",
    recovery_action="Console",
    authority_owner="local Chatbook service",
    stable_selector="artifacts-chatbook-target-missing",
    disabled_tooltip=CHATBOOK_TARGET_MISSING_COPY,
)


class ArtifactsScreen(BaseAppScreen):
    """Generated outputs, portable bundles, reports, datasets, and Chatbooks."""

    # `enter` is hidden (ADR-299: advertised ⊆ bound): it opens the Dreams
    # story modal only when a dreams row is focused, and stays silent
    # otherwise. Focusable controls (Button/Input/Select/...) own Enter
    # before this screen-level binding is ever consulted.
    BINDINGS = [
        Binding("s", "share_artifacts", "Share"),
        Binding("enter", "open_dreams_story", show=False),
    ]

    def __init__(self, app_instance, **kwargs):
        super().__init__(app_instance, "artifacts", **kwargs)
        self._latest_chatbook_console_launch: dict[str, Any] | None = None
        self._chatbook_lookup_error: str | None = None
        self._chatbook_context_requested = False
        self._chatbook_missing_target = False
        self._chatbook_context_loaded = False
        self._active_chatbook_claim: HandoffClaim[str] | None = None
        self._chatbook_refresh_worker: Worker[Any] | None = None
        self._chatbook_refresh_generation = 0
        self._chatbook_unmounted = True
        self._daily_reports: list[dict[str, Any]] = []
        self._file_output = FileOutputSurface()
        self._daily_reports_generation = 0
        self._daily_reports_worker: Worker[Any] | None = None
        # Dreams Phase 1: the same refresh trio shape as _daily_reports,
        # holding the Artifacts list's Dreams rows (full `dream_stories`
        # rows shaped by Dreams.dreams_view.list_recent_dreams).
        self._dreams: list[dict[str, Any]] = []
        # Phase 2 Task 5: the Tracked group's rows (shaped by
        # Dreams.dreams_view.list_tracked_updates), read in the SAME worker
        # hop as _dreams -- one extra read, no new worker/trio, and the same
        # generation guard applies.
        self._dreams_tracked: list[dict[str, Any]] = []
        self._dreams_generation = 0
        self._dreams_worker: Worker[Any] | None = None
        # TASK-21514: the previewed Daily Report (a full `briefings` row via
        # `SubscriptionsDB.get_briefing`, with `watchlist_name`/`kept` merged
        # in from the list row), or None when no report is previewed.
        self._previewed_report: dict[str, Any] | None = None
        self._report_preview_generation = 0
        self._report_preview_worker: Worker[Any] | None = None
        self._keep_in_flight = False
        self._report_export_in_flight = False
        # The artifact-share dialog-open worker (listing chatbooks off-thread);
        # start/stop share workers own no screen-held refs.
        self._share_dialog_worker: Worker[Any] | None = None
        # Qodo #13: bumped on unmount so a dialog-open worker that outlives
        # the screen cannot publish (push_screen / error notifies) into an
        # app the screen no longer belongs to.
        self._share_dialog_generation = 0

    def on_mount(self) -> None:
        # No super().on_mount(): the dispatcher already invokes
        # BaseAppScreen.on_mount separately for this Mount event.
        self._chatbook_unmounted = False
        self._start_chatbook_refresh()
        self._start_daily_reports_refresh()
        self._start_dreams_refresh()
        # ADR-299: the footer hint must stay 1:1 with a working binding;
        # `s` -> action_share_artifacts is registered alongside it.
        self.register_footer_shortcuts(
            source="artifacts-screen", shortcuts=(("s", "Share"),)
        )
        # Renders "" and keeps #artifacts-share-stop hidden when no share is
        # active (compose also seeds it hidden pre-yield; this render pass is
        # the live truth once mounted).
        self._render_share_banner()

    def on_screen_resume(self) -> None:
        """Refresh daily reports, dreams, and Chatbook handoffs, on resume."""
        self._start_daily_reports_refresh()
        self._start_dreams_refresh()
        if self._chatbook_refresh_worker is None or (
            self._active_chatbook_claim is None
            and self.app_instance.pending_handoffs.has_pending(
                HandoffChannel.ARTIFACT_CHATBOOK_TARGET
            )
        ):
            self._start_chatbook_refresh()
        self._render_share_banner()

    def on_screen_suspend(self) -> None:
        if not self._file_output.confirming():
            self._file_output.stop()

    def on_unmount(self) -> None:
        self._file_output.stop()
        self._chatbook_unmounted = True
        self._chatbook_refresh_generation += 1
        self._release_active_chatbook_claim()
        worker = self._chatbook_refresh_worker
        if worker is not None and not worker.is_finished:
            worker.cancel()
        # Qodo #15: the daily-reports refresh and the report preview are
        # this screen's workers too, and they used to outlive it -- unmount
        # tore down only the Chatbook worker, so a navigation mid-refresh
        # left the apply callbacks firing into an unmounted screen. Same
        # teardown shape: cancel the worker AND bump the generation, so an
        # in-flight `call_from_thread` apply is invalidated even if the
        # cancellation lands too late to stop the worker body.
        self._daily_reports_generation += 1
        worker = self._daily_reports_worker
        if worker is not None and not worker.is_finished:
            worker.cancel()
        # Same teardown shape for the Dreams refresh (Qodo #15 pattern):
        # bump the generation so an in-flight `call_from_thread` apply is
        # invalidated even if the worker cancellation lands too late.
        self._dreams_generation += 1
        worker = self._dreams_worker
        if worker is not None and not worker.is_finished:
            worker.cancel()
        self._report_preview_generation += 1
        worker = self._report_preview_worker
        if worker is not None and not worker.is_finished:
            worker.cancel()
        # Same teardown shape for the artifact-share dialog-open worker: an
        # unmount mid-listing would otherwise push the dialog onto an app the
        # screen no longer belongs to.
        self._share_dialog_generation += 1
        worker = self._share_dialog_worker
        if worker is not None and not worker.is_finished:
            worker.cancel()
        # No super().on_unmount(): the dispatcher already invokes
        # BaseAppScreen.on_unmount separately for this Unmount event (TASK-31418).

    def _release_active_chatbook_claim(self) -> None:
        claim = self._active_chatbook_claim
        if claim is None:
            return
        self.app_instance.pending_handoffs.release(claim)
        if self._active_chatbook_claim is claim:
            self._active_chatbook_claim = None

    def _start_chatbook_refresh(self) -> None:
        """Start one generation after releasing any superseded exact claim."""
        if self._chatbook_unmounted:
            return

        previous_worker = self._chatbook_refresh_worker
        self._release_active_chatbook_claim()
        self._chatbook_refresh_generation += 1
        generation = self._chatbook_refresh_generation
        claim = self.app_instance.pending_handoffs.claim(
            HandoffChannel.ARTIFACT_CHATBOOK_TARGET
        )
        self._active_chatbook_claim = claim
        self._chatbook_context_loaded = False
        self._chatbook_context_requested = False
        self._chatbook_missing_target = False
        self._chatbook_lookup_error = None
        self._latest_chatbook_console_launch = None
        if self.is_mounted:
            self.refresh(recompose=True)

        if previous_worker is not None and not previous_worker.is_finished:
            previous_worker.cancel()
        try:
            self._chatbook_refresh_worker = self._refresh_chatbook_context(
                generation,
                claim,
                claim.value if claim is not None else None,
            )
        except Exception as exc:
            self._release_active_chatbook_claim()
            logger.warning(
                "Chatbook refresh could not start (exception_category={}).",
                type(exc).__name__,
            )

    def _start_daily_reports_refresh(self) -> None:
        """Re-read recent briefings off the UI thread, then repaint."""
        self._daily_reports_generation += 1
        self.refresh(recompose=True)
        self._daily_reports_worker = self._refresh_daily_reports(
            self._daily_reports_generation
        )

    @work(exclusive=True, thread=True, group="artifacts-daily-reports")
    def _refresh_daily_reports(self, generation: int) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        run_finite_local_worker(self._refresh_daily_reports_sync, generation)

    def _refresh_daily_reports_sync(self, generation: int) -> None:
        from ...Subscriptions.daily_reports_view import list_recent_reports

        db = getattr(self.app_instance, "subscriptions_db", None)
        reports: list[dict[str, Any]] = []
        if db is not None:
            try:
                reports = list_recent_reports(db, limit=20)
            except Exception:  # noqa: BLE001 - an Artifacts refresh must never crash the app
                reports = []
        # Kept state lives in ChaChaNotes (kept_briefings), not in
        # SubscriptionsDB, so the badge needs a cross-DB lookup. Qodo #14:
        # kept-ness is resolved PER DISPLAYED ROW via the indexed
        # `get_kept_briefing_by_source` SELECT (≤20 single-row lookups) --
        # the previous `list_kept_briefings(limit=200)` id-set silently
        # dropped the badge from any keep older than the newest 200 rows. A
        # missing or failing handle degrades to "no badges", never to a
        # crash.
        chacha_db = getattr(self.app_instance, "chachanotes_db", None)
        for report in reports:
            kept = None
            if chacha_db is not None:
                try:
                    kept = chacha_db.get_kept_briefing_by_source(report["id"])
                except Exception:  # noqa: BLE001 - badge lookup must never break the refresh
                    kept = None
            report["kept"] = kept is not None
        self.app.call_from_thread(self._apply_daily_reports, generation, reports)

    def _apply_daily_reports(
        self, generation: int, reports: list[dict[str, Any]]
    ) -> None:
        if not self.is_attached or generation != self._daily_reports_generation:
            # Qodo #15: superseded by a newer refresh, or the screen went
            # away -- an unmounted screen must not recompose.
            return
        self._daily_reports = reports
        # Keep the preview's kept flag honest across refreshes (a keep that
        # just landed flips the badge; a preview opened before it must not
        # lag behind the row beside it).
        previewed = self._previewed_report
        if previewed is not None:
            summary = next(
                (r for r in reports if r.get("id") == previewed.get("id")), None
            )
            if summary is not None:
                previewed["kept"] = bool(summary.get("kept"))
        self.refresh(recompose=True)

    # --- Dreams Phase 1: the list pane's Dreams slot -------------------------

    @property
    def _dreams_enabled(self) -> bool:
        """True when ``[dreams] enabled`` is set (spec default: off)."""
        from ...Dreams.settings import dreams_setting

        return bool(dreams_setting("enabled"))

    def _start_dreams_refresh(self) -> None:
        """Re-read recent Dreams stories off the UI thread, then repaint."""
        if not self._dreams_enabled:
            # A disabled feature spins no refresh workers (and compose
            # already renders its "> Dreams: disabled" copy). Dreams is off
            # by default, so this keeps the mount/resume worker traffic of
            # a default install unchanged.
            return
        self._dreams_generation += 1
        # The daily-reports start recomposes unconditionally to drop
        # possibly-deleted rows while refreshing. Dreams rows are
        # append-only discovery output, so with rows on screen the
        # drop-while-refreshing behavior is preserved -- but an
        # unconditional recompose on every mount/resume of a screen whose
        # Dreams slot is EMPTY churns the whole list pane for nothing.
        if self._dreams or self._dreams_tracked:
            self.refresh(recompose=True)
        self._dreams_worker = self._refresh_dreams(self._dreams_generation)

    @work(exclusive=True, thread=True, group="artifacts-dreams")
    def _refresh_dreams(self, generation: int) -> None:
        from ...Dreams.dreams_view import list_recent_dreams, list_tracked_updates

        db = self._dreams_db()
        rows: list[dict[str, Any]] = []
        tracked: list[dict[str, Any]] = []
        if db is not None:
            try:
                rows = list_recent_dreams(db)
            except Exception:  # noqa: BLE001 - an Artifacts refresh must never crash the app
                rows = []
            # Phase 2 Task 5: the Tracked group rides the SAME thread hop --
            # one extra read, no new worker -- and its failure degrades to
            # "no tracked rows" without taking the stories down with it.
            try:
                tracked = list_tracked_updates(db)
            except Exception:  # noqa: BLE001 - an Artifacts refresh must never crash the app
                tracked = []
        self.app.call_from_thread(self._apply_dreams, generation, rows, tracked)

    def _apply_dreams(
        self,
        generation: int,
        rows: list[dict[str, Any]],
        tracked: list[dict[str, Any]] | None = None,
    ) -> None:
        if not self.is_attached or generation != self._dreams_generation:
            # Same guard as _apply_daily_reports: superseded by a newer
            # refresh, or the screen went away -- never recompose.
            return
        tracked_rows = tracked or []
        if self._dreams == rows and self._dreams_tracked == tracked_rows:
            # An unchanged payload (the empty steady state) must not
            # recompose: a late no-op apply landing between another slot's
            # refresh and its repaint would tear the list's widgets down
            # mid-query. Only a real change repaints.
            return
        self._dreams = rows
        self._dreams_tracked = tracked_rows
        self.refresh(recompose=True)

    # --- Dreams Phase 1 (Task 7): row click / Enter opens the story modal ---

    def on_click(self, event: Click) -> None:
        """Open a Dreams surface when a dreams row is clicked.

        Dreams rows are bare Statics (Task 6's idiom), so the click is
        dispatched here after bubbling; unrelated clicks fall through
        untouched. Task-33164 widens the routing: a Tracked row
        (``artifacts-dream-track-row-*``) opens its origin story (or a
        summary notice when the origin is gone) instead of being a
        focusable dead end.

        Args:
            event: The bubbled click; stopped only on a dreams row.
        """
        widget_id = getattr(event.widget, "id", None) or ""
        if widget_id.startswith("artifacts-dream-track-row-"):
            event.stop()
            self._open_dreams_tracked_row(widget_id)
            return
        if not widget_id.startswith("artifacts-dream-row-"):
            return
        event.stop()
        self._open_dreams_story_row(widget_id)

    def action_open_dreams_story(self) -> None:
        """Open the focused dreams row's story modal (hidden `enter` binding).

        Routes both row families (task-35586): story/synthetic rows and
        Tracked rows, so Enter is never a dead end on a focusable row.
        """
        focused_id = getattr(self.focused, "id", None) or ""
        if focused_id.startswith("artifacts-dream-track-row-"):
            self._open_dreams_tracked_row(focused_id)
            return
        if not focused_id.startswith("artifacts-dream-row-"):
            return
        self._open_dreams_story_row(focused_id)

    def _dreams_db(self) -> Any:
        """The app's Dreams DB (created on first use while enabled), or None."""
        getter = getattr(self.app_instance, "get_dreams_db", None)
        if callable(getter):
            return getter()
        return getattr(self.app_instance, "dreams_db", None)

    def _dreams_capture_scope(self) -> Any:
        """The app's active read-it-later capture scope, or None."""
        ensure = getattr(self.app_instance, "ensure_collections_capture_services", None)
        if callable(ensure):
            return ensure()
        return getattr(self.app_instance, "collections_capture_scope_service", None)

    def _dreams_track_service(self) -> Any:
        """The app's local watchlists service (the Dreams track seam), or None."""
        return getattr(self.app_instance, "local_watchlists_service", None)

    def _dreams_scheduling_db(self) -> Any:
        """The app's scheduled-tasks DB (the Dreams event-reminder seam).

        The ``SchedulingService`` owns the ``ScheduledTasksDB`` and is built
        mid-app-init, so this resolves lazily and tolerates a missing
        service or a missing ``db`` attribute (wiring order): ``None`` means
        ``promote_to_reminder`` degrades to no reminder -- tracking itself
        still succeeds.
        """
        service = getattr(self.app_instance, "scheduling_service", None)
        return getattr(service, "db", None)

    def _open_dreams_story_row(self, widget_id: str) -> None:
        """Push the story modal for one dreams row (story or synthetic).

        Resolves the row id against the landed ``_dreams`` rows (story
        ids, or ``cycle-<date>`` for a synthetic failed-cycle row) and
        defers to :meth:`_push_dreams_story_modal`; an unknown id is a
        silent no-op (a refresh may have dropped the row between paint
        and click).
        """
        key = widget_id.removeprefix("artifacts-dream-row-")
        story = next(
            (
                row
                for row in self._dreams
                if key in (f"{row.get('id')}", f"cycle-{row.get('collection_date')}")
            ),
            None,
        )
        if story is None:
            return
        self._push_dreams_story_modal(story)

    def _push_dreams_story_modal(self, story: dict[str, Any]) -> None:
        """Push the story modal for one shaped ``dreams_view`` row.

        The DB handle is read lazily through the getter (the modal calls
        it at action time), and ``on_changed`` re-reads the list rows so
        keep/unkeep badges flip as soon as the modal acts.
        """
        # Lazy import (ADR-097 census note at the top of this file): the
        # modal chain stays out of the module import set until first use.
        from .artifacts_dreams_modal import DreamsStoryModal

        self.app.push_screen(
            DreamsStoryModal(
                story,
                dreams_db_getter=self._dreams_db,
                # The capture SCOPE, not the local service: it routes
                # ``save_capture`` to whichever authority (local or server)
                # the runtime source activated, and composes the capture
                # services on first use (they are deferred at boot).
                capture_backend_getter=self._dreams_capture_scope,
                # Phase 2 Task 3: the track action's seam -- the app's
                # local watchlists service, resolved lazily so a runtime
                # without it degrades the action to a notice.
                subs_service_getter=self._dreams_track_service,
                # Phase 2 Task 5: the event-reminder seam -- the app's
                # scheduled-tasks DB, resolved lazily the same way so an
                # event-dated track promotes a reminder when the scheduler
                # exists and silently skips it when it does not.
                scheduling_db_getter=self._dreams_scheduling_db,
                on_changed=self._start_dreams_refresh,
            )
        )

    # --- Tracked-row interaction (task-35586): open the origin story ---

    def _open_dreams_tracked_row(self, widget_id: str) -> None:
        """Open one Tracked row's origin story, or a summary notice.

        A Tracked row is focusable Static, so a click or Enter lands here
        (R2): when the tracked item carries an ``origin_story_id`` that
        still resolves to a story row, the SAME story modal the story's
        own row opens is pushed (reshaped as a ``dreams_view`` row -- the
        origin may sit outside the recent-stories window, which is why
        the lookup goes through the targeted ``get_story`` read). A gone
        origin (deleted story, or a question watch created with no origin)
        is a dismissible summary notice: label, mechanism, status, last
        run, event date -- no modal, no write. DB read failures degrade
        to the same notice; the interaction must never crash the screen.
        """
        key = widget_id.removeprefix("artifacts-dream-track-row-")
        update = next(
            (row for row in self._dreams_tracked if str(row.get("id")) == key),
            None,
        )
        if update is None:
            return
        db = self._dreams_db()
        story: dict[str, Any] | None = None
        if db is not None:
            try:
                item = db.get_tracked_item(int(update["id"]))
                origin_story_id = item.get("origin_story_id") if item else None
                if origin_story_id is not None:
                    story = db.get_story(int(origin_story_id))
            except Exception:  # noqa: BLE001 - a broken read is the summary path
                story = None
        if story is None:
            self._notify_tracked_summary(update)
            return
        # ``dreams_view`` row shape: the modal reads ``label``/
        # ``collection_date``/``tracked`` alongside the story columns, and
        # this story IS an active tracked origin by construction (the
        # Tracked group only renders active items).
        from ...Dreams.dreams_view import LABEL_MAX_LENGTH

        story_row = dict(story)
        story_row["collection_date"] = str(story.get("local_date") or "")
        story_row["label"] = str(story.get("title") or "")[:LABEL_MAX_LENGTH]
        story_row["tracked"] = True
        self._push_dreams_story_modal(story_row)

    def _notify_tracked_summary(self, update: dict[str, Any]) -> None:
        """The unresolvable-origin fallback: one dismissible summary notice.

        The label embeds the query template (user/LLM text), so the notice
        never parses markup.
        """
        parts = [str(update.get("label") or f"Tracked item {update.get('id')}")]
        if update.get("mechanism"):
            parts.append(f"mechanism: {update['mechanism']}")
        if update.get("status"):
            parts.append(f"status: {update['status']}")
        parts.append(f"last run: {update.get('last_run_status') or 'none yet'}")
        if update.get("event_date"):
            parts.append(f"event: {update['event_date']}")
        self.notify(" · ".join(parts), markup=False)

    # --- TASK-21514: previewing one Daily Report in the detail pane ---------

    @property
    def _latest_report_failed(self) -> bool:
        """True when the most recent Daily Report ended in failure.

        Drives the retry-CTA gate (TASK-31801). The demo failure toast points
        at "run the demo again", so the retry affordance must track the
        RELEVANT state -- the newest report -- not "any report ever
        completed" (Qodo #4 on PR #2460: an older success followed by a fresh
        failure kept the toast but lost the CTA). `_daily_reports` is ordered
        newest-first (`list_recent_briefings` ORDER BY created_at DESC, id
        DESC), so index 0 is the latest run: the CTA shows exactly when that
        run is `failed`, and a later success (or an empty/generating run)
        removes it.
        """
        if not self._daily_reports:
            return False
        newest = self._daily_reports[0]
        return str(newest.get("status") or "").strip().lower() == STATUS_FAILED

    @property
    def _previewed_report_complete(self) -> bool:
        """True when the previewed report's status is `complete`."""
        report = self._previewed_report
        return report is not None and (
            str(report.get("status") or "").strip().lower() == STATUS_COMPLETE
        )

    @property
    def _keep_target_ready(self) -> bool:
        """Keep needs a complete preview AND a ChaChaNotes handle."""
        return self._previewed_report_complete and (
            getattr(self.app_instance, "chachanotes_db", None) is not None
        )

    def _notify(
        self, message: str, severity: str = "information", *, markup: bool = False
    ) -> None:
        """Notify through the app instance, degrading when it has none.

        Same idiom as the Watchlists screen's `_notify_watchlists`: the app
        instance is a stub in several harnesses. `markup` defaults to False
        here because several of this screen's action toasts embed text the
        app did not author (a KeepRefused message, a path-validation error).
        """
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            notify(message, severity=severity, markup=markup)

    def _start_report_preview(self, briefing_id: int) -> None:
        """Reset the preview slot, then fetch the full row off-thread."""
        self._report_preview_generation += 1
        generation = self._report_preview_generation
        self._previewed_report = None
        self.refresh(recompose=True)
        try:
            self._report_preview_worker = self._load_report_preview(
                generation, briefing_id
            )
        except Exception as exc:  # noqa: BLE001 - preview must never crash the screen
            logger.warning(
                "Report preview could not start (exception_category={}).",
                type(exc).__name__,
            )

    @work(exclusive=True, thread=True, group="artifacts-report-preview")
    def _load_report_preview(self, generation: int, briefing_id: int) -> None:
        db = getattr(self.app_instance, "subscriptions_db", None)
        row: dict[str, Any] | None = None
        if db is not None:
            try:
                from ...Subscriptions.radar_briefing import report_with_warnings

                row = report_with_warnings(db, db.get_briefing(briefing_id))
            except Exception:  # noqa: BLE001 - a missing row degrades to a notify
                row = None
        if row is not None:
            # `get_briefing` returns the bare `briefings` row; the list row
            # already resolved the display name and kept flag for this id,
            # so merge them in for the preview header and the export path.
            summary = next(
                (r for r in self._daily_reports if r.get("id") == briefing_id), None
            )
            if summary is not None:
                row["watchlist_name"] = summary.get("watchlist_name")
                row["kept"] = bool(summary.get("kept"))
        self.app.call_from_thread(
            self._apply_report_preview, generation, briefing_id, row
        )

    def _apply_report_preview(
        self, generation: int, briefing_id: int, row: dict[str, Any] | None
    ) -> None:
        if not self.is_attached or generation != self._report_preview_generation:
            # Qodo #15: a newer preview (or a clear, or the screen going
            # away) superseded this one.
            return
        if row is None:
            self._previewed_report = None
            self._notify(
                "This report no longer exists; refresh or reopen Artifacts.",
                severity="warning",
            )
        else:
            self._previewed_report = row
        self.refresh(recompose=True)

    def _report_preview_renderable(self) -> Group:
        """The previewed report's detail-pane body.

        Follows the Watchlists artifacts pane's `_detail_renderable`
        convention for untrusted LLM bodies: a literal header `Text` (never
        markup-parsed) grouped with a `rich.markdown.Markdown` body rendered
        with `hyperlinks=False` -- never Textual's Markdown widget. Every
        status gets a body of its own; none renders as a blank pane.
        """
        row = self._previewed_report or {}
        status = str(row.get("status") or "").strip().lower()
        header = Text()
        watchlist_name = str(
            row.get("watchlist_name") or f"Watchlist {row.get('watchlist_id')}"
        )
        header.append(strip_control_characters(watchlist_name), style="bold")
        header.append(" · ")
        header.append(
            strip_control_characters(format_report_timestamp(row.get("created_at")))
        )
        header.append(" · ")
        header.append(strip_control_characters(status or "unknown status"))
        item_count = row.get("item_count") or 0
        header.append(f" · {item_count} item{'s' if item_count != 1 else ''}")
        if row.get("kept"):
            header.append(" · kept")
        header.append("\n")

        body = str(row.get("body_markdown") or "").strip()
        if status == STATUS_COMPLETE:
            if not body:
                return Group(header, Text("This briefing recorded no body."))
            return Group(header, Markdown(body, hyperlinks=False))
        if status == STATUS_FAILED:
            return Group(
                header,
                Text(
                    str(
                        row.get("error")
                        or "This report failed without a recorded error."
                    )
                ),
            )
        if status == STATUS_EMPTY:
            if body.startswith("Radar coverage "):
                return Group(header, Text(strip_control_characters(body)))
            return Group(header, Text("This briefing's window held no stories."))
        if status == STATUS_GENERATING:
            return Group(header, Text("This briefing is still being written."))
        return Group(header, Text(f"Unrecognised report status: {status or '—'}"))

    @work(exclusive=True, group="artifacts-refresh-chatbook-context", thread=True)
    def _refresh_chatbook_context(
        self,
        generation: int,
        claim: HandoffClaim[str] | None,
        requested_target: str | None,
    ) -> None:
        if claim is None:
            launch_kwargs, lookup_error = self._latest_local_chatbook_console_launch()
            outcome = (
                CHATBOOK_OUTCOME_TRANSIENT
                if lookup_error
                else (
                    CHATBOOK_OUTCOME_SUCCESS
                    if launch_kwargs is not None
                    else CHATBOOK_OUTCOME_EMPTY
                )
            )
        else:
            outcome, launch_kwargs = self._exact_local_chatbook_console_launch(
                requested_target
            )
        self.app.call_from_thread(
            self._apply_chatbook_refresh_outcome,
            generation,
            claim,
            outcome,
            launch_kwargs,
        )

    def _apply_chatbook_refresh_outcome(
        self,
        generation: int,
        claim: HandoffClaim[str] | None,
        outcome: str,
        launch_kwargs: dict[str, Any] | None,
    ) -> None:
        store = self.app_instance.pending_handoffs
        if (
            self._chatbook_unmounted
            or generation != self._chatbook_refresh_generation
            or claim is not self._active_chatbook_claim
        ):
            if claim is not None:
                store.release(claim)
            return

        try:
            self._latest_chatbook_console_launch = launch_kwargs
            self._chatbook_context_requested = (
                claim is not None and outcome == CHATBOOK_OUTCOME_SUCCESS
            )
            self._chatbook_missing_target = outcome == CHATBOOK_OUTCOME_MISSING
            self._chatbook_lookup_error = (
                CHATBOOK_SERVICE_ERROR_COPY
                if outcome == CHATBOOK_OUTCOME_TRANSIENT
                else None
            )
            self._chatbook_context_loaded = True
            if self.is_mounted:
                self.refresh(recompose=True)

            if claim is None:
                return
            if outcome == CHATBOOK_OUTCOME_MISSING:
                self.app_instance.notify(
                    CHATBOOK_TARGET_MISSING_COPY,
                    severity="warning",
                )
                store.acknowledge(claim)
            elif outcome == CHATBOOK_OUTCOME_SUCCESS:
                store.acknowledge(claim)
            else:
                store.release(claim)
        except Exception as exc:
            if claim is not None:
                store.release(claim)
            logger.warning(
                "Chatbook refresh callback failed (exception_category={}).",
                type(exc).__name__,
            )
        finally:
            if self._active_chatbook_claim is claim:
                self._active_chatbook_claim = None

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        if event.worker is not self._chatbook_refresh_worker:
            return
        if event.state not in {
            WorkerState.CANCELLED,
            WorkerState.ERROR,
            WorkerState.SUCCESS,
        }:
            return
        if self._active_chatbook_claim is not None:
            self._release_active_chatbook_claim()
        if (
            not self._chatbook_unmounted
            and not self._chatbook_context_loaded
            and event.state
            in {WorkerState.CANCELLED, WorkerState.ERROR, WorkerState.SUCCESS}
        ):
            self._latest_chatbook_console_launch = None
            self._chatbook_context_requested = False
            self._chatbook_missing_target = False
            self._chatbook_lookup_error = CHATBOOK_SERVICE_ERROR_COPY
            self._chatbook_context_loaded = True
            if self.is_mounted:
                self.refresh(recompose=True)
        if event.state is WorkerState.ERROR:
            logger.warning(
                "Chatbook refresh worker failed (exception_category=worker)."
            )

    @property
    def _blocked_chatbook_recovery_state(self) -> DestinationRecoveryState:
        if self._chatbook_missing_target:
            return ARTIFACTS_CHATBOOK_TARGET_MISSING_RECOVERY
        return (
            ARTIFACTS_CHATBOOK_SERVICE_UNAVAILABLE_RECOVERY
            if self._chatbook_lookup_error
            else ARTIFACTS_EMPTY_CHATBOOK_RECOVERY
        )

    @staticmethod
    def _text(value: Any, fallback: str = "") -> str:
        text = str(value or "").strip()
        return text or fallback

    @staticmethod
    def _literal_text(value: Any) -> Text:
        return Text.from_markup(escape_markup(str(value)))

    @classmethod
    def _safe_text(
        cls, value: Any, fallback: str = "", *, max_length: int = 1000
    ) -> str:
        text = sanitize_string(str(value or ""), max_length=max_length).strip()
        if not text:
            return fallback
        text = html_escape(text, quote=False)
        if validate_text_input(text, max_length=max_length, allow_html=False):
            return text
        for pattern in DANGEROUS_TEXT_PATTERNS:
            text = re.sub(
                re.escape(pattern),
                pattern.rstrip(":=").replace("=", ""),
                text,
                flags=re.IGNORECASE,
            )
        if validate_text_input(text, max_length=max_length, allow_html=False):
            return text
        return fallback

    @classmethod
    def _csv(cls, value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            return cls._safe_text(value) or None
        if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
            safe_items = [cls._safe_text(item) for item in value]
            text = ", ".join(item for item in safe_items if item)
            return text or None
        return cls._safe_text(value) or None

    @classmethod
    def _safe_identifier(cls, value: Any) -> int | str | None:
        if isinstance(value, int):
            return value
        text = cls._safe_text(value, max_length=128)
        return text or None

    @classmethod
    def _safe_metadata_value(
        cls, value: Any, *, max_length: int = 1000
    ) -> str | int | float | bool | None:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value
        text = cls._safe_text(value, max_length=max_length)
        return text or None

    @classmethod
    def _console_saved_artifact_payload(cls, metadata: Any) -> dict[str, Any]:
        if not isinstance(metadata, Mapping):
            return {}

        artifact_source = cls._safe_metadata_value(
            metadata.get("artifact_source"), max_length=128
        )
        artifact_kind = cls._safe_metadata_value(
            metadata.get("artifact_kind"), max_length=128
        )
        if str(artifact_source or "").strip().lower() != "console":
            return {}
        if str(artifact_kind or "").strip().lower() != "assistant-response":
            return {}

        payload: dict[str, Any] = {
            "artifact_source": artifact_source,
            "artifact_kind": artifact_kind,
        }
        for key in (
            "conversation_id",
            "message_id",
            "message_role",
            "provider",
            "model",
        ):
            if (
                safe_value := cls._safe_metadata_value(
                    metadata.get(key), max_length=256
                )
            ) is not None:
                payload[key] = safe_value

        if (
            content_preview := cls._safe_metadata_value(
                metadata.get("content"), max_length=1000
            )
        ) is not None:
            payload["content_preview"] = content_preview
        content_truncated = metadata.get("content_truncated")
        if isinstance(content_truncated, bool):
            payload["content_truncated"] = content_truncated
        elif "content_preview" in payload:
            payload["content_truncated"] = False
        payload.update(cls._safe_console_summary_payload(metadata))
        return payload

    @classmethod
    def _safe_console_summary_payload(cls, metadata: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for key, value in summarize_citation_artifact_metadata(metadata).items():
            if isinstance(value, bool) or isinstance(value, int):
                payload[key] = value
                continue
            if (
                safe_value := cls._safe_metadata_value(value, max_length=256)
            ) is not None:
                payload[key] = safe_value
        return payload

    @staticmethod
    def _console_saved_artifact_provenance(payload: Mapping[str, Any]) -> str | None:
        if str(payload.get("artifact_source") or "").strip().lower() != "console":
            return None
        provider = str(payload.get("provider") or "").strip()
        model = str(payload.get("model") or "").strip()
        if provider and model:
            return f"Saved from Console assistant response via {provider} / {model}."
        if provider:
            return f"Saved from Console assistant response via {provider}."
        if model:
            return f"Saved from Console assistant response using {model}."
        return "Saved from Console assistant response."

    @classmethod
    def _datetime_sort_key(cls, value: Any) -> float:
        text = cls._text(value)
        if not text:
            return 0.0
        try:
            normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
            parsed = datetime.fromisoformat(normalized)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp()
        except (TypeError, ValueError):
            return 0.0

    @classmethod
    def _chatbook_id_sort_key(cls, value: Any) -> tuple[int, int, str]:
        text = cls._text(value)
        if text.isdigit():
            return (1, int(text), "")
        return (0, 0, text)

    @classmethod
    def _chatbook_sort_key(
        cls, record: Mapping[str, Any]
    ) -> tuple[float, int, int, str]:
        updated_at = cls._datetime_sort_key(
            record.get("updated_at") or record.get("created_at")
        )
        id_kind, id_number, id_text = cls._chatbook_id_sort_key(
            record.get("chatbook_id") or record.get("id")
        )
        return (updated_at, id_kind, id_number, id_text)

    @classmethod
    def _chatbook_identifier(cls, record: Mapping[str, Any]) -> int | str | None:
        return cls._safe_identifier(record.get("chatbook_id") or record.get("id"))

    @classmethod
    def _chatbook_target_id(cls, record: Mapping[str, Any]) -> str:
        chatbook_id = cls._chatbook_identifier(record)
        if chatbook_id in (None, ""):
            return ""
        return f"local:chatbook:{chatbook_id}"

    @classmethod
    def _build_chatbook_console_launch(
        cls, record: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        chatbook_id = cls._chatbook_identifier(record)
        if chatbook_id in (None, ""):
            return None
        target_id = cls._chatbook_target_id(record)
        if not target_id:
            return None
        title = cls._safe_text(
            record.get("name") or record.get("title"), "Untitled Chatbook"
        )
        description = cls._safe_text(record.get("description"))
        payload = {
            "target_id": target_id,
            "chatbook_id": chatbook_id,
            "record_id": cls._safe_text(record.get("id")),
            "file_path": cls._safe_text(record.get("file_path"), max_length=2000),
            "description": description,
            "tags": cls._csv(record.get("tags")),
            "categories": cls._csv(record.get("categories")),
            "updated_at": cls._safe_text(record.get("updated_at")),
        }
        payload.update(cls._console_saved_artifact_payload(record.get("metadata")))
        return {
            "source": "artifacts",
            "title": title,
            "payload": payload,
            "status": "ready",
            "recovery": "Review this Chatbook artifact in Console or return to Artifacts.",
            "action_label": "Open Chatbook artifact",
        }

    def _latest_local_chatbook_console_launch(
        self,
    ) -> tuple[dict[str, Any] | None, str | None]:
        service = getattr(self.app_instance, "local_chatbook_service", None)
        list_chatbooks = getattr(service, "list_chatbooks", None)
        if not callable(list_chatbooks):
            return None, None
        try:
            result = list_chatbooks(q=None, limit=25, offset=0)
            if inspect.isawaitable(result):
                result = asyncio.run(result)
        except Exception as exc:
            logger.warning(
                "Failed to load latest local Chatbook artifact "
                "(exception_category={}).",
                type(exc).__name__,
            )
            return None, CHATBOOK_SERVICE_ERROR_COPY
        records = [
            record for record in tuple(result or ()) if isinstance(record, Mapping)
        ]
        if not records:
            return None, None
        latest_record = max(records, key=self._chatbook_sort_key)
        return self._build_chatbook_console_launch(latest_record), None

    def _exact_local_chatbook_console_launch(
        self,
        requested_target: str | None,
    ) -> tuple[str, dict[str, Any] | None]:
        if not isinstance(requested_target, str) or not requested_target.startswith(
            ARTIFACT_CHATBOOK_RECORD_PREFIX
        ):
            return CHATBOOK_OUTCOME_TRANSIENT, None
        chatbook_id = requested_target.removeprefix(
            ARTIFACT_CHATBOOK_RECORD_PREFIX
        ).strip()
        if not chatbook_id:
            return CHATBOOK_OUTCOME_TRANSIENT, None

        service = getattr(self.app_instance, "local_chatbook_service", None)
        get_chatbook = getattr(service, "get_chatbook", None)
        if not callable(get_chatbook):
            return CHATBOOK_OUTCOME_TRANSIENT, None
        try:
            record = get_chatbook(chatbook_id)
            if inspect.isawaitable(record):
                record = asyncio.run(record)
        except KeyError:
            return CHATBOOK_OUTCOME_MISSING, None
        except Exception as exc:
            logger.warning(
                "Exact Chatbook lookup failed (exception_category={}).",
                type(exc).__name__,
            )
            return CHATBOOK_OUTCOME_TRANSIENT, None

        if not isinstance(record, Mapping):
            logger.warning(
                "Exact Chatbook lookup returned an invalid service response."
            )
            return CHATBOOK_OUTCOME_TRANSIENT, None
        if self._chatbook_target_id(record) != requested_target:
            logger.warning(
                "Exact Chatbook lookup returned a mismatched service response."
            )
            return CHATBOOK_OUTCOME_TRANSIENT, None
        launch_kwargs = self._build_chatbook_console_launch(record)
        if launch_kwargs is None:
            logger.warning(
                "Exact Chatbook lookup returned an unusable service response."
            )
            return CHATBOOK_OUTCOME_TRANSIENT, None
        return CHATBOOK_OUTCOME_SUCCESS, launch_kwargs

    def compose_content(self) -> ComposeResult:
        from ...Subscriptions.daily_report_demo import daily_report_demo_tooltip

        launch_kwargs = self._latest_chatbook_console_launch
        with Vertical(id="artifacts-shell"):
            yield Static(
                "Artifacts", id="artifacts-title", classes="ds-destination-header"
            )
            yield Static(
                "Generated outputs, bundles, reports, datasets, and Chatbooks.",
                id="artifacts-purpose",
                classes="destination-purpose",
            )
            with DestinationModeStrip(
                id="artifacts-mode-strip", classes="destination-mode-strip"
            ):
                yield Static(
                    "Types: All | Chatbooks | Reports | Dreams | Datasets | Drafts | Exports | Sort: Recent",
                    id="artifacts-mode-label",
                    classes="destination-section",
                )
            with Horizontal(
                id="artifacts-workbench", classes="ds-panel destination-workbench"
            ):
                with Vertical(
                    id="artifacts-list-pane", classes="destination-workbench-pane"
                ):
                    yield Static(
                        "Artifact List",
                        id="artifacts-list-title",
                        classes="destination-section artifacts-column-title",
                    )
                    if launch_kwargs is not None:
                        yield Static(
                            self._literal_text(f"> Chatbook: {launch_kwargs['title']}"),
                            id="artifacts-list-chatbooks",
                        )
                    else:
                        yield Static(
                            "> Chatbooks: none selected", id="artifacts-list-chatbooks"
                        )
                    if self._daily_reports:
                        for report in self._daily_reports[:REPORT_DISPLAY_LIMIT]:
                            label = f"> Report: {report['label']}"
                            if report.get("kept"):
                                label += " · kept"
                            yield Static(
                                self._literal_text(label),
                                id=f"artifacts-report-row-{report['id']}",
                            )
                            if report.get("has_audio"):
                                yield Button(
                                    "Play",
                                    id=f"artifacts-report-play-{report['id']}",
                                    tooltip="Play this report's audio brief.",
                                )
                            yield Button(
                                "View",
                                id=f"artifacts-report-view-{report['id']}",
                                tooltip=(
                                    "Preview this report's briefing body in "
                                    "the detail pane."
                                ),
                            )
                            yield Button(
                                "Open",
                                id=f"artifacts-report-open-{report['id']}",
                                tooltip=(
                                    "Open this report in its watchlist's "
                                    "artifacts pane in Watchlists."
                                ),
                            )
                        if len(self._daily_reports) > REPORT_DISPLAY_LIMIT:
                            yield Static(
                                self._literal_text(
                                    f"  + {len(self._daily_reports) - REPORT_DISPLAY_LIMIT} more in Watchlists"
                                ),
                                id="artifacts-reports-more",
                            )
                        yield Button(
                            "Open Watchlists",
                            id="artifacts-open-watchlists",
                            tooltip="Read, play, keep, or export daily reports.",
                        )
                        keep_tooltip = (
                            "Keep this report in your library so it survives "
                            "watchlist deletion."
                        )
                        if not self._keep_target_ready:
                            keep_tooltip += " View a completed report first."
                        yield Button(
                            "Keep",
                            id="artifacts-report-keep",
                            disabled=not self._keep_target_ready,
                            tooltip=keep_tooltip,
                        )
                        export_tooltip = (
                            "Save the previewed report's briefing as a Markdown file."
                        )
                        if not self._previewed_report_complete:
                            export_tooltip += " View a completed report first."
                        yield Button(
                            "Export",
                            id="artifacts-report-export",
                            disabled=not self._previewed_report_complete,
                            tooltip=export_tooltip,
                        )
                        # TASK-31801: a failed run leaves a report row (so the
                        # empty-state branch below is gone), yet the failure
                        # toast tells the user to "run the demo again". Keep
                        # that retry affordance reachable while the NEWEST run
                        # is failed (Qodo #4: not "any report ever completed").
                        if self._latest_report_failed:
                            yield Button(
                                "Run the Daily Report demo again",
                                id="artifacts-daily-report-demo",
                                tooltip=daily_report_demo_tooltip(),
                            )
                    else:
                        yield Static("  Reports: none yet", id="artifacts-list-reports")
                        yield Button(
                            "Create Your First Daily Report",
                            id="artifacts-daily-report-demo",
                            tooltip=daily_report_demo_tooltip(),
                        )
                    # Phase 2 Task 5: the Tracked group composes BEFORE the
                    # Dreams rows -- a tracked update (a changed check, an
                    # approaching event) outranks the story stream it came
                    # from. Same bare-Static idiom and focusable-Static
                    # pre-yield mutation as the Dreams rows below, so no
                    # new classes or literals (ADR-150 governance stays
                    # green). A disabled feature renders no tracked group
                    # at all (its rows are never read while disabled).
                    from ...Dreams.dreams_view import (
                        format_dream_row,
                        format_tracked_row,
                    )

                    if self._dreams_enabled and self._dreams_tracked:
                        for update in self._dreams_tracked:
                            track_row = Static(
                                self._literal_text(format_tracked_row(update)),
                                id=f"artifacts-dream-track-row-{update['id']}",
                            )
                            track_row.can_focus = True
                            yield track_row
                    elif self._dreams_enabled:
                        yield Static(
                            "> Tracked: none", id="artifacts-list-dreams-tracked"
                        )
                    # Dreams rows reuse the Report rows' exact widget idiom
                    # (bare Statics, `artifacts-<type>-row-{id}` ids, no new
                    # classes or literals), so the ADR-150 governance test
                    # stays green untouched. A disabled feature renders its
                    # disabled copy even when rows exist; an enabled one with
                    # no rows (or no DB handle yet) renders "none yet".
                    if self._dreams_enabled and self._dreams:
                        for story in self._dreams:
                            row_id = story.get("id")
                            if row_id is None:
                                # Synthetic failed-cycle row: no story id, so
                                # the widget id keys on the cycle's collection
                                # date (unique per date by schema).
                                row_id = f"cycle-{story.get('collection_date')}"
                            # Focusable pre-yield (same pre-mount mutation
                            # idiom as the share-stop button below) so Enter
                            # can open the Task-7 story modal from the row.
                            dream_row = Static(
                                self._literal_text(format_dream_row(story)),
                                id=f"artifacts-dream-row-{row_id}",
                            )
                            dream_row.can_focus = True
                            yield dream_row
                    elif self._dreams_enabled:
                        yield Static("> Dreams: none yet", id="artifacts-list-dreams")
                    else:
                        yield Static("> Dreams: disabled", id="artifacts-list-dreams")
                    yield Static(
                        "  Datasets: none available", id="artifacts-list-datasets"
                    )
                    yield Static("  Drafts: none available", id="artifacts-list-drafts")
                    yield Static(
                        "  Exports: none available", id="artifacts-list-exports"
                    )
                    yield Button(
                        "Open Chatbooks",
                        id="artifacts-open-chatbooks",
                        tooltip="Open portable Chatbook bundles.",
                    )
                    yield Button(
                        "Open Console",
                        id="artifacts-open-console",
                        tooltip="Open Console to create, review, or save Chatbook artifacts.",
                    )
                    with Horizontal(id="artifacts-share-row"):
                        yield Button(
                            "Share artifacts",
                            id="artifacts-share",
                            tooltip=(
                                "Serve selected Chatbook artifacts from a "
                                "temporary local web page."
                            ),
                        )
                    yield Static(
                        "", id="artifacts-share-status", classes="destination-purpose"
                    )
                    stop_share_button = Button(
                        "Stop sharing",
                        id="artifacts-share-stop",
                        tooltip="Stop the running artifact share and revoke its links.",
                    )
                    # Textual 8.x Button has no `styles=` init kwarg, so the
                    # initial hidden state is set pre-yield (safe to mutate
                    # before mount, like the footer's pre-mount seeding in
                    # BaseAppScreen.compose); `_render_share_banner()` re-shows
                    # it whenever a share is actually running.
                    stop_share_button.display = False
                    yield stop_share_button
                    yield Button(
                        "Open Library",
                        id="artifacts-open-library",
                        tooltip="Open Library source material that can produce or contextualize artifacts.",
                    )
                    yield Button(
                        "Import Artifact",
                        id="artifacts-import-artifact",
                        disabled=True,
                        tooltip="Artifact import is a later-stage path for this shell.",
                    )
                    # TASK-31802: the Import control is permanently disabled,
                    # so state its precondition inline rather than leaving the
                    # empty-state copy to advertise an action the user cannot
                    # take (the copy below no longer says "import an artifact").
                    yield Static(
                        "Import Artifact is not yet available in this shell.",
                        id="artifacts-import-note",
                        classes="destination-purpose",
                    )
                    yield Static(
                        "Generated outputs from local and server output services will appear here.",
                        id="artifacts-output-status",
                        classes="destination-purpose",
                    )
                with Vertical(
                    id="artifacts-detail-pane", classes="destination-workbench-pane"
                ):
                    yield Static(
                        "Artifact Preview",
                        id="artifacts-preview-title",
                        classes="destination-section artifacts-column-title",
                    )
                    if self._previewed_report is not None:
                        # A previewed Daily Report takes precedence over the
                        # Chatbook content while set; the clear button
                        # restores the previous pane content.
                        yield Static(
                            self._report_preview_renderable(),
                            id="artifacts-report-preview",
                        )
                        yield Button(
                            "Clear preview",
                            id="artifacts-report-preview-clear",
                            tooltip=(
                                "Return the preview pane to the latest "
                                "Chatbook artifact."
                            ),
                        )
                    elif not self._chatbook_context_loaded:
                        yield Static(
                            "Loading latest local Chatbook artifact...",
                            id="artifacts-loading-state",
                        )
                    elif launch_kwargs is not None:
                        payload = launch_kwargs.get("payload") or {}
                        description = str(payload.get("description") or "").strip()
                        content_preview = str(
                            payload.get("content_preview") or ""
                        ).strip()
                        yield Static(
                            self._literal_text(f"Title: {launch_kwargs['title']}"),
                            id="artifacts-detail-ready",
                        )
                        yield Static(
                            self._literal_text(
                                description
                                or "Summary: Console-saved Chatbook artifact."
                            ),
                            id="artifacts-detail-summary",
                        )
                        yield Static(
                            self._literal_text(
                                f"Transcript preview: {content_preview or 'No preview text available.'}"
                            ),
                            id="artifacts-detail-preview",
                        )
                    else:
                        yield Static(
                            "No artifact selected. Create a Chatbook in Console, "
                            "or use Library sources to generate outputs.",
                            id="artifacts-detail-empty",
                        )
                with Vertical(
                    id="artifacts-inspector-pane",
                    classes="destination-workbench-pane ds-inspector",
                ):
                    yield Static(
                        "Provenance",
                        id="artifacts-provenance-title",
                        classes="destination-section artifacts-column-title",
                    )
                    if launch_kwargs is not None:
                        title = str(launch_kwargs["title"])
                        payload = launch_kwargs.get("payload") or {}
                        launch_scope = (
                            "requested"
                            if self._chatbook_context_requested
                            else "latest"
                        )
                        description = str(payload.get("description") or "").strip()
                        provenance = self._console_saved_artifact_provenance(payload)
                        content_preview = str(
                            payload.get("content_preview") or ""
                        ).strip()
                        yield Static("Created: Console", classes="destination-section")
                        yield Static(
                            Text.from_markup(
                                f"Open Console for {launch_scope} Chatbook artifact: "
                                f"{escape_markup(title)}."
                            ),
                            id="artifacts-console-available",
                        )
                        if description:
                            yield Static(
                                Text.from_markup(escape_markup(description)),
                                id="artifacts-chatbook-description",
                            )
                        if provenance:
                            yield Static(
                                Text.from_markup(escape_markup(provenance)),
                                id="artifacts-chatbook-provenance",
                            )
                        if content_preview:
                            yield Static(
                                Text.from_markup(
                                    f"Preview: {escape_markup(content_preview)}"
                                ),
                                id="artifacts-chatbook-content-preview",
                            )
                        yield Button(
                            Text.from_markup(f"Open {escape_markup(title)} in Console"),
                            id="artifacts-use-in-console",
                            tooltip=f"Open the {launch_scope} local Chatbook artifact in Console.",
                        )
                    else:
                        yield Static("Created: none", classes="destination-section")
                        recovery_state = self._blocked_chatbook_recovery_state
                        yield Static(
                            recovery_state.visible_copy,
                            id=recovery_state.stable_selector,
                        )
                        yield Button(
                            "Open selected in Console",
                            id="artifacts-use-in-console",
                            disabled=True,
                            tooltip=recovery_state.disabled_tooltip,
                        )

    @on(Button.Pressed, "#artifacts-open-chatbooks")
    def open_chatbooks(self) -> None:
        self.post_message(NavigateToScreen("chatbooks"))

    @on(Button.Pressed, "#artifacts-open-library")
    def open_library(self) -> None:
        self.post_message(NavigateToScreen("library"))

    @on(Button.Pressed, "#artifacts-open-console")
    def open_console(self) -> None:
        self.post_message(NavigateToScreen("chat"))

    def action_share_artifacts(self) -> None:
        self._open_share_dialog()

    @on(Button.Pressed, "#artifacts-share")
    def share_artifacts(self, event: Button.Pressed) -> None:
        event.stop()
        self._open_share_dialog()

    def _open_share_dialog(self) -> None:
        from ...Web_Server import is_web_server_available

        if not is_web_server_available():
            self._notify(
                "Web sharing needs extra packages: pip install tldw_chatbook[web]",
                "warning",
            )
            return
        # First share interaction materializes the app-owned controller
        # (deferred import chain keeps the UI-ready module census in budget).
        ensure_controller = getattr(
            self.app_instance, "_get_artifact_share_controller", None
        )
        if callable(ensure_controller):
            ensure_controller()
        self._share_dialog_worker = self._run_share_dialog_open()

    def _share_dialog_publish_allowed(self, generation: int) -> bool:
        """True when the screen is live and `generation` is still current.

        Qodo #13: an unmount mid-listing (or a late worker body after a
        too-late cancellation) must not publish the dialog or fire error
        notifies onto an app this screen no longer belongs to.
        """
        return (
            not self._chatbook_unmounted and generation == self._share_dialog_generation
        )

    @work(exclusive=True, thread=True, group="artifacts-share-dialog")
    def _run_share_dialog_open(self) -> None:
        generation = self._share_dialog_generation
        service = getattr(self.app_instance, "local_chatbook_service", None)
        if service is None:
            if self._share_dialog_publish_allowed(generation):
                self.app.call_from_thread(self._notify, CHATBOOK_SERVICE_ERROR_COPY)
            return
        try:
            records = asyncio.run(service.list_chatbooks(limit=1000))
        except Exception as exc:
            logger.warning(f"Artifact share: listing chatbooks failed: {exc}")
            if self._share_dialog_publish_allowed(generation):
                self.app.call_from_thread(self._notify, CHATBOOK_SERVICE_ERROR_COPY)
            return
        controller = getattr(self.app_instance, "artifact_share_controller", None)
        notice = None
        if controller is not None and controller.status is not None:
            notice = "A share is already running; starting a new one will stop it."
        if not self._share_dialog_publish_allowed(generation):
            return
        from .artifact_share_dialog import ArtifactShareDialog

        dialog = ArtifactShareDialog(records, active_share_notice=notice)
        self.app.call_from_thread(
            self.app.push_screen, dialog, self._on_share_dialog_result
        )

    def _on_share_dialog_result(self, result: object) -> None:
        if not isinstance(result, dict):
            return
        self._start_share(result)

    @work(exclusive=True, thread=True, group="artifacts-share-start")
    def _start_share(self, options: dict) -> None:
        from ...Web_Server.artifact_share import ArtifactShareError

        controller = getattr(self.app_instance, "artifact_share_controller", None)
        if controller is None:
            self.app.call_from_thread(
                self._notify,
                "Artifact sharing is unavailable in this session.",
                "error",
            )
            return
        try:
            status = controller.start_share(
                records=options["selected_records"],
                share_name=options["share_name"],
                username=options.get("username") or None,
                password=options.get("password") or None,
                bind=options["bind"],
                port=options["port"],
            )
        except ArtifactShareError as exc:
            self.app.call_from_thread(self._notify, f"Sharing failed: {exc}", "error")
            self.app.call_from_thread(self._render_share_banner)
            return
        url = status.urls[-1] if status.urls else "the assigned port"
        self.app.call_from_thread(
            self._notify, f"Sharing {status.artifact_count} artifact(s) at {url}"
        )
        self.app.call_from_thread(self._render_share_banner)

    @on(Button.Pressed, "#artifacts-share-stop")
    def stop_artifact_share(self, event: Button.Pressed) -> None:
        event.stop()
        self._stop_share()

    @work(exclusive=True, thread=True, group="artifacts-share-stop")
    def _stop_share(self) -> None:
        controller = getattr(self.app_instance, "artifact_share_controller", None)
        if controller is None:
            return
        controller.stop_share()
        self.app.call_from_thread(self._notify, "Stopped sharing artifacts.")
        self.app.call_from_thread(self._render_share_banner)

    def _render_share_banner(self) -> None:
        try:
            banner = self.query_one("#artifacts-share-status", Static)
            stop_button = self.query_one("#artifacts-share-stop", Button)
        except Exception:  # screen not composed yet
            return
        controller = getattr(self.app_instance, "artifact_share_controller", None)
        status: ShareStatus | None = getattr(controller, "status", None)
        if status is None:
            banner.update("")
            stop_button.display = False
            return
        urls = "  ·  ".join(status.urls)
        banner.update(
            f"Sharing {status.artifact_count} artifact(s) as '{status.share_name}': {urls}"
        )
        stop_button.display = True

    @on(Button.Pressed, "#artifacts-use-in-console")
    def use_in_console(self, event: Button.Pressed) -> None:
        event.stop()
        launch_kwargs = self._latest_chatbook_console_launch
        if launch_kwargs is None:
            self.app_instance.notify(
                self._blocked_chatbook_recovery_state.disabled_tooltip,
                severity="warning",
            )
            return
        open_in_console = getattr(self.app_instance, "open_console_for_live_work", None)
        if not callable(open_in_console):
            self.app_instance.notify(
                "Console launch is unavailable for Artifacts in this runtime.",
                severity="warning",
            )
            return
        open_in_console(**launch_kwargs)

    @on(Button.Pressed, "#artifacts-open-watchlists")
    def open_watchlists(self) -> None:
        """Navigate to the Watchlists destination screen."""
        self.post_message(NavigateToScreen("watchlists_collections"))

    @on(Button.Pressed, "#artifacts-report-preview-clear")
    def clear_report_preview(self, event: Button.Pressed) -> None:
        """Clear the previewed report and restore the previous pane content.

        Args:
            event: The clear-button press.
        """
        event.stop()
        self._report_preview_generation += 1  # invalidate any in-flight load
        self._previewed_report = None
        self.refresh(recompose=True)

    # --- TASK-21514: keeping a previewed report into ChaChaNotes ------------
    #
    # `briefing_keep.keep_briefing` is the one writer for
    # `kept_briefings`/`kept_scripts`; this handler is mount wiring around
    # it, copied from the Watchlists screen's own Keep trio (guard claimed
    # in the sync handler BEFORE `run_worker`; `asyncio.to_thread` for the
    # blocking cross-DB call; `KeepRefused` surfaces verbatim as a warning;
    # success distinguishes created vs re-keep).

    @on(Button.Pressed, "#artifacts-report-keep")
    def keep_previewed_report(self, event: Button.Pressed) -> None:
        """Keep the previewed report into the library (ChaChaNotes).

        Args:
            event: The Keep-button press.
        """
        event.stop()
        report = self._previewed_report
        subs_db = getattr(self.app_instance, "subscriptions_db", None)
        chacha_db = getattr(self.app_instance, "chachanotes_db", None)
        if report is None or not self._previewed_report_complete:
            self._notify("View a completed report to keep it.", severity="warning")
            return
        if subs_db is None or chacha_db is None:
            self._notify(
                "Keeping is unavailable in this runtime: no library database.",
                severity="warning",
            )
            return
        if self._keep_in_flight:
            self._notify(
                "A keep is already in progress. Nothing else was started.",
                severity="warning",
            )
            return
        self._keep_in_flight = True
        self.run_worker(
            self._keep_report(subs_db, chacha_db, report["id"]),
            group="artifacts-report-keep",
        )

    async def _keep_report(
        self, subs_db: Any, chacha_db: Any, briefing_id: int
    ) -> None:
        """Worker body: keep, toast honestly, then refresh the badges."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        try:
            try:
                result = await asyncio.to_thread(
                    run_finite_local_worker,
                    keep_briefing, subs_db, chacha_db, briefing_id, origin="manual"
                )
            except KeepRefused as exc:
                self._notify(str(exc), severity="warning")
                return
            except Exception as exc:  # noqa: BLE001 - a worker crash exits the app
                logger.warning(
                    "Keep failed for report {} (exception_category={}).",
                    briefing_id,
                    type(exc).__name__,
                )
                self._notify(
                    "Could not keep this report: the database could not be "
                    "reached. Nothing was recorded.",
                    severity="error",
                )
                return
            scripts_added = result["scripts_added"]
            if result["created"]:
                message = f"Kept with {scripts_added} scripts"
            else:
                message = f"Already kept — added {scripts_added} new scripts"
            self._notify(message)
            previewed = self._previewed_report
            if previewed is not None and previewed.get("id") == briefing_id:
                previewed["kept"] = True
        finally:
            self._keep_in_flight = False
            if self.is_attached:
                # Refresh so the row badge flips in place beside the toast.
                self._start_daily_reports_refresh()

    # --- TASK-21514: exporting the previewed report as Markdown -------------

    @on(Button.Pressed, "#artifacts-report-export")
    def export_previewed_report(self, event: Button.Pressed) -> None:
        """Export the previewed report as a Markdown file.

        Args:
            event: The Export-button press.
        """
        event.stop()
        report = self._previewed_report
        if report is None or not self._previewed_report_complete:
            self._notify("View a completed report to export it.", severity="warning")
            return
        if self._report_export_in_flight:
            self._notify(
                "An export is already in progress. Nothing else was started.",
                severity="warning",
            )
            return
        self._report_export_in_flight = True
        self.run_worker(
            self._push_report_export_dialog(dict(report)),
            group="artifacts-report-export",
        )

    async def _push_report_export_dialog(self, report: dict[str, Any]) -> None:
        """Push the vendored `FileSave` picker seeded with a safe filename.

        Copy of the Watchlists screen's `_push_export_briefing_dialog`
        shape: the `pushed` sentinel distinguishes "never reached the
        callback" from "did", so the in-flight guard is re-armed on every
        path that did not hand control to the dialog's callback.
        """
        pushed = False
        try:
            watchlist_name = str(
                report.get("watchlist_name")
                or f"Watchlist {report.get('watchlist_id')}"
            )
            enriched = {**report, "watchlist_name": watchlist_name}
            default_filename = default_briefing_filename(
                enriched, watchlist_name=watchlist_name
            )
            await self.app.push_screen(
                FileSave(
                    location=str(Path.home()),
                    title="Export Daily Report as Markdown",
                    default_file=default_filename,
                ),
                callback=lambda path: self._write_report_export_file(path, enriched),
            )
            pushed = True
        except Exception as exc:  # noqa: BLE001 - a worker crash exits the app
            logger.warning(
                "Failed to open the report export dialog (exception_category={}).",
                type(exc).__name__,
            )
            self._notify("Could not open the export dialog.", severity="error")
        finally:
            if not pushed:
                self._report_export_in_flight = False

    async def _write_report_export_file(
        self, selected_path: Path | None, report: Mapping[str, Any]
    ) -> None:
        """Validate the chosen path, build the document, write it off-loop.

        Copy of the Watchlists screen's `_write_briefing_export_file`
        shape: validate (`validate_path_simple`, never the private-path
        helpers -- the destination is the user's own folder), build
        (`briefing_markdown_document`, which refuses a blank body), write in
        `asyncio.to_thread`, honest toasts each way, guard cleared in
        `finally` on every exit path.
        """
        try:
            if not selected_path:
                self._notify("Report export cancelled.")
                return
            try:
                validated_path = validate_path_simple(
                    Path(selected_path), require_exists=False
                )
            except ValueError as exc:
                logger.warning(
                    "Rejected report export path (exception_category={}).",
                    type(exc).__name__,
                )
                self._notify(f"Rejected export path: {exc}", severity="warning")
                return
            try:
                from ...Subscriptions.radar_briefing import refresh_for_export

                current = await refresh_for_export(
                    getattr(self.app_instance, "subscriptions_db", None), report
                )
                document = briefing_markdown_document(current)
            except BriefingExportError as exc:
                self._notify(str(exc), severity="warning")
                return
            try:
                await asyncio.to_thread(
                    validated_path.write_text, document, encoding="utf-8"
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - encode errors are plausible here
                logger.warning(
                    "Report export write failed (exception_category={}).",
                    type(exc).__name__,
                )
                self._notify(
                    f"Error exporting report: {type(exc).__name__}",
                    severity="error",
                )
                return
            self._notify(f"Report exported successfully to {validated_path.name}")
        finally:
            self._report_export_in_flight = False

    @on(Button.Pressed, "#artifacts-daily-report-demo")
    def start_daily_report_demo(self) -> None:
        """Start the wired Daily Report demo from the empty-state CTA."""
        service = getattr(self.app_instance, "daily_report_demo_service", None)
        if service is None:
            self.app_instance.notify(
                "The Daily Report demo is unavailable in this runtime.",
                severity="warning",
            )
            return
        self.run_worker(
            self._run_daily_report_demo(service),
            exclusive=True,
            group="artifacts-daily-report-demo",
        )

    async def _run_daily_report_demo(self, service: Any) -> None:
        """Start the app-owned demo task, then refresh on start AND on finish.

        Qodo #10: the demo itself runs as a SERVICE-owned task
        (`run_demo_detached`), never inside this screen worker -- Textual
        cancels a widget's workers on unmount, which used to kill the
        orchestration mid-flight after its persistent seed state had already
        committed. The worker only starts the task and refreshes; stage and
        completion notifications arrive through the dispatch service.

        Qodo #5 (PR #2460 review): the detached task runs for minutes, so the
        immediate refresh below only shows the freshly-seeded `generating`
        row. Without a completion refresh, a retry that SUCCEEDS while
        Artifacts stays open left the stale `failed` row and its retry CTA on
        screen until an unrelated refresh or a screen resume fired. Attaching
        a done-callback to the returned task closes that: it re-reads the rows
        on the event loop when the demo terminates (guarded by `is_attached`).
        """
        task = None
        try:
            task = service.run_demo_detached()
        except Exception:  # noqa: BLE001 - a worker crash exits the app
            logger.warning("Daily report demo failed to start")
            self.app_instance.notify(
                "The Daily Report demo failed unexpectedly.",
                severity="error",
            )
        finally:
            # `run_demo_detached` returns None when a demo is already running;
            # only a real task carries a completion to refresh on.
            if task is not None:
                task.add_done_callback(self._on_demo_task_done)
            if self.is_attached:
                self._start_daily_reports_refresh()

    def _on_demo_task_done(self, _task: Any) -> None:
        """Refresh the Reports rows when the detached demo task terminates.

        Runs on the event loop (asyncio done-callback), the same thread
        Textual drives, so the refresh is dispatched directly. A screen that
        unmounted mid-demo must not recompose, hence the `is_attached` guard.
        """
        if not self.is_attached:
            return
        self._start_daily_reports_refresh()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Dynamic-id dispatch for per-report Play/View/Open buttons.

        `@on` selectors cannot express the `artifacts-report-*-{id}` family,
        so prefix-match here; unrelated buttons fall through untouched.

        Args:
            event: The button press; stopped only on a recognized prefix,
                so unrelated buttons keep bubbling untouched.
        """
        button_id = event.button.id or ""
        if button_id.startswith("artifacts-report-open-"):
            # Deep-link to the owning watchlist's artifacts pane in
            # Watchlists. Post-only: the Watchlists screen's
            # `apply_navigation_context` resolves the owning watchlist and
            # selects the briefing from these context keys (the same
            # receipt the Console's watchlists operation cards post).
            event.stop()
            try:
                briefing_id = int(button_id.rsplit("-", 1)[-1])
            except ValueError:
                return
            self.post_message(
                NavigateToScreen(
                    TAB_WATCHLISTS_COLLECTIONS,
                    screen_context={
                        WATCHLISTS_NAV_CONTEXT_SECTION: "artifacts",
                        WATCHLISTS_NAV_CONTEXT_BACKEND: "local",
                        WATCHLISTS_NAV_CONTEXT_BRIEFING_ID: (
                            f"local:briefing:{briefing_id}"
                        ),
                    },
                )
            )
            return
        if button_id.startswith("artifacts-report-view-"):
            event.stop()
            try:
                briefing_id = int(button_id.rsplit("-", 1)[-1])
            except ValueError:
                return
            self._start_report_preview(briefing_id)
            return
        if not button_id.startswith("artifacts-report-play-"):
            return
        event.stop()
        try:
            briefing_id = int(button_id.rsplit("-", 1)[-1])
        except ValueError:
            return
        report = next(
            (r for r in self._daily_reports if r.get("id") == briefing_id), None
        )
        if report is None or not report.get("has_audio"):
            return
        attempt = self._file_output.begin(
            self.app, self.app.audio_output.begin_intent()
        )
        source = self.app_instance.subscriptions_db
        raw = report.get("audio_file_path")
        # TASK-39040: on dev this press trusted the row the refresh cached and
        # played `validate_path_simple`'s UNRESOLVED path, which the player
        # opens against the working directory. Like the Library player, play
        # only the RESOLVED path `validate_path` confines to
        # `briefing_audio_dir()`: links are followed, a relative row means the
        # audio folder, and the absolute result can never be read as a player
        # option. `redact_paths` keeps the row's path out of the log.
        try:
            path = validate_path(
                str(report["audio_file_path"]),
                briefing_audio_dir(),
                redact_paths=True,
            )
        except ValueError:
            self.app_instance.notify(
                "This report's audio is not in the app's audio folder, "
                "so it was not played.",
                severity="warning",
                markup=False,
            )
            return
        if not path.is_file():
            self.app_instance.notify(
                "This audio file no longer exists on disk.", severity="warning"
            )
            return

        def current() -> bool:
            return (
                self.is_attached
                and (self.app.screen is self or self._file_output.confirming())
                and self.app_instance.subscriptions_db is source
                and any(
                    r.get("id") == briefing_id
                    and r.get("has_audio")
                    and r.get("audio_file_path") == raw
                    for r in self._daily_reports
                )
            )

        self.run_worker(
            self._file_output.play(attempt, path, "Daily report", current),
            group="artifacts-report-play",
        )
