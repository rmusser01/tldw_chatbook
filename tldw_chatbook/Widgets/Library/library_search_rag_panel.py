"""Textual widget for Library-native Search/RAG."""

from __future__ import annotations

import sys
import time
from decimal import Decimal

from loguru import logger
from tldw_chatbook.Utils.input_validation import escape_markup

from textual import events, on
from textual.app import ComposeResult
from textual.containers import Horizontal, HorizontalGroup, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.errors import NoWidget
from textual.geometry import Size
from textual.widgets import Button, Collapsible, Static
from textual.widget import Widget

from ...Chat.cost_display import build_provenance_line
from ...LLM_Calls.pricing_catalog import get_pricing_catalog
from ...Library.library_rag_answer_service import (
    ANSWER_STATUS_ABSTAINED,
    ANSWER_STATUS_FAILED,
    ANSWER_STATUS_NO_EVIDENCE,
    ANSWER_STATUS_READY,
    LibraryRagAnswer,
)
from ...Library.library_rag_state import (
    LIBRARY_RAG_SCOPE_TOGGLE_SOURCE_TYPES,
    LibraryRagPanelState,
    LibraryRagQueryState,
    LibraryRagResultRow,
    LibraryRagScopeState,
    LibraryRagSourceOption,
    library_rag_answer_display_text,
    library_rag_empty_state_quiet_copy,
    library_rag_history_row_fills,
    library_rag_paid_mode_notice,
    library_rag_query_looks_like_question,
    library_rag_score_suffix,
    library_rag_scope_summary,
    searching_status_line,
)
from ...Library.library_rechunk_service import (
    RECHUNK_SLOT,
    bulk_rag_slot_in_flight,
)
from ...Library.library_shell_state import (
    LIBRARY_GLYPH_SELECTED,
    LIBRARY_GLYPH_UNSELECTED,
)
from .library_rail import SelectAllOnFocusingClickInput
from .library_rechunk_run import LibraryRechunkRun, get_library_rechunk_run


from tldw_chatbook.Widgets.Library.library_canvas_sync import (
    PostRecomposeCallback,
)


#: TASK-34000.34 L-13 (AC#1): the switch a question-shaped Search miss offers.
LIBRARY_RAG_ASK_AS_ANSWER_ID = "library-rag-ask-as-answer"
#: Its tooltip, by whether RAG Answer could ask once the user presses Run
#: (fix round 1, review Minor 3: no promise of a send a missing provider blocks).
LIBRARY_RAG_ASK_AS_ANSWER_TOOLTIP = (
    "Switches to RAG Answer and keeps your question. "
    "Nothing is sent until you press Run."
)
LIBRARY_RAG_ASK_AS_ANSWER_NO_PROVIDER_TOOLTIP = (
    "Switches to RAG Answer and keeps your question. "
    "RAG Answer needs a provider first."
)


class LibraryRagLandingButton(Button):
    """A Button whose press may land focus on Run, and which knows how it
    was pressed (TASK-34000.34 L-13 fix round 3).

    "Ask as RAG Answer" and the Recent searches rows land on Run (or the
    query box), and that landing scrolls the panel. After a POINTER press it
    can put another panel button -- Run itself, a Sources toggle -- under the
    pointer, so the controller stamps pointer landings on the panel
    (`LibrarySearchRagPanel.note_pointer_landing`). Pointer vs keyboard comes
    from the press's own event, never from timing: a Click reaches `on_click`
    before `Button._on_click` presses (Textual walks the MRO), and Enter
    reaches `action_press`.
    """

    #: Whether the last press came from a Click. The controller reads it
    #: through `take_pointer_press`, which also resets it.
    pressed_by_pointer: bool = False

    def on_click(self, event: events.Click) -> None:
        """Mark the press `Button._on_click` is about to make as a pointer one."""
        self.pressed_by_pointer = True

    def action_press(self) -> None:
        """Press from the keyboard binding: not a pointer press."""
        self.pressed_by_pointer = False
        super().action_press()

    def take_pointer_press(self) -> bool:
        """Return whether the press being handled came from the pointer, and reset.

        A Click sets the flag (`on_click`); the Enter binding (`action_press`)
        and this read clear it. A programmatic `press()` changes nothing, so
        it reads True only when an unread Click came before it: one that
        Button's 0.2 s `-active` flash swallowed without pressing.

        Returns:
            True for a Click; False for Enter, and for a programmatic
            `press()` with no unread Click before it.
        """
        pointer = self.pressed_by_pointer
        self.pressed_by_pointer = False
        return pointer


#: TASK-34000.34 L-13 (final review I1): the rail's two-step ask line.
LIBRARY_RAG_RAIL_ASK_PROMPT_ID = "library-rag-rail-ask-prompt"


def library_rag_rail_ask_prompt_text(query_state: LibraryRagQueryState) -> str:
    """Return the rail's second-Enter prompt (final review I1).

    Args:
        query_state: The query state the refused rail Enter would have run.

    Returns:
        "Press Enter again to ask <model>" -- the provider when no model is
        named. Shown with `markup=False`, so a bracketed name is literal.
    """
    target = query_state.ready_answer_model or query_state.ready_answer_provider
    return f"Press Enter again to ask {target}"


#: TASK-34000.34 L-13 (AC#2): the query box says what the current mode does.
LIBRARY_RAG_SEARCH_PLACEHOLDER = "Words to find in Library sources"
LIBRARY_RAG_ANSWER_PLACEHOLDER = "Ask a question about Library sources"


def library_rag_query_placeholder(state: LibraryRagPanelState) -> str:
    """Return the query box placeholder for the current mode (AC#2).

    The old single "Ask or search Library sources" invited a question in
    Search mode, where every word must match. Every mode change recomposes
    the panel, so compose time is the only place this is read.

    Args:
        state: Current Library Search/RAG panel display state.

    Returns:
        The Search or the RAG Answer placeholder.
    """
    return (
        LIBRARY_RAG_SEARCH_PLACEHOLDER
        if state.query_state.mode == "search"
        else LIBRARY_RAG_ANSWER_PLACEHOLDER
    )


#: TASK-34000.34 L-13: the clock a pointer landing's stamp is taken on. It is
#: the clock Textual stamps every event's `time` with (perf_counter on
#: Windows, monotonic elsewhere), mirrored with public `time` functions, so a
#: stamp and a release's `MouseUp.time` compare directly; a test pins the two
#: together. A module attribute, so tests drive it by hand instead of sleeping
#: across `App.CLICK_CHAIN_TIME_THRESHOLD`.
_landing_clock = time.perf_counter if sys.platform == "win32" else time.monotonic


class LibrarySearchRagPanel(PostRecomposeCallback, VerticalScroll):
    """Display the source scope, query controls, and evidence results."""

    #: Stable id for the legacy-chunk report line (task-12, spec §10.1) --
    #: named here so Task 13's re-chunk control can find its sibling.
    LEGACY_CHUNK_REPORT_LINE_ID = "library-rag-legacy-chunk-line"

    #: Stable ids for task-13's re-chunk control + its summary line
    #: (spec §10.2-§10.3).
    RECHUNK_BUTTON_ID = "library-rag-rechunk-legacy"
    RECHUNK_SUMMARY_ID = "library-rag-rechunk-summary"

    def __init__(self, state: LibraryRagPanelState, **kwargs) -> None:
        super().__init__(**kwargs)
        self.state = state
        # task-12 (spec §10.1): cached copy of the legacy-chunk report line
        # fetched off the mount path. Compose re-reads this cache on every
        # rebuild (the ingest canvas's template-name cache pattern), so the
        # fetched line survives `sync_state` recomposes without re-querying.
        self._legacy_chunk_report: str = ""
        self._panel_size: Size | None = None
        # TASK-34000.34 L-13 (final review C1): the stray-press guard's state.
        # The last pointer landing on Run or the query box as `(landed_at,
        # target_id)`; the last pointer release as `(widget it landed on,
        # its MouseUp.time)`; and the verdict already given for the press
        # being dispatched.
        self._pointer_landing: tuple[float, str] | None = None
        self._last_pointer_release: tuple[Widget | None, float] | None = None
        self._press_verdict: tuple[Button.Pressed, bool] | None = None

    def sync_state(self, state: LibraryRagPanelState) -> None:
        """Rebuild only this mounted Search/RAG panel from ``state``.

        Args:
            state: Complete Search/RAG controls and results state to render.
        """
        self.preserve_same_id_focus_after_recompose()
        self.state = state
        self.refresh(recompose=True)

    @property
    def pointer_landing(self) -> tuple[float, str] | None:
        """The open pointer-landing stamp, `(landed_at, target_id)`, or None."""
        return self._pointer_landing

    def note_pointer_landing(self, target_id: str | None) -> None:
        """Stamp a landing on Run or the query box (`None`: a keyboard landing).

        The newest landing decides, so a keyboard landing clears an older
        pointer stamp.

        Args:
            target_id: The id the pointer landing focused, or None.
        """
        self._pointer_landing = (
            (_landing_clock(), target_id) if target_id else None
        )

    def on_mouse_up(self, event: events.MouseUp) -> None:
        """Remember what the pointer was released on, and when.

        A MouseUp bubbles here from the button under the pointer before that
        button's Click becomes a `Button.Pressed`, so the guard can tell a
        pointer press from a keyboard one by the press's own release. The
        widget is hit-tested at the release's screen offset -- the same test
        the App makes to turn a release into a Click -- because the event's
        own `widget` is whatever its creator put there (None from a driver).
        The release's `time` is when the App forwarded it, before its Click
        was made, so the guard can time the window from the release instead
        of from when the press is handled (final re-review N1).
        """
        try:
            released_on, _ = self.screen.get_widget_at(*event.screen_offset)
        except NoWidget:
            released_on = None
        self._last_pointer_release = (released_on, event.time)

    def on_key(self, event: events.Key) -> None:
        """Keyboard input closes the stray-press window (fix round 2).

        Only reads the key: it is never stopped or consumed here.
        """
        self._pointer_landing = None

    @on(Button.Pressed)
    def _absorb_stray_press_after_pointer_landing(
        self, event: Button.Pressed
    ) -> None:
        """Stop a double-click's stray second click before any handler runs.

        Every panel button's press bubbles through here on its way to the
        screen's routes, so one check covers Run, the mode toggle, Sources,
        the evidence cards, Recent searches and the rest. The panel's own two
        handlers (re-chunk, provider settings) ask the same verdict.
        """
        if self._stray_press_absorbed(event):
            event.stop()
            event.prevent_default()

    def _stray_press_absorbed(self, event: Button.Pressed) -> bool:
        """Whether this press is a double-click's stray second click.

        TASK-34000.34 L-13 (fix round 3; final review C1). A pointer landing
        on Run or the query box ("Ask as RAG Answer", a Recent searches row)
        scrolls the panel by a fixed amount, so whatever the pointer was on
        is replaced by content at a fixed offset -- at common sizes that is
        Run itself, and a double-click's second click then asked a paid
        model; elsewhere it was a Sources toggle. Every POINTER press on any
        panel button within `App.CLICK_CHAIN_TIME_THRESHOLD` of the landing
        is ignored -- a triple-click's third click too -- and focus goes back
        to the landing target. The interval is timed from the press's own
        release (`MouseUp.time`), not from when the press is handled, so a
        loop that stalls in between cannot let a stray press through. The
        window closes only when it expires or on keyboard input (a keyboard
        press here, or a key `on_key` sees). Pointer vs keyboard comes from
        the press's own release (`on_mouse_up`), never timing: Enter on Run
        right after a landing is the user's own ask.

        One verdict per press, so the panel's own handlers can ask again.

        Args:
            event: The press being dispatched.

        Returns:
            True when the press must be ignored.
        """
        verdict = self._press_verdict
        if verdict is not None and verdict[0] is event:
            return verdict[1]
        release = self._last_pointer_release
        self._last_pointer_release = None
        pointer = release is not None and release[0] is event.button
        absorbed = False
        stamp = self._pointer_landing
        if stamp is not None:
            landed_at, target_id = stamp
            if (
                pointer
                and release[1] - landed_at <= self.app.CLICK_CHAIN_TIME_THRESHOLD
            ):
                # Every pointer press inside it, not only the first: a
                # triple-click's third click is just as stray (fix round 2).
                absorbed = True
                self._hand_focus_back(target_id, event.button)
            else:
                # The window closes on its expiry, or on keyboard input.
                self._pointer_landing = None
        self._press_verdict = (event, absorbed)
        return absorbed

    def _hand_focus_back(self, target_id: str, button: Widget) -> None:
        """Give focus back to the landing target after an absorbed press.

        Guarded: only while the stray press's own MouseDown (or nothing)
        holds focus, only onto a target that is still here and focusable,
        and not at all when the target already has it (a stray click on Run).

        Args:
            target_id: The id the landing focused.
            button: The absorbed press's button.
        """
        focused = self.screen.focused
        if focused is not None and focused is not button:
            return
        for target in self.query(f"#{target_id}"):
            if target.focusable and target is not focused:
                self.screen.set_focus(target, scroll_visible=False)

    def on_resize(self, event: events.Resize) -> None:
        """Keep the current keyboard control visible after text reflows."""
        self.call_after_refresh(self._reveal_focused_control)
        # Resize also arrives when only the content grew. Re-anchoring then
        # would scroll away what a rail Enter just revealed (the paid line).
        previous, self._panel_size = self._panel_size, event.size
        if previous not in (None, event.size) and self._rail_search_has_focus():
            self.call_after_refresh(self._reanchor_evidence)

    def _rail_search_has_focus(self) -> bool:
        return getattr(self.screen.focused, "id", None) == "library-search-input"

    def _reanchor_evidence(self) -> None:
        """Keep the evidence in view when the rail held focus as the size changed.

        Not when focus reached the rail later: that offset is the user's.
        """
        if not self.is_attached or not self._rail_search_has_focus():
            return
        if self.query(
            "#library-rag-results-count-line, #library-rag-empty-state, "
            "#library-rag-service-error"
        ):
            self.scroll_to_widget(
                self.query_one("#library-rag-results-heading"),
                animate=False,
                immediate=True,
                top=True,
            )

    def reveal_heading_and_first_line(
        self, heading: Widget, body: Widget, *, passes: int = 3
    ) -> None:
        """Bring `heading` and `body`'s first line into view, focus first.

        TASK-34000.34 (AC#5; final-review fix round 2). A landed Answer was
        only ever in view by layout: with focus in the query box at 80x24
        the heading sat on the panel's last row and the answer's first line
        one row below the fold, though both fit beside the box. This scrolls
        the least distance that paints the heading through the body's first
        content line, and only when a focused panel control stays painted
        too; when both cannot fit, focus wins (TASK-32751).

        It reads painted regions, and the first pass can see a layout that is
        not final yet: under load (1 run in about 80) it scrolled +2 off a
        stale frame and clipped the focused query box. So it re-decides on
        the next painted layouts, `passes` times in all, each after a
        refresh; a pass that finds everything in place changes nothing.

        Args:
            heading: The region's heading.
            body: The widget whose first content line must show.
            passes: How many painted layouts to decide on (this one included).
        """
        if not (self.is_attached and heading.is_attached and body.is_attached):
            return
        if passes > 1:
            self.call_after_refresh(
                self.reveal_heading_and_first_line, heading, body, passes=passes - 1
            )
        viewport = self.scrollable_content_region
        top = heading.region.y
        bottom = body.content_region.y + 1
        focused = self.screen.focused
        if focused is not None and self in focused.ancestors:
            top = min(top, focused.region.y)
            bottom = max(bottom, focused.region.bottom)
        if bottom - top > viewport.height:
            return
        if top < viewport.y:
            delta = top - viewport.y
        elif bottom > viewport.bottom:
            delta = bottom - viewport.bottom
        else:
            return
        self.scroll_to(y=self.scroll_y + delta, animate=False, immediate=True)

    def _reveal_focused_control(self) -> None:
        """Reveal live panel focus without restoring an older focus choice."""
        if not self.is_attached:
            return
        focused = self.screen.focused
        if focused is not None and self in focused.ancestors:
            self.scroll_to(y=self.scroll_y, animate=False, immediate=True)
            focused.scroll_visible(animate=False, immediate=True)

    @on(Button.Pressed, "#library-rag-jump")
    def _jump_to_evidence(self, event: Button.Pressed) -> None:
        """Move to the first live card only on explicit request."""
        event.stop()
        if self._stray_press_absorbed(event):
            return
        for card in self.query(".library-rag-result-card"):
            card.focus()
            break

    def sync_results_heading(self, state: LibraryRagPanelState) -> None:
        """Update the Evidence heading and the jump to it beside the query."""
        self.query_one("#library-rag-results-heading", Static).update(
            results_heading_text(state)
        )
        jump = self.query_one("#library-rag-jump", Button)
        jump.display = bool(state.results)
        if state.results:
            jump.label = _jump_label(state)

    def on_show(self) -> None:
        """Fetch the legacy-chunk report once the canvas is actually visible.

        (task-12, spec §10.1) The report is sourced through the app's
        ``rag_admin_scope_service`` -- the ``rag.admin.observe.local``
        action -- scheduled OFF the mount path into a worker (mount-time DB
        populate is the documented "(0) count" trap; the ingest canvas's
        template picker established this exact shape). The Library screen
        remounts this canvas on every destination switch, so each visit
        re-queries: a re-chunk (Task 13) or new ingest is reflected the
        next time the user lands here.
        """
        self._request_legacy_chunk_report_refresh()

    def _request_legacy_chunk_report_refresh(self) -> None:
        """Schedule the legacy-chunk report fetch worker (once per show)."""
        try:
            self.run_worker(
                self._fetch_legacy_chunk_report(),
                group="library-rag-legacy-chunk-report",
                exclusive=True,
            )
        except Exception:
            # A worker-scheduling failure must never break the canvas.
            return

    async def _fetch_legacy_chunk_report(self) -> None:
        """Query the legacy-chunk report line via the scope service.

        TASK-21126: this is an ASYNC worker, so "off the mount path" is not
        the same as "off the event loop" — until that task the scope
        service evaluated the local backend's synchronous
        ``get_template_diagnostics`` (and with it the legacy-chunk census
        SELECT) inline here, freezing the UI for the duration. The census
        now runs on a worker thread inside
        ``RAGAdminScopeService._call_off_loop``; this coroutine only awaits
        it. Keep it that way: any new work added here runs on the loop.

        Consumes ONLY the payload's ``legacy_chunk_report`` field. The same
        payload's ``capability`` / ``missing_methods`` / ``fallback_enabled``
        are HARDCODED upstream (spec §11 item 4) and never render here --
        surfacing them would be a fabricated health claim. Degrades quietly
        on every failure shape (missing service, policy denial, store
        error): the line simply stays omitted, which is also its honest
        empty state (omit-when-empty, spec §10.1 -- a clean library shows
        nothing rather than a zero).
        """
        service = getattr(self.app, "rag_admin_scope_service", None)
        get_diagnostics = getattr(service, "get_template_diagnostics", None)
        if not callable(get_diagnostics):
            return
        try:
            payload = await get_diagnostics(mode="local")
        except Exception:
            return
        report = str((payload or {}).get("legacy_chunk_report") or "").strip()
        self._legacy_chunk_report = report
        self._apply_legacy_chunk_report(report)

    def _apply_legacy_chunk_report(self, report: str) -> None:
        """Show/hide the mounted report line in place (no remove/mount).

        Plain ``Static.update()`` + a ``display`` flip -- the same
        yield-free class of write the screen's snapshot syncers use, so
        this can never interleave with the panel's other refresh callers.

        task-13: the re-chunk control rides the report's visibility -- it
        is offered exactly when there is something older-engine to re-chunk
        (a fully stamped library shows neither).
        """
        try:
            line = self.query_one(f"#{self.LEGACY_CHUNK_REPORT_LINE_ID}", Static)
        except NoMatches:
            # Mid-recompose: the cache is set, so the rebuild renders it.
            return
        line.update(report)
        line.display = bool(report)
        try:
            button = self.query_one(f"#{self.RECHUNK_BUTTON_ID}", Button)
        except NoMatches:
            return
        # Never hide the control mid-run: an in-flight re-chunk keeps its
        # button mounted (disabled) even if this refresh lands an empty
        # report -- the summary line still has to surface.
        button.display = bool(report) or bulk_rag_slot_in_flight(RECHUNK_SLOT)

    def _legacy_chunk_report_line(self) -> Static:
        """Build the report line ``Static`` (always mounted, display-gated).

        Always mounted and shown/hidden via ``display`` rather than
        conditionally composed -- an async-fetched, instance-cached line
        must never depend on a remove/mount racing the panel's recompose
        cycle. ``display = False`` removes it from the layout entirely, so
        omit-when-empty holds visually: no line, no reserved row.
        """
        line = Static(
            self._legacy_chunk_report,
            id=self.LEGACY_CHUNK_REPORT_LINE_ID,
            classes="library-rag-quiet-line",
            # Service-built copy, but interpolated from DB state -- render
            # literally, matching the panel's other quiet lines.
            markup=False,
        )
        line.display = bool(self._legacy_chunk_report)
        return line

    def _rechunk_action_children(self) -> list[Widget]:
        """The re-chunk control + its summary row (task-13, spec §10.2).

        The control shares the report line's visibility (both derive from
        the cached report): it is offered exactly when older-engine items
        exist, so a fully stamped library shows neither. App-session state
        preserves progress and receipts through child or panel replacement.
        """
        run = get_library_rechunk_run(self.app)
        shown = bool(self._legacy_chunk_report) or bulk_rag_slot_in_flight(RECHUNK_SLOT)
        button = Button(
            "Re-chunk older-engine items",
            id=self.RECHUNK_BUTTON_ID,
            classes="library-rag-recovery-action",
            disabled=run.running,
            tooltip=(
                "Re-chunk items persisted before the current chunking "
                "engine through the template-aware path, then re-index "
                "them. Runs cannot overlap a RAG index backfill."
            ),
        )
        button.display = shown
        summary = Static(
            run.summary,
            id=self.RECHUNK_SUMMARY_ID,
            classes="library-rag-quiet-line",
            # Counts plus service-built notes -- literal, never markup.
            markup=False,
        )
        summary.display = bool(run.summary)
        return [button, summary]

    @on(Button.Pressed, f"#{RECHUNK_BUTTON_ID}")
    def _handle_rechunk_legacy_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._stray_press_absorbed(event):
            return
        self._trigger_rechunk_legacy()

    @on(Button.Pressed, "#library-rag-open-provider-settings")
    def _handle_open_provider_settings(self, event: Button.Pressed) -> None:
        """Take the blocked user to the remedy the callout names (task-32236).

        The same deep-link the Personas readout gate uses (`personas_
        preview_controller.open_provider_settings`) -- a `NavigateToScreen`
        that bubbles to the app, not a second navigation path.
        """
        event.stop()
        if self._stray_press_absorbed(event):
            return
        from ...UI.Navigation.main_navigation import NavigateToScreen
        from ...state.settings_config_models import SettingsCategoryId

        self.post_message(
            NavigateToScreen(
                "settings", {"category": SettingsCategoryId.PROVIDERS_MODELS}
            )
        )

    @on(Button.Pressed, "#library-rag-open-rag-settings")
    def _handle_open_rag_settings(self, event: Button.Pressed) -> None:
        """Jump straight to Settings ▸ Library & RAG after retrieval failure (WF3-01)."""
        event.stop()
        if self._stray_press_absorbed(event):
            return
        from ...UI.Navigation.main_navigation import NavigateToScreen
        from ...state.settings_config_models import SettingsCategoryId

        self.post_message(
            NavigateToScreen(
                "settings", {"category": SettingsCategoryId.LIBRARY_RAG}
            )
        )

    def on_mount(self) -> None:
        run = get_library_rechunk_run(self.app)
        run.changed.subscribe(self, self._sync_rechunk_feedback, immediate=True)
        self._sync_rechunk_feedback(run)

    def on_unmount(self) -> None:
        get_library_rechunk_run(self.app).changed.unsubscribe(self)

    def _trigger_rechunk_legacy(self) -> None:
        """Start through the app-session owner, retaining the shared refusal guard."""
        get_library_rechunk_run(self.app).start()

    def _sync_rechunk_feedback(self, run: LibraryRechunkRun) -> None:
        """Render current session feedback only into this attached panel."""
        if not self.is_attached:
            return
        try:
            button = self.query_one(f"#{self.RECHUNK_BUTTON_ID}", Button)
            summary = self.query_one(f"#{self.RECHUNK_SUMMARY_ID}", Static)
        except NoMatches:
            # Compose reads the same app-owned state between child mounts.
            pass
        else:
            button.disabled = run.running
            button.display = bool(self._legacy_chunk_report) or bulk_rag_slot_in_flight(
                RECHUNK_SLOT
            )
            summary.update(run.summary)
            summary.display = bool(run.summary)
        if not run.running:
            self._request_legacy_chunk_report_refresh()

    def compose(self) -> ComposeResult:
        # task-2859 item 7: drop the "Library " prefix (this canvas already
        # lives inside the Library destination) and match the rail row's
        # own spaced "Search / RAG" (library_shell_state.py) -- the canvas
        # used to say "Library Search/RAG", disagreeing with the rail on
        # both the prefix and the slash spacing. NOT the same string as
        # the cross-app "Library Search/RAG" evidence-provenance label
        # (``OWNER_LIBRARY_RAG``/``source=`` on staged Console evidence) --
        # that vocabulary is deliberately unchanged here.
        yield Static(
            "Search / RAG",
            id="library-rag-panel-title",
            classes="destination-section",
            markup=False,
        )
        with Vertical(
            id="library-rag-query-controls",
            classes=_query_region_classes(self.state),
        ):
            yield Button(
                _mode_toggle_label(self.state),
                id="library-rag-mode-toggle",
                tooltip=_mode_toggle_tooltip(self.state),
            )
            # LIB-17: this box is prefilled with the last-run query on every
            # rebuild -- SelectAllOnFocusingClickInput extends the rail
            # search box's own click-select-all fix here so a click-then-
            # type on a stale query replaces it instead of inserting at the
            # click position.
            yield SelectAllOnFocusingClickInput(
                value=self.state.query_state.query,
                placeholder=library_rag_query_placeholder(self.state),
                id="library-rag-query-input",
            )
            for child in library_rag_query_status_children(self.state):
                yield child
            for child in _library_rag_retained_query_status_widgets(self.state):
                yield child
            # One row, so the jump's coming and going moves nothing below it.
            with HorizontalGroup(id="library-rag-run-row"):
                yield Button(
                    self.state.query_state.run_action.label,
                    id=self.state.query_state.run_action.widget_id,
                    disabled=not self.state.query_state.run_action.enabled,
                    tooltip=self.state.query_state.run_action.tooltip,
                )
                jump = Button(
                    _jump_label(self.state),
                    id="library-rag-jump",
                    classes="w-fill",
                    compact=True,
                )
                jump.display = bool(self.state.results)
                yield jump

        with Vertical(
            id="library-rag-source-scope",
            classes=_scope_region_classes(self.state),
        ):
            yield Static(
                "Sources",
                id="library-rag-scope-heading",
                classes="destination-section",
            )
            yield Static(
                _scope_summary(self.state),
                id="library-rag-scope-summary",
            )
            with Horizontal(id="library-rag-scope-toggles", classes="ds-toolbar"):
                for toggle in library_rag_scope_toggle_children(self.state):
                    yield toggle
            # task-12 (spec §10.0/§10.1): the legacy-chunk report line --
            # "Chunked by an older engine: N items" -- lives HERE, on the
            # Library RAG surface ADR-003 names as the owner (not Settings).
            # Sits after the source toggles because it describes the state
            # of those sources' chunk data. Task 13's "Re-chunk older-engine
            # items" control joins it here (its own worker group + the
            # §10.3 mutual in-flight guard -- never this fetch's group).
            yield self._legacy_chunk_report_line()
            yield from self._rechunk_action_children()
            for child in library_rag_scope_recovery_children(self.state):
                yield child

        # PR-3 Task 3: the Answer region is its own sibling here, BETWEEN
        # source-scope and results -- never yielded inside the
        # `#library-rag-results` block below. That block's own teardown/
        # remount loop (`LibraryScreen._refresh_library_rag_results_widgets`)
        # only ever touches ITS OWN children (it skips
        # `LIBRARY_RAG_RESULTS_STATIC_WIDGET_IDS`, tears down the rest, and
        # remounts from `library_rag_results_body_children`); an answer
        # region mounted inside it would be destroyed on every results
        # refresh. `library_rag_answer_children` returns `[]` (nothing
        # yielded) outside rag mode and before any answer/in-flight state
        # exists, so the idle and keyword-mode canvases are unaffected.
        for child in library_rag_answer_children(self.state):
            yield child

        with Vertical(id="library-rag-results", classes="library-rag-region"):
            yield Static(
                results_heading_text(self.state),
                id="library-rag-results-heading",
                classes="destination-section",
            )
            for child in library_rag_results_body_children(self.state):
                yield child

        # Below the results: a line above them costs a short terminal its
        # Answer or Evidence heading, and moves the source toggles.
        yield Static(
            _scope_note(self.state),
            id="library-rag-scope-note",
            classes="library-rag-quiet-line",
            markup=False,
        )

        with Collapsible(
            title="Recent searches",
            collapsed=self.state.history_collapsed,
            id="library-rag-history",
        ):
            for child in library_rag_history_children(self.state):
                yield child


def _scope_note(state: LibraryRagPanelState) -> str:
    """Say what the source toggles leave out, or how RAG Answer retrieves.

    Args:
        state: Current Library Search/RAG panel display state.

    Returns:
        One line: where the unsearched types live (Search), or the configured
        retrieval method (RAG Answer). Reading it starts nothing.
    """
    if state.query_state.mode != "rag":
        return (
            "For saved pages, skills or outputs, browse Collections, Skills "
            "or Artifacts."
        )
    try:
        from ...RAG_Search.simplified.active_config import (
            resolve_active_rag_search_mode,
        )

        mode = resolve_active_rag_search_mode()
    except Exception as error:
        logger.debug("Library retrieval profile unavailable ({})", type(error).__name__)
        mode = None
    method = {
        "plain": "keyword",
        "semantic": "semantic",
        "hybrid": "hybrid",
    }.get(mode, "unknown")
    return f"Retrieval profile · {method}"


def _jump_label(state: LibraryRagPanelState) -> str:
    if not state.results:
        return "Show evidence"
    count = len(state.results)
    noun = "match" if count == 1 else "matches"
    return f"{count} {noun} · Go to {state.results[0].display_title}"


def _scope_summary(state: LibraryRagPanelState) -> str:
    """Return the source scope line for the main Search/RAG work lane."""
    return library_rag_scope_summary(state.scope)


def scope_toggle_label(option: LibraryRagSourceOption) -> str:
    """Return a toggle Button's visible label for one scope source option.

    Public (RAG-27 fix-review): also imported by the screen's snapshot-
    driven in-place refresh (`LibraryScreen._sync_library_rag_scope_toggle_and_run_gate_widgets`)
    so a background ingest's fresh counts can update each toggle's ``(N)``
    suffix without going through `library_rag_scope_toggle_children`'s
    full Button rebuild (a mount/remove sequence unsafe to run
    concurrently with the other refresh callers -- see that method's
    docstring).
    """
    # WF3-05: distinguish 0-item empty sources from user-excluded ☐ sources
    # so ☐ unambiguously means an available source the user toggled off.
    if not option.available:
        return f"— {option.label} ({option.count})"
    # task-32235: these toggles are a selection the user makes, so they wear
    # the checkbox pair -- "○" is the disabled-action marker and nothing else.
    marker = LIBRARY_GLYPH_SELECTED if option.selected else LIBRARY_GLYPH_UNSELECTED
    return f"{marker} {option.label} ({option.count})"


def library_rag_scope_toggle_children(state: LibraryRagPanelState) -> list[Widget]:
    """Return one compact toggle `Button` per real source type (B2).

    Shared by the panel's own `compose()` and the screen's incremental
    refresh so both build identical toggles from the same state. Only
    `LIBRARY_RAG_SCOPE_TOGGLE_SOURCE_TYPES` (notes/media/conversations/prompts)
    get a toggle -- workspaces/collections have no retrieval seam of their own.

    TASK-34000.34 L-23: the four sit in ``#library-rag-scope-toggles``, a
    two-column grid (one row each, no gaps), so the toggles take two rows at
    every width.

    Args:
        state: Current Library Search/RAG panel display state.

    Returns:
        One toggle `Button` per real source type, disabled when that
    source's count is 0. Capture search remains inside Collections.
    """
    return [
        Button(
            scope_toggle_label(option),
            id=f"library-rag-scope-toggle-{option.source_type}",
            classes="library-rag-scope-toggle",
            disabled=not option.available,
            tooltip=f"Toggle {option.label} in the retrieval scope.",
            compact=True,
        )
        for option in state.scope.options
        if option.source_type in LIBRARY_RAG_SCOPE_TOGGLE_SOURCE_TYPES
    ]


def library_rag_scope_shows_recovery(scope: LibraryRagScopeState) -> bool:
    """True when the scope region should render its recovery dump + Import media.

    Only the genuinely-empty-library case (no sources available at all)
    gets the full recovery presentation; a user deselecting every scope
    toggle with sources still available is covered by the query region's
    quiet line instead (A1/B2) -- an Import media button would not fix
    that case.
    """
    return bool(scope.recovery_copy) and not scope.has_available_sources


def library_rag_scope_recovery_children(state: LibraryRagPanelState) -> list[Widget]:
    """Return the scope region's no-sources gate line + Import media button, or none.

    Shared by `compose()` and the screen's incremental refresh. The gate
    copy is `LIBRARY_RAG_NO_SOURCES_GATE_COPY` -- one quiet muted line, not
    the retired Unavailable/Why/Next/Recovery/Owner dump -- rendered with
    the same quiet-line styling as the query gate lines.
    """
    if not library_rag_scope_shows_recovery(state.scope):
        return []
    return [
        Static(
            state.scope.recovery_copy,
            id="library-rag-scope-recovery",
            classes="library-rag-quiet-line",
        ),
        Button(
            "Open Import media",
            id="library-rag-open-import-export",
            classes="library-rag-recovery-action",
            tooltip="Open Library Import media to add sources.",
        ),
    ]


#: Caution copy for a `ready` answer whose `citation_status` is not
#: `validated` but which carries no recovery copy of its own -- a state the
#: shipping validator never produces, kept because nothing enforces that
#: cross-module invariant here. Says only what is actually known (the
#: citations did not validate; check the evidence), never that they were
#: "verified".
LIBRARY_RAG_ANSWER_UNVALIDATED_CAUTION = (
    "This answer's citations did not validate against the staged evidence. "
    "Check the evidence rows below before relying on it."
)

#: Fallback for a `ready` answer whose escaped display text comes back empty
#: (fix-review I2). `library_rag_answer_display_text` returns `""` for
#: unsafe input -- its own docstring names an embedded `<script>` block as
#: the example, and that is plausible model output here: the model is
#: quoting HTML-ingested library evidence back at us. Without this
#: fallback, a `ready`/`validated` answer rendered an EMPTY headline
#: `Static` under "Citations resolve to staged evidence." -- a silent
#: omission wearing the panel's own trust note. Rendered in the same
#: caution register as `LIBRARY_RAG_ANSWER_UNVALIDATED_CAUTION`, not as the
#: headline answer text, because there is nothing safe to show as the
#: headline.
LIBRARY_RAG_ANSWER_UNSAFE_TEXT_FALLBACK = (
    "The answer could not be displayed safely — see the evidence rows below."
)


def library_rag_answer_children(state: LibraryRagPanelState) -> list[Widget]:
    """Return the Answer region (`Vertical#library-rag-answer`), or none (PR-3 Task 3).

    Rag mode's headline: the RAG Answer worker's grounded-answer outcome
    (Task 1's `LibraryRagAnswer`), rendered as its own region -- see the
    mount-point comment in `compose()` for why this must never be yielded
    inside `#library-rag-results`.

    Nothing renders in keyword (search) mode -- Task 1's answer service is
    never invoked there, and this checks `state.query_state.mode` directly
    rather than only `state.answer`, so a stale answer left over from a
    mode flip can never leak through either. Nothing renders before any
    query has run in rag mode either (`state.answer is None` and
    `state.retrieval_status != "answering"`): the idle canvas has nothing
    to say yet.

    Visual hierarchy (design call, PR-3 Task 3): the answer IS the headline
    of rag mode, so a clean `ready` answer renders as plain, unmuted
    "headline" text (`#library-rag-answer-text`, a raised card, styled in
    CSS) -- but `abstained`/`no_evidence`/`failed` are NOT errors, and
    render in the same `.library-rag-quiet-line` register this panel
    already uses elsewhere (RAG-29/33) for "nothing went wrong, there's
    just nothing to show". `failed` additionally gets a one-line retry
    HINT, not a bespoke retry Button: the Run button already re-triggers
    retrieval + answer generation on the next press (wired in PR-3 Task 4),
    so a second button doing the same thing would be redundant, not
    additive -- worse than no button at all.

    Carried ruling (Task 1 review): `status == "ready"` never renders as a
    clean answer without branching on `citation_status` first.
    `uncited`/`unverified` (in fact, anything other than the literal
    `"validated"`) shows `citation_recovery` -- or
    `LIBRARY_RAG_ANSWER_UNVALIDATED_CAUTION` when that copy is somehow
    empty -- in a bordered callout ABOVE the answer text: at least as
    prominent as the answer, not a footnote below it, since a
    plausible-looking wrong answer is the single most dangerous failure
    mode this feature exists to prevent. `validated` gets
    a neutral one-line note instead -- and that note, like every other
    string this module builds, never calls it "verified":
    `build_answer_citation_validation` only checks that a citation label
    RESOLVES to a staged reference, never that the cited snippet actually
    supports the claim.

    Fix-review (I2): a `ready` answer whose escaped display text comes back
    empty (`library_rag_answer_display_text` returns `""` for unsafe input,
    e.g. an embedded `<script>` block quoted from HTML-ingested evidence)
    renders `LIBRARY_RAG_ANSWER_UNSAFE_TEXT_FALLBACK` in the caution
    register instead of an empty headline `Static` -- and the citation note
    is suppressed in that case, `clean` or not, since there is nothing safe
    shown for it to vouch for.

    Paid-moment footer (PR-3 Task 3): every settled status except
    `no_evidence` (the one path where no provider call was ever attempted)
    gets a trailing `#library-rag-answer-provenance` line naming what the
    call actually cost -- provider, model, and either a real dollar figure
    or an honest "pricing unknown"/no-usage statement, built by
    `_answer_provenance_line` from Task 1's shared
    `Chat.cost_display.build_provenance_line` and Task 2's
    `answer.provider`/`model`/`usage`. It renders for `failed` too whenever
    a real, billable response was already parsed before the failure (Task
    2's fix round) -- a call that cost money says so even though it did
    not produce a usable answer.

    Args:
        state: Current Library Search/RAG panel display state.

    Returns:
        `[]` outside rag mode or when there is nothing to show yet;
        otherwise a single-element list holding the answer region.
    """
    if state.query_state.mode != "rag":
        return []

    heading = Static(
        "Answer", id="library-rag-answer-heading", classes="destination-section"
    )

    if state.retrieval_status == "answering":
        # PR-3 Task 3: the one moment this region has something true to say
        # about cost BEFORE the outcome (and its token usage) is even
        # known -- which provider is about to be billed. Names it whenever
        # the screen resolved one (`state.in_flight_answer_provider`);
        # falls back to the pre-existing generic line when it did not
        # (every state built before this field existed, and the "answering"
        # override reached without ever resolving a provider -- unreachable
        # through the UI, since `_start_library_rag_answer` only raises
        # this status after `resolve_library_rag_answer_provider` already
        # returned one, but still a safe default for a direct `from_values`
        # call like this module's own gate16 tests use).
        in_flight_text = (
            f"Asking {state.in_flight_answer_provider}…"
            if state.in_flight_answer_provider
            else "Generating answer…"
        )
        return [
            Vertical(
                heading,
                Static(
                    in_flight_text,
                    id="library-rag-answer-status",
                    classes="library-rag-quiet-line",
                    # The provider name is config-sourced (`default_api_
                    # endpoint`), so this line interpolates a value the
                    # user controls -- render it literally rather than as
                    # Rich markup (PR-T2 review round 3, minor 1).
                    markup=False,
                ),
                id="library-rag-answer",
                classes="library-rag-region",
            )
        ]

    answer = state.answer
    if answer is None:
        return []

    body: list[Widget] = [heading]
    if answer.status == ANSWER_STATUS_READY:
        clean = answer.citation_status == "validated"
        if not clean:
            # `citation_status` and `citation_recovery` are set together by
            # `build_answer_citation_validation` -- but that invariant lives
            # in another module and nothing enforces it at the dataclass
            # level (PR-3 Task 3 review finding). Falling back to generic
            # caution copy, rather than skipping the callout when recovery
            # copy happens to be empty, keeps the branch's whole point
            # intact: an answer whose citations did not validate is NEVER
            # rendered as if they had.
            body.append(
                Static(
                    library_rag_answer_display_text(answer.citation_recovery)
                    or LIBRARY_RAG_ANSWER_UNVALIDATED_CAUTION,
                    id="library-rag-answer-caution",
                    classes="library-rag-callout is-caution",
                )
            )
        display_text = library_rag_answer_display_text(answer.text)
        if display_text.strip():
            body.append(
                Static(
                    display_text,
                    id="library-rag-answer-text",
                )
            )
            if clean:
                body.append(
                    Static(
                        "Citations resolve to staged evidence.",
                        id="library-rag-answer-citation-note",
                        classes="library-rag-quiet-line",
                    )
                )
        else:
            # Fix-review (I2): `library_rag_answer_display_text` returns
            # `""` for unsafe input -- a `ready` answer must never render
            # as a blank headline sitting under the "Citations resolve to
            # staged evidence." trust note (a silent omission presented as
            # trustworthy). This fallback ALWAYS wins over the citation
            # note, `clean` or not: there is nothing safe to show as the
            # answer either way.
            body.append(
                Static(
                    LIBRARY_RAG_ANSWER_UNSAFE_TEXT_FALLBACK,
                    id="library-rag-answer-unsafe",
                    classes="library-rag-callout is-caution",
                )
            )
    elif answer.status in (ANSWER_STATUS_ABSTAINED, ANSWER_STATUS_NO_EVIDENCE):
        body.append(
            Static(
                library_rag_answer_display_text(answer.text),
                id="library-rag-answer-text",
                classes="library-rag-quiet-line",
            )
        )
    elif answer.status == ANSWER_STATUS_FAILED:
        error_text = (
            library_rag_answer_display_text(answer.error)
            or "The answer could not be generated."
        )
        body.append(
            Static(
                f"Answer failed: {error_text}",
                id="library-rag-answer-error",
                classes="library-rag-quiet-line",
            )
        )
        body.append(
            Static(
                "Run the query again to retry.",
                id="library-rag-answer-retry-hint",
                classes="library-rag-quiet-line",
            )
        )
    else:
        # An answer status this module does not recognize -- nothing
        # well-formed to show here is safer than guessing at a
        # presentation for it.
        return []

    provenance_line = _answer_provenance_line(answer)
    if provenance_line is not None:
        body.append(
            Static(
                provenance_line,
                id="library-rag-answer-provenance",
                classes="library-rag-quiet-line",
                markup=False,
            )
        )

    return [Vertical(*body, id="library-rag-answer", classes="library-rag-region")]


def _answer_provenance_line(answer: LibraryRagAnswer) -> str | None:
    """The footer's provenance line for a settled answer, or `None` (PR-3 Task 3).

    Priced at RENDER time from `pricing_catalog.get_pricing_catalog()` --
    never stored on `answer` itself, so a pricing-config change is reflected
    on the very next render rather than freezing whatever rate was live
    when the answer landed.

    `None` (no footer at all) in exactly one case:

    * `answer.provider == ""` -- the no-evidence path, the ONLY path where
      no provider call was ever attempted (Task 2's own contract). A line
      naming an empty provider would be worse than no line.

    A second, narrower case is suppressed too:

    * `answer.model == "" and answer.usage is None` -- an exception fired
      before `generate_library_rag_answer`'s containment `try` ever reached
      `_invoke_chat` (a bundle-build failure, or the provider call itself
      raising, e.g. a realistic upstream 503): `provider` is still set (a
      plain function parameter, always safe -- Task 2's fix-review comment),
      but nothing else is known -- no model, no usage, nothing was ever
      spent. There is nothing true to report about cost here, so this
      renderer says nothing at all rather than a maximally minimal
      provider-only line.

    A blank `model` with real `usage` -- e.g. a provider payload that omits
    its own `"model"` key (`test_a_missing_model_key_yields_an_empty_model_
    without_raising`) -- is NOT suppressed: money was spent, so this footer
    must still say so. `build_provenance_line` itself renders a blank
    `model` gracefully (fix-review: Task 1's header now joins only the
    non-empty identifiers, so a blank model is OMITTED, never left as a
    dangling `" · "` with nothing after it) -- fixed at the shared-module
    source rather than papered over here, since any future caller of that
    function could hit the same upstream shape.

    Every other combination (model known, usage known, or both) renders --
    including a `failed` status whose usage survived a post-call
    processing failure (Task 2's fix round): a call that cost real money
    must say so even though it ultimately failed.
    """
    if not answer.provider or (not answer.model and answer.usage is None):
        return None

    cost: Decimal | None = None
    pricing_known = False
    if answer.usage is not None:
        breakdown = get_pricing_catalog().cost_for_usage(answer.usage)
        if breakdown is not None:
            cost = Decimal(str(breakdown.total))
            pricing_known = True

    return build_provenance_line(
        provider=answer.provider,
        model=answer.model,
        usage=answer.usage,
        cost=cost,
        pricing_known=pricing_known,
    )


def _query_blocked_is_quiet(query_state: LibraryRagQueryState) -> bool:
    """True when the run gate's blocker renders as a single quiet line (A1)."""
    return query_state.blocked_is_empty_query or query_state.blocked_is_no_scope


#: The last record this process logged, so a blocker that survives a
#: keystroke is not logged once per keystroke (this builder runs on every
#: query edit). ponytail: per-process, not per-panel -- two Library screens
#: showing the same blocker log it once between them, which is what a
#: diagnostic wants anyway.
_last_logged_query_recovery = ""


def _log_query_recovery_record(recovery_copy: str) -> None:
    """Record the structured blocker the panel no longer paints (task-32236).

    Args:
        recovery_copy: The structured record for the CURRENT gate state, or
            `""` when the gate is not in full recovery -- which is also how
            the dedupe is released, so a blocker that clears and returns is
            logged again (Qodo #5).
    """
    global _last_logged_query_recovery
    if not recovery_copy:
        _last_logged_query_recovery = ""
        return
    if recovery_copy == _last_logged_query_recovery:
        return
    _last_logged_query_recovery = recovery_copy
    # `recovery_copy` is Rich-markup escaped for the `Static` it used to be
    # painted in; the log is not a markup sink, so "\\[api_settings.openai]"
    # would reach the diagnostic with a backslash in it (review round 1).
    logger.info(
        "Library Search/RAG blocked: {}",
        " | ".join(recovery_copy.replace("\\[", "[").splitlines()),
    )


def library_rag_query_shows_full_recovery(query_state: LibraryRagQueryState) -> bool:
    """True when the query region should render the callout + recovery dump.

    Reserved for real failures (unsafe query, missing dependencies/index, no
    provider for RAG mode) -- the empty-query and no-scope gates render a
    single quiet line instead (A1), and the ready/searching states render
    neither.
    """
    return bool(query_state.recovery_copy) and not _query_blocked_is_quiet(query_state)


def library_rag_query_quiet_text(state: LibraryRagPanelState) -> str:
    """Return the text of the query region's single reserved quiet row.

    Extracted from `library_rag_query_status_children` (F1) so the screen's
    NO-`await` snapshot sync can refresh that one row with a plain
    `Static.update()` without rebuilding the callout block around it. Both
    callers derive from the SAME `state` the run gate is derived from, so
    the row can never disagree with the Run button beside it -- Task 4's
    collapse of "is a paid call ready" into one source of truth
    (`ready_answer_provider`) survives having two render sites.

    Returns:
        The quiet line's copy: a gate's quiet blocker, the ready `rag`
        mode's paid-mode notice, or `""` for every state that reserves the
        row without filling it.
    """
    query_state = state.query_state
    if query_state.blocked_is_empty_query:
        return "Enter a question or search query."
    if query_state.blocked_is_no_scope and state.scope.has_available_sources:
        return "Select at least one source."
    if query_state.ready_answer_provider:
        return library_rag_paid_mode_notice(
            query_state.ready_answer_provider,
            query_state.ready_answer_model or None,
        )
    return ""


_GENERIC_RETRIEVAL_WHY_LINES = frozenset(
    {
        "Library retrieval could not complete",
        "Library retrieval could not complete.",
        "Library Search/RAG retrieval failed",
        "Library Search/RAG retrieval failed.",
    }
)


def _retrieval_failure_why(recovery_copy: str) -> str:
    """Extract a concise diagnostic ``Why:`` reason from structured recovery copy."""
    for line in str(recovery_copy or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("Why:"):
            reason = stripped.removeprefix("Why:").strip().rstrip(".")
            if reason and reason not in _GENERIC_RETRIEVAL_WHY_LINES:
                return reason
    return ""


def library_rag_retrieval_notice_text(state: LibraryRagPanelState) -> str:
    """Explain a settled retrieval or answer failure beside the usable query."""
    if not state.query_state.run_action.enabled:
        return ""
    if state.retrieval_status == "failed":
        why = _retrieval_failure_why(state.recovery_copy)
        if state.query_state.mode == "rag":
            if why:
                return (
                    f"Retrieval failed: {why}. Run again to retry — "
                    "keyword Search still works."
                )
            return (
                "Retrieval failed. Run again to retry. Check RAG & "
                "Embeddings settings (keyword Search still works)."
            )
        if why:
            return f"Retrieval failed: {why}. Run again to retry."
        return "Retrieval failed. Run again to retry."
    if state.retrieval_status == "blocked":
        return f"Retrieval unavailable. {state.next_action}"
    if (
        state.query_state.mode == "rag"
        and state.answer is not None
        and state.answer.status == ANSWER_STATUS_FAILED
    ):
        return "Answer failed. Run again to retry."
    return ""


def library_rag_retrieval_shows_settings_action(state: LibraryRagPanelState) -> bool:
    """True when the retrieval-failure notice should offer RAG & Embeddings settings."""
    return (
        bool(library_rag_retrieval_notice_text(state))
        and state.retrieval_status in {"failed", "blocked"}
        and (state.query_state.mode == "rag" or state.retrieval_status == "blocked")
    )


def _library_rag_retained_query_status_widgets(
    state: LibraryRagPanelState,
) -> list[Widget]:
    """Build retained query-region status widgets whose display toggles in place."""
    notice_text = library_rag_retrieval_notice_text(state)
    notice = Static(
        notice_text,
        id="library-rag-retrieval-notice",
        classes="library-rag-callout is-blocked",
        markup=False,
    )
    notice.display = bool(notice_text)
    rag_settings_button = Button(
        "RAG & Embeddings settings",
        id="library-rag-open-rag-settings",
        classes="library-canvas-action",
        compact=True,
        tooltip="Open Settings ▸ Library & RAG to check embeddings and index readiness.",
    )
    rag_settings_button.display = library_rag_retrieval_shows_settings_action(state)
    # TASK-34000.34 L-13 (final review I1): the rail's two-step ask. A rail
    # Enter that would ask while the line above is off screen asks nothing;
    # it shows the line and fills this row. Composed hidden: the controller
    # fills and clears it in place, and every rebuild (a mode change) starts
    # it hidden again.
    rail_prompt = Static(
        "",
        id=LIBRARY_RAG_RAIL_ASK_PROMPT_ID,
        classes="library-rag-quiet-line",
        markup=False,
    )
    rail_prompt.display = False
    return [notice, rag_settings_button, rail_prompt]


def library_rag_query_status_children(state: LibraryRagPanelState) -> list[Widget]:
    """Return the query region's status widgets (A1/A2).

    Shared by `compose()` and the screen's incremental refresh. The quiet
    gate line is ALWAYS returned -- with empty text in the searching state
    and a fixed one-row height so the Run button below it never shifts
    vertically when a gate's copy appears or disappears (2026-07 UAT: the
    button jumped ~2 rows on valid input, breaking muscle memory). The
    no-scope gate stays quiet-but-empty when the Library has no sources at
    all: the scope region's single no-sources gate line + "Open Import
    media" action own that state, so a second "Select at least one
    source." line would just re-stack guidance. Real failures (unsafe
    query, missing dependencies/index, no provider) additionally render
    the callout + recovery-copy block.

    The READY state is no longer always empty (PR-T2 Task 4): `rag` mode
    with a provider actually configured fills this same reserved row with
    `library_rag_paid_mode_notice`, naming the provider Run would bill --
    until this task, the ONLY provider-adjacent copy on this whole panel
    was the *blocked* branch's "Select a provider/model..." text, which
    vanishes the instant a provider IS configured. `search` mode's ready
    state is untouched -- it never calls a provider, so the row keeps its
    original empty-and-reserved behavior there. The row's copy comes from
    `library_rag_query_quiet_text`, which the screen's no-`await` snapshot
    sync also calls to update the mounted row in place (F1).

    Args:
        state: Current Library Search/RAG panel display state.

    Returns:
        The quiet-line `Static` (always), plus the callout + recovery
        widgets for full-recovery failures.
    """
    query_state = state.query_state
    quiet_line = Static(
        library_rag_query_quiet_text(state),
        id="library-rag-query-quiet-line",
        classes="library-rag-quiet-line",
        markup=False,
    )
    quiet_line.add_class("h-1")
    children: list[Widget] = [quiet_line]
    shows_full_recovery = library_rag_query_shows_full_recovery(query_state)
    _log_query_recovery_record(query_state.recovery_copy if shows_full_recovery else "")
    if shows_full_recovery:
        reason = query_state.run_action.disabled_reason
        # task-32236: the reason alone, in the Media reader's "reason ·
        # next step" grammar. The "Blocked | " prefix restated the state
        # the callout's own styling already carries, and the Why / Next /
        # Recovery / Owner block below it restated the reason twice more
        # -- once in TOML. That record now goes to the log instead (above,
        # so a build that is NOT blocked releases the dedupe).
        children.append(
            Static(
                reason,
                id="library-rag-query-blocked-callout",
                classes="library-rag-callout is-blocked",
            )
        )
        if query_state.blocked_is_no_provider:
            children.append(
                Button(
                    "Open Settings ▸ Providers",
                    id="library-rag-open-provider-settings",
                    classes="library-canvas-action",
                    compact=True,
                )
            )
    return children


def _mode_toggle_label(state: LibraryRagPanelState) -> str:
    """Return the visible mode-toggle button label.

    task-14902: a KEPT one-press toggle (a genuine two-state mode flip
    that resets retrieval state -- a choice strip would add a press to
    the most common action for zero information). AC#1 is satisfied at
    the label instead: both modes render with the ``✓`` marker on the
    active one, so the full option space is on screen and one press IS a
    direct pick of the only other mode.
    """
    from ...Library.library_shell_state import library_toggle_label

    return library_toggle_label(
        "mode",
        ("Search", "RAG Answer"),
        0 if state.query_state.mode == "search" else 1,
    )


def _other_mode_label(state: LibraryRagPanelState) -> str:
    """Return the label of the mode a toggle press would switch TO.

    The cycle only ever has two states (`rag`/`search`), so the "other"
    mode is simply whichever one isn't current -- see `_mode_toggle_tooltip`.
    """
    return "Search" if state.query_state.mode == "rag" else "RAG Answer"


def _mode_toggle_tooltip(state: LibraryRagPanelState) -> str:
    """Return the mode-cycle button's tooltip, naming the next mode (RAG-39).

    A bare "Cycle Search/RAG mode." tooltip gives no hint how many modes
    exist or what a press does -- a two-state cycle looks identical to a
    five-state one. Naming the next mode makes the button's effect legible
    before the user presses it, and stays honest across a mode flip because
    it reads `state.query_state.mode` fresh on every build (recompose is
    the only path that rebuilds this button -- see the mode-toggle
    `Button.Pressed` handler in `library_screen.py`).

    PR-T2 Task 4: also names which side of the toggle spends money, in the
    tooltip's own compact register -- unconditionally, since "RAG Answer
    calls a provider" and "Search stays local" are properties of the MODE
    itself, true whether or not a provider happens to be configured right
    now (the quiet line's `library_rag_paid_mode_notice` is the one that
    additionally names the actual provider, and only once one is ready).
    """
    other = _other_mode_label(state)
    fact = "calls a paid provider" if other == "RAG Answer" else "stays local"
    return f"Cycle Search/RAG mode. Next: {other} — {fact}."


def results_heading_text(state: LibraryRagPanelState) -> str:
    """Return the Evidence region heading, surfacing top-k (A3).

    Public (Task 8): shared by the panel's own `compose()` and the screen's
    incremental refresh (`_refresh_library_rag_results_widgets`), mirroring
    every other body/heading builder in this module.

    "Per source" is only true for keyword mode: `_search_keyword` fans out
    one query per selected source and caps each independently at `top_k`.
    Rag mode's semantic leg is ONE store query (or one per allowlisted
    source type under an active scope, still merged by score) trimmed to a
    single `top_k` overall -- so the suffix is dropped there rather than
    making a claim that live UAT showed was false (RAG-29/scout item 3).
    """
    suffix = "" if state.query_state.mode == "rag" else " per source"
    return f"Evidence · top {state.query_state.top_k}{suffix}"


def library_rag_coverage_note_children(state: LibraryRagPanelState) -> list[Widget]:
    """Return the Evidence region's semantic coverage-note `Static`, or none.

    Shared by `compose()` and the screen's incremental refresh (folded into
    `library_rag_results_body_children` below, so both paths get it for
    free). Reuses the existing `library-rag-quiet-line` styling -- no new
    CSS. Empty (`[]`) whenever `state.coverage_note` has nothing to say
    (everything the query's semantic leg was asked to cover came back
    covered, and no result banded weak) -- see `library_rag_coverage_note`.
    """
    if not state.coverage_note:
        return []
    return [
        Static(
            state.coverage_note,
            id="library-rag-coverage-note",
            classes="library-rag-quiet-line",
        )
    ]


def library_rag_select_evidence_label(selected: bool) -> str:
    """Return an evidence card's select-action label (TASK-34000.34 L-17).

    Shared by the card builder and the controller's in-place selection
    update, so a selection shown without remounting the cards reads exactly
    as a freshly composed one.

    Args:
        selected: Whether the card's result is the selected evidence.

    Returns:
        "Selected evidence" on the selected card, else "Select evidence".
    """
    return "Selected evidence" if selected else "Select evidence"


def library_rag_use_in_console_button(state: LibraryRagPanelState) -> Button:
    """Return the inline Use in Console action that follows the selected card.

    Shared by `library_rag_results_body_children` and the controller's
    in-place selection update (TASK-34000.34 L-17), so both mount the same
    button.

    Args:
        state: Current Library Search/RAG panel display state.

    Returns:
        The `#library-rag-use-selected-in-console` Button.
    """
    return Button(
        state.use_in_console_action.label,
        id="library-rag-use-selected-in-console",
        classes="library-rag-console-action library-rag-center-console-action",
        disabled=not state.use_in_console_action.enabled,
        tooltip=state.use_in_console_action.tooltip,
    )


def library_rag_result_row_children(
    row: LibraryRagResultRow,
    index: int,
    selected_result_id: str,
) -> list[Widget]:
    """Return one evidence row as a single focusable card (C1/Task 12).

    Shared by the panel's own `compose()` and the screen's incremental DOM
    refresh (`_refresh_library_rag_results_widgets`) so both build identical
    rows from the same state.

    RAG-36 (live UAT, keyboard-only persona Sam): evidence rows used to be a
    flat list of sibling Statics plus a per-row `Horizontal` of buttons,
    mounted directly into the results container -- Tab only ever reached
    the buttons, with no row-level cursor and nothing indicating which row
    keyboard focus was "on". Every row's children are now wrapped in one
    `Vertical` card (`.library-rag-result-card`, `#library-rag-result-card-
    {index}`) that is itself a Tab stop; `LibraryScreen`'s Enter/`o`
    handlers resolve this card's index the same way the button handlers do
    (`_trailing_index` on the id) and call the exact same underlying
    selection/open methods -- no duplicated logic.

    Args:
        row: The evidence row to render.
        index: The row's position among the currently rendered results,
            used to build stable per-row widget ids.
        selected_result_id: The panel's currently selected result id, if any.

    Returns:
        A single-element list holding the row's card: title -> badges ->
        snippet -> citations (when present) -> an action row with Open
        first (primary emphasis, when the row is openable) then Select
        evidence.
    """
    selected = row.result_id == selected_result_id
    score = library_rag_score_suffix(
        row.score,
        score_kind=row.score_kind,
        vector_score=row.vector_score,
    )
    card_children: list[Widget] = [
        Static(
            f"{index + 1}. {row.display_title}{score}",
            id=f"library-rag-result-{index}",
            classes=(
                "library-rag-result-row is-selected"
                if selected
                else "library-rag-result-row"
            ),
        ),
        Static(
            row.row_badge_label,
            id=f"library-rag-result-badges-{index}",
            classes="library-rag-result-badges",
        ),
        Static(
            row.display_snippet,
            id=f"library-rag-result-snippet-{index}",
            classes="library-rag-result-snippet",
        ),
    ]
    if row.citation_labels:
        card_children.append(
            Static(
                f"Citations: {', '.join(row.citation_labels)}",
                id=f"library-rag-result-citations-{index}",
            )
        )
    actions: list[Widget] = []
    if row.can_open:
        actions.append(
            Button(
                "Open",
                id=f"library-rag-open-result-{index}",
                classes="library-rag-result-open console-action-primary",
                tooltip="Open this result's source in its Library editor/viewer.",
            )
        )
    actions.append(
        Button(
            library_rag_select_evidence_label(selected),
            id=f"library-rag-select-result-{index}",
            classes="library-rag-result-action",
            tooltip="Select this evidence result for Console handoff.",
        )
    )
    actions.append(
        Button(
            "Use in Console",
            id=f"library-rag-use-result-{index}",
            classes="library-rag-result-use-console",
            tooltip="Select and send this evidence directly to Console.",
        )
    )
    card_children.append(Horizontal(*actions, classes="library-rag-result-actions"))
    card = Vertical(
        *card_children,
        id=f"library-rag-result-card-{index}",
        classes="library-rag-result-card",
        # TASK-34000.34 L-17: the result this card shows. The in-place
        # selection update reads it to confirm the mounted cards are still
        # the current results before it touches them.
        name=row.result_id,
    )
    # `Vertical.__init__` has no `can_focus` kwarg (only
    # `VerticalScroll`/`ScrollableContainer` accept it) -- set the instance
    # attribute directly, the same idiom already used elsewhere in this
    # screen (e.g. `left_rail.can_focus = True` in `library_screen.py`).
    card.can_focus = True
    return [card]


def library_rag_results_body_children(state: LibraryRagPanelState) -> list[Widget]:
    """Return the Evidence region's body widgets below the heading.

    Shared by `compose()` and the screen's incremental refresh
    (`_refresh_library_rag_results_widgets`) so both render identically:
    exactly one of evidence rows (plus a per-row Console handoff button on
    the selected row), the in-flight searching line, explicit retrieval
    recovery copy, or empty-state guidance, depending on retrieval status
    and result count.

    The `retrieval_status == "empty"` case (RAG-33/Task 11: a routine
    "your library has nothing matching this query" search) renders the
    quiet two-line `library_rag_empty_state_quiet_copy` instead of
    `state.recovery_copy`'s full Unavailable/Why/Next/Recovery/Owner
    dump -- that dump is reserved for real failures (`"blocked"`/
    `"failed"`: missing dependencies, empty index, provider unavailable,
    policy denial), which still render it verbatim because the user
    genuinely has to act on infrastructure there. Both branches keep
    `state.recovery_selector` as the rendered `Static`'s id, so existing
    selectors (`#library-rag-empty-state`, `#library-rag-service-error`)
    are unaffected.

    Args:
        state: Current Library Search/RAG panel display state.

    Returns:
        The widgets to mount directly below the Evidence heading.
    """
    # Task 8: the coverage note, when there is one, sits ahead of the row
    # list -- directly under the heading on every branch except the results
    # branch below, where task-2859's "N results for 'query'." headline
    # comes first. It is prepended to EVERY branch: `state.coverage_note`
    # used to be non-empty only alongside `state.results`, but a routing
    # disclosure (RAG-port P0: "this profile ran keyword-only", "no keyword
    # leg for the selected sources") survives the zero-row outcome, and zero
    # rows is exactly when it is most diagnostic -- the quiet no-match line
    # otherwise reads as a verdict on an index the search never queried.
    # Branches whose state has nothing to disclose prepend an empty list,
    # i.e. are unchanged. (The scope divert that used to be the second
    # example here retired with TASK-15020/B1: a scoped hybrid search now
    # runs hybrid, so nothing can emit that disclosure.)
    note_children: list[Widget] = list(library_rag_coverage_note_children(state))
    if state.results:
        # task-2859 item 10: "N results for 'query'" headline -- the
        # Evidence region used to jump straight from the mode/top-k
        # heading into the row cards with no line naming how many actually
        # landed or what query produced them.
        children: list[Widget] = []
        if state.results_count_line:
            # NOT markup=False: `results_count_line` is already
            # `escape_markup`-escaped (matching `coverage_note`/the empty-
            # state quiet copy below) -- disabling markup parsing here
            # would show the escape backslashes verbatim instead of
            # un-escaping them back to literal brackets.
            children.append(
                Static(
                    state.results_count_line,
                    id="library-rag-results-count-line",
                    classes="library-rag-quiet-line",
                )
            )
        # (rebase note) Reuse the already-computed `note_children` rather
        # than recomputing `library_rag_coverage_note_children(state)` --
        # dev's variable and the branch's headline are both real; only the
        # redundant recomputation was dropped.
        children.extend(note_children)
        for index, result in enumerate(state.results):
            children.extend(
                library_rag_result_row_children(result, index, state.selected_result_id)
            )
            if result.result_id == state.selected_result_id:
                children.append(library_rag_use_in_console_button(state))
        return children
    if state.retrieval_status == "searching":
        return note_children + [
            Static(
                searching_status_line(state.scope.selected_source_types),
                id="library-rag-searching-line",
            )
        ]
    if state.recovery_copy and state.recovery_selector:
        if state.retrieval_status == "empty":
            children = note_children + [
                Static(
                    # `state.searched_query`, NOT `state.query_state.query`
                    # (task-15 finding I3): the latter is live, not-yet-
                    # submitted input text that keeps moving after this
                    # "empty" outcome landed (in-panel edits, the rail
                    # search box, a scope toggle) -- this line must quote
                    # the query that actually produced the outcome it
                    # explains, not whatever is sitting in a box right now.
                    library_rag_empty_state_quiet_copy(
                        state.searched_query,
                        state.scope,
                        mode=state.query_state.mode,
                    ),
                    id=state.recovery_selector,
                    classes="library-rag-quiet-line",
                )
            ]
            if state.query_state.mode == "search" and (
                library_rag_query_looks_like_question(state.searched_query)
            ):
                # TASK-34000.34 L-13 (AC#1): the way to an answer. It only
                # switches mode (the controller's `_ask_library_rag_query_
                # as_answer`); an Answer is a paid call, so Run stays the
                # user's own.
                children.append(
                    LibraryRagLandingButton(
                        "Ask as RAG Answer",
                        id=LIBRARY_RAG_ASK_AS_ANSWER_ID,
                        classes="library-canvas-action",
                        compact=True,
                        tooltip=(
                            LIBRARY_RAG_ASK_AS_ANSWER_TOOLTIP
                            if state.query_state.answer_provider_ready
                            else LIBRARY_RAG_ASK_AS_ANSWER_NO_PROVIDER_TOOLTIP
                        ),
                    )
                )
            return children
        return note_children + [Static(state.recovery_copy, id=state.recovery_selector)]
    if not state.scope.has_available_sources:
        # No Library sources at all: the scope region's single quiet gate
        # line + "Open Import media" action are the entire guidance for
        # this state -- repeating "No evidence yet"/"Add or import
        # sources…" here would re-stack the layered dump the quiet-gate
        # principle retired (2026-07 UAT).
        return note_children
    return note_children + [
        Static(
            "No evidence yet. Run Search/RAG to populate results.",
            id="library-rag-results-empty",
        ),
        Static(
            _evidence_empty_guidance(),
            id="library-rag-evidence-empty-guidance",
            classes="library-rag-empty-guidance",
        ),
    ]


def library_rag_history_replay_copy(state: LibraryRagPanelState) -> tuple[str, str]:
    """Return the Recent searches hint and per-row tooltip for the current mode.

    TASK-34000.34 L-27 (AC#7, AC#8; coordinator ruling 4). Whether a row
    fills or runs comes from `library_rag_history_row_fills`, the predicate
    the row handler uses. Search re-runs at once and says so. In RAG Answer
    every row only fills the query box, so its copy says that and names
    the mode; when the fill leaves Run able to ask, it also names the model
    Run will ask (`answer_target`).

    Args:
        state: Current Library Search/RAG panel display state.

    Returns:
        `(hint, row_tooltip)`. The hint renders with markup off; the tooltip
        escapes the config-sourced target (TASK-1513).
    """
    query_state = state.query_state
    if not library_rag_history_row_fills(query_state.mode):
        return (
            "Select an entry to run it again.",
            f"Re-runs under the current mode ({query_state.mode_label}).",
        )
    hint = "Select an entry to put it back in the query box"
    fills = (
        f"Fills the query box under the current mode ({query_state.mode_label})."
    )
    target = query_state.answer_target
    if not target:
        return f"{hint}.", fills
    return (
        f"{hint}, then press Run to ask {target}.",
        f"{fills} Press Run to ask {escape_markup(target)}.",
    )


def library_rag_history_children(state: LibraryRagPanelState) -> list[Widget]:
    """Return the `Recent searches` collapsible's child widgets (D1).

    Shared by the widget's own `compose` and the screen's incremental
    DOM refresh so both build identical rows from the same state.

    Args:
        state: Current Library Search/RAG panel display state.

    Returns:
        When history is empty, a single muted placeholder `Static`.
        Otherwise: a muted hint `Static` first, then one full-width
        `Button` per history entry (most recent first), then a
        `Clear history` `Button` last.
    """
    if not state.history:
        return [
            Static(
                "No recent searches.",
                id="library-rag-history-empty",
                classes="library-rag-history-empty",
            )
        ]
    hint, row_tooltip = library_rag_history_replay_copy(state)
    children: list[Widget] = [
        Static(
            hint,
            id="library-rag-history-hint",
            classes="library-rag-history-hint",
            # TASK-34000.34 L-27: the RAG copy names a config-sourced model;
            # render it literally (TASK-1513).
            markup=False,
        )
    ]
    children.extend(
        # TASK-34000.34 L-13 fix round 3: a RAG Answer row lands on Run, so
        # it records whether a pointer pressed it (`LibraryRagLandingButton`).
        LibraryRagLandingButton(
            # Textual parses a plain string Button label as markup: an
            # unescaped stored entry like "docs [/archive] cleanup" raises
            # MarkupError at construction time -- and because history is
            # persisted before this rebuild, the crash would recur on every
            # Search-canvas entry after restart. Escaping mirrors the
            # `_sanitize_display_text(escape=True)` path result titles and
            # snippets already use.
            escape_markup(entry),
            id=f"library-rag-history-{index}",
            classes="library-rag-history-row",
            # RAG-38: history entries are bare strings -- no mode was
            # recorded when they ran -- so a row acts under the CURRENT mode,
            # not necessarily the one it first ran under. The tooltip says
            # what that mode does and stays truthful across a mode flip
            # because it is rebuilt from `state` on every build.
            # TASK-34000.34 L-27: in RAG Answer the row fills the query
            # instead of running (see `library_rag_history_replay_copy`).
            tooltip=row_tooltip,
        )
        for index, entry in enumerate(state.history)
    )
    children.append(
        Button(
            "Clear history",
            id="library-rag-history-clear",
            classes="library-rag-history-clear",
        )
    )
    return children


def _evidence_empty_guidance() -> str:
    """Return empty evidence workflow guidance."""
    return "Add or import sources, run a query, then select evidence for Console."


def _query_region_classes(state: LibraryRagPanelState) -> str:
    """Return query-region classes that reserve recovery height only when needed."""
    return (
        "library-rag-region has-recovery"
        if library_rag_query_shows_full_recovery(state.query_state)
        else "library-rag-region"
    )


def _scope_region_classes(state: LibraryRagPanelState) -> str:
    """Return source-scope classes that keep the ready state compact."""
    return (
        "library-rag-region has-recovery"
        if library_rag_scope_shows_recovery(state.scope)
        else "library-rag-region"
    )
