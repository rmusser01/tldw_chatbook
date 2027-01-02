"""Census: no timer-path ``.update(`` may default to ``layout=True`` unnoticed.

``Static.update`` is ``update(content="", *, layout: bool = True)`` and ends in
``self.refresh(layout=layout)``. **The default lays out.** A repaint on a clock
therefore arms a whole ``Screen._refresh_layout`` / ``Compositor.reflow`` on
every tick unless the caller opts out. Three instances have been found the hard
way:

* TASK-21692 -- the Console composer cursor blink: 396 ``Widget.arrange`` calls
  per 6 ticks, ~1.9 whole-screen reflows/second on an *idle* focused composer,
  in a method whose own docstring said it must not do that.
* TASK-21134 item 7 -- the media-viewer match-nav: 10 layout messages -> 0.
* TASK-21595 (this census) -- ``SplashScreen._update_animation`` at 10-100 fps
  during startup, and ``PersonaBuddyWidget._paint_frame`` at the pet's frame
  rate.

Three instances is a pattern, so this module rebuilds the census on every run
instead of trusting a one-off sweep. It walks the package AST, collects every
*repeating* clock root, follows the intra-package call graph from each, and
requires that every ``.update(`` call it can reach is **classified**: either the
call passes ``layout=`` explicitly, or it carries an entry in
``CLASSIFIED_SITES`` saying why it does not need to.

Adding a new timer-path repaint therefore fails this test until its author says
which of the two it is. That is the whole point -- the cost is invisible to
every other test, because nothing else counts layout operations.

Runtime evidence for the two sites this census fixed (measured layout-pass
counts against a measured idle floor, plus geometry-equivalence A/Bs) lives in
``Tests/UI/test_timer_path_layout_cost.py``.

TASK-23028 hardened the census after it was caught green while blind to the
two largest idle clocks in the app:

* **Renamed/injected clock spellings.** The root matcher was the exact callee
  name ``set_interval``, so ``self._set_interval(0.1, ...)`` (a 10 Hz clock in
  ``UI/Console_Modules/realtime.py``, injected through a constructor kwarg)
  and ``self._create_interval(...)`` (``fleet.py``) left the census silently.
  The matcher is now the wrapper family ``^_?(create|set)_interval$`` -- that
  naming pattern is the census's contract: spell an interval wrapper inside it
  or the pass-through detector below fails your build by name.
* **Silent unresolvable roots.** Two roots resolved to nothing and nothing
  noticed (a wiring lambda's *parameter* name; a ``call_later`` deferral shim
  that hid the real callback). Every root must now resolve into the call
  graph, be a recognized pass-through wrapper whose exposed name itself
  matches the clock pattern, or carry a ``CLASSIFIED_ROOTS`` row --
  otherwise ``test_clock_roots_all_resolve_loudly`` fails naming the site.
* **Root-count stability is not evidence.** The blind window had a net-zero
  root count (35 -> 35) with two real changes underneath. The root *set* is
  now pinned (``EXPECTED_CLOCK_ROOTS``): adding a clock means acknowledging
  it here, on purpose, in the same diff.
* **Receiver typing.** dict/set ``.update()`` shares its name with
  ``Static.update`` in the AST; per-site NOT-A-WIDGET rows had started to rot
  (three dict/set sites red on dev). A receiver is now auto-classified as
  not-a-widget ONLY when every binding of that name in scope (or of
  ``self.<attr>`` across the class) is provably a dict/set constructor;
  anything unprovable still requires a row. The inference can only guess
  toward *red*, never toward silence.

Framework-armed clocks (``ProgressBar(total=None)``'s 15 Hz repaint,
``LoadingIndicator``'s 16 Hz, ``auto_refresh``) are armed inside
``textual/dom.py`` and are structurally invisible to this walk of package
sources; they are censused separately in
``Tests/Architecture/test_framework_armed_clock_inventory.py``.

Registry dispatch (TASK-1378.2): Settings serves a category through a panel
looked up in ``CATEGORY_PANELS`` and called by member name
(``registered.poll(self)``), which a by-name call graph cannot resolve when
several classes define that member. A call on a name bound from a
``DISPATCH_REGISTRIES`` lookup (``.get(...)`` or ``[...]``) therefore reaches
that member on every class registered there; without it the 0.25 s
subscription poll reached nothing behind the Providers & Models panel.

Known remaining limitation, on purpose: the intra-package call graph still
cannot cross a constructor-injected *non-clock* callable (e.g. a
``repaint_chip=lambda: screen._repaint...`` seam), so reach out of the
Console_Modules family understates. Clock ROOTS through such seams are what
TASK-23028 made loud; general graph crossing stays out of scope. Likewise, a
direct call on a registered panel instance (``PROVIDERS_MODELS_PANEL.discard``)
resolves by name only; none is clock-reachable today (TASK-1378.2).
"""

from __future__ import annotations

import ast
import re
import textwrap
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "tldw_chatbook"
REPO_ROOT = PACKAGE_ROOT.parent

#: How deep to follow the call graph out from a clock root. Six hops covers the
#: real chains (``_poll_transcript`` -> ... -> a leaf widget's ``sync_*``)
#: without the graph degenerating into "everything".
MAX_CALL_DEPTH = 6

#: Textual's own repeating-clock constructors. ``set_timer`` is a one-shot, so
#: it only counts as a clock when the callback re-arms *itself* -- an interval
#: spelled as a chain of one-shots, which is how the Persona Buddy frame timer
#: and several Console ticks are written.
REPEATING_CLOCK = "set_interval"
ONE_SHOT_CLOCK = "set_timer"

#: The census's naming contract for repeating-clock constructors (TASK-23028).
#: ``set_interval`` itself plus the injected-wrapper spellings the Console
#: wiring uses (``self._set_interval``, ``self._create_interval``). A wrapper
#: that forwards to ``set_interval`` under a name OUTSIDE this family is
#: caught by the pass-through detector and fails the census by name.
CLOCK_CALLEE_RE = re.compile(r"^_?(?:create|set)_interval$")

#: Message-pump deferral shims: ``set_interval(s, lambda: app.call_later(cb))``
#: schedules ``cb`` per tick -- the shim's ARGUMENT is the real callback, and
#: recording the shim's own name is how the db_status_manager root resolved to
#: nothing for a month.
DEFERRAL_SHIMS = frozenset(
    {"call_later", "call_after_refresh", "call_next", "call_from_thread"}
)

#: Module-level dicts of instances whose values are called by member name
#: (TASK-1378.2). ``CATEGORY_PANELS`` maps each registered Settings category
#: to its panel; ``registered = CATEGORY_PANELS.get(c); registered.poll(self)``
#: reaches every registered panel's ``poll``.
DISPATCH_REGISTRIES = frozenset({"CATEGORY_PANELS"})


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------
#
# Key: (path relative to the repo root, enclosing `Class.method`, receiver
#       expression as written).
# Value: why this call does not need `layout=False`.
#
# Four kinds of reason appear, and the distinction matters:
#
#   NOT-A-WIDGET  -- `dict.update` / `set.update`, which shares its name with
#                    `Static.update` and is indistinguishable in the AST.
#   NEEDS-LAYOUT  -- the rendered size genuinely depends on the content (a
#                    `height: auto` box, or a `width: auto` strip), so skipping
#                    the layout pass would leave stale geometry on screen. This
#                    is a real behaviour change, not an optimisation.
#   NOT-PER-TICK  -- the tick reaches the call only through an equality gate or
#                    a branch a tick cannot take, so it is not a per-tick cost.
#   UNREACHABLE   -- the module has no importer anywhere in the repo.
#
CLASSIFIED_SITES: dict[tuple[str, str, str], str] = {
    # -- BackupRestoreScreen._refresh_status and
    #    SchedulesWorkbench._update_static_content were drained onto
    #    `repaint_static(..., layout=True)` (TASK-45709 / ADR-415) and no
    #    longer require manual CLASSIFIED_SITES entries.
    # -- tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py
    (
        "tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py",
        "ReviewDialog._clear",
        "self.query_one('#review-result', Static)",
    ): (
        "NOT-PER-TICK: the 5 s recheck only reads. It paints when the saved "
        "evidence stopped matching, and that clears the comparison and the pair, "
        "without which _recheck starts nothing. Cleared or new text changes "
        "height, so it keeps the layout pass."
    ),
    (
        "tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py",
        "ReviewDialog._clear_draft",
        "self.query_one('#review-diff', Static)",
    ): (
        "NOT-PER-TICK: the 5 s recheck only reads. It paints when the saved "
        "evidence stopped matching, and that clears the comparison and the pair, "
        "without which _recheck starts nothing. Cleared or new text changes "
        "height, so it keeps the layout pass."
    ),
    (
        "tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py",
        "ReviewDialog._message",
        "self.query_one('#review-status', Static)",
    ): (
        "NOT-PER-TICK: the 5 s recheck only reads. It paints when the saved "
        "evidence stopped matching, and that clears the comparison and the pair, "
        "without which _recheck starts nothing. Cleared or new text changes "
        "height, so it keeps the layout pass."
    ),
    (
        "tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py",
        "ReviewDialog._show_pair",
        "self.query_one('#pair-result', Static)",
    ): (
        "NOT-PER-TICK: the 5 s recheck only reads. It paints when the saved "
        "evidence stopped matching, and that clears the comparison and the pair, "
        "without which _recheck starts nothing. Cleared or new text changes "
        "height, so it keeps the layout pass."
    ),
    (
        "tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py",
        "ReviewDialog._run_action",
        "self.query_one('#review-diff', Static)",
    ): (
        "NOT-PER-TICK: the 5 s recheck runs this method with action 'validate', "
        "which returns before this line. Only the button that asked for the text "
        "reaches it, and the new text changes height."
    ),
    (
        "tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py",
        "ReviewDialog._run_action",
        "self.query_one('#review-result', Static)",
    ): (
        "NOT-PER-TICK: the 5 s recheck runs this method with action 'validate', "
        "which returns before this line. Only the button that asked for the text "
        "reaches it, and the new text changes height."
    ),
    # -- tldw_chatbook/UI/Screens/scheduling/briefing_summary.py
    (
        "tldw_chatbook/UI/Screens/scheduling/briefing_summary.py",
        "BriefingSummary._write",
        "summary",
    ): (
        "NOT-PER-TICK: equality-gated on Static.content (TASK-47810), so the "
        "60 s queue tick's reload repaints nothing while the count and "
        "scheduler state are unchanged. The line can wrap beside its buttons, "
        "so a CHANGED value keeps the default layout pass."
    ),
    # -- tldw_chatbook/UI/Console_Modules/prompt_queue.py
    (
        "tldw_chatbook/UI/Console_Modules/prompt_queue.py",
        "ConsolePromptQueueRegion.sync_presentation",
        "preview",
    ): "NEEDS-LAYOUT: queue preview grows with the queued prompt.",
    (
        "tldw_chatbook/UI/Console_Modules/prompt_queue.py",
        "ConsolePromptQueueRegion.sync_presentation",
        "summary",
    ): "NEEDS-LAYOUT: queue summary is height:auto.",
    # -- tldw_chatbook/UI/Research_Window.py
    (
        "tldw_chatbook/UI/Research_Window.py",
        "ResearchWindow._update_detail",
        "self.query_one('#research-run-detail', Static)",
    ): ("NEEDS-LAYOUT: run detail is a height:auto block that grows with events."),
    # -- tldw_chatbook/UI/Screens/chat_screen.py
    #    (dict/set receivers formerly carried NOT-A-WIDGET rows here; they are
    #    now auto-classified by _receiver_is_provably_collection, TASK-23028)
    (
        "tldw_chatbook/UI/Screens/chat_screen.py",
        "ChatScreen._sync_console_agent_section",
        "fleet_summary",
    ): ("NEEDS-LAYOUT: height:auto summary whose line count tracks the fleet size."),
    (
        "tldw_chatbook/UI/Screens/chat_screen.py",
        "ChatScreen._sync_console_agent_section",
        "status",
    ): (
        "NEEDS-LAYOUT: height:auto agent status line. Equality-gated on "
        "Static.content (TASK-33620.15.7), so an unchanged line requests "
        "nothing; a changed one keeps the default layout pass."
    ),
    (
        "tldw_chatbook/UI/Screens/chat_screen.py",
        "ChatScreen._sync_console_agent_section",
        "steps",
    ): (
        "NEEDS-LAYOUT: height:auto agent steps line. Equality-gated on "
        "Static.content (TASK-33620.15.7), as the status line above."
    ),
    (
        "tldw_chatbook/UI/Screens/chat_screen.py",
        "ChatScreen._sync_console_rail_system_line",
        "system_line",
    ): (
        "NOT-PER-TICK: equality-gated on _console_rail_system_line_last "
        "(TASK-251), so the 0.2 s tick does not repaint it."
    ),
    # -- tldw_chatbook/UI/Console_Modules/left_rail.py
    # TASK-33628.5.2 moved the Model section's writes here from ChatScreen
    # (whose rows for them had gone stale when the writer was renamed).
    (
        "tldw_chatbook/UI/Console_Modules/left_rail.py",
        "ConsoleLeftRail.sync_model_section_values",
        "recovery",
    ): ("NEEDS-LAYOUT: the readiness row is display-toggled on the same path."),
    (
        "tldw_chatbook/UI/Console_Modules/left_rail.py",
        "ConsoleLeftRail.sync_model_section_values",
        "row",
    ): (
        "NEEDS-LAYOUT: .console-model-section-value is text-wrap:wrap with "
        "max-height:3, so the painted row count changes with the value. "
        "Equality-gated on Static.content (TASK-33620.15.7): the 0.2 s run "
        "tick re-applied unchanged values, a whole-screen reflow each."
    ),
    # -- tldw_chatbook/UI/Screens/trajectory_screen.py
    (
        "tldw_chatbook/UI/Screens/trajectory_screen.py",
        "TrajectoryScreen._refresh_state",
        "self.query_one('#trajectory-state', Static)",
    ): (
        "NEEDS-LAYOUT: #trajectory-state is height:auto with max-height:4, "
        "so the state copy really does change its row count."
    ),
    # -- tldw_chatbook/UI/Screens/video_player_screen.py
    (
        "tldw_chatbook/UI/Screens/video_player_screen.py",
        "VideoPlayerScreen._refresh_status",
        "self.query_one('#video-player-status', Static)",
    ): (
        "NOT-PER-TICK: #video-player-status is height:1, but the status "
        "timer only runs while a video is actually playing and the line "
        "changes on every tick anyway (position advances), so the repaint "
        "is real work rather than idle burn. Left alone to avoid a "
        "behaviour change for a gain that is one coalesced layout pass per "
        "second."
    ),
    # -- tldw_chatbook/Widgets/Console/console_access.py
    (
        "tldw_chatbook/Widgets/Console/console_access.py",
        "ConsoleAccessModal.update_view",
        "self.query_one('#access-details', Static)",
    ): (
        "NOT-PER-TICK: ConsoleAccessButton._publish returns when the polled view "
        "equals the shown one; changed copy varies in height, so it needs layout."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_access.py",
        "ConsoleAccessModal.update_view",
        "self.query_one('#access-changes', Static)",
    ): (
        "NOT-PER-TICK: ConsoleAccessButton._publish returns when the polled view "
        "equals the shown one; changed copy varies in height, so it needs layout."
    ),
    # -- tldw_chatbook/Widgets/Console/console_composer_bar.py
    (
        "tldw_chatbook/Widgets/Console/console_composer_bar.py",
        "ConsoleComposerBar._refresh_visible_draft",
        "self.query_one('#console-command-visible-text', Static)",
    ): (
        "NEEDS-LAYOUT: _refresh_visible_draft is the draft-mutation path "
        "and must recompute the composer height. TASK-21692 split the blink "
        "tick off into _render_visible_draft_only, which passes "
        "layout=False."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_composer_bar.py",
        "ConsoleComposerBar._sync_collapsed_presentation",
        "status",
    ): "NEEDS-LAYOUT: collapsed-composer status line is height:auto.",
    (
        "tldw_chatbook/Widgets/Console/console_composer_bar.py",
        "ConsoleComposerBar._sync_send_disabled_reason",
        "strip",
    ): (
        "NEEDS-LAYOUT: the Send disabled-reason strip is width:auto and the "
        "same call toggles display/width/height inline -- the layout pass "
        "is the point, not an accident."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_composer_bar.py",
        "ConsoleComposerBar.set_pending_attachment_label",
        "indicator",
    ): (
        "NEEDS-LAYOUT: attachment indicator is width:auto and display- "
        "toggled. Equality-gated on Static.content (TASK-33620.15.7): the "
        "run tick re-applied the empty label on every 0.2 s poll."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_composer_bar.py",
        "ConsoleComposerBar._sync_raw_cli_state",
        "status",
    ): (
        "NOT-PER-TICK: equality-gated on `label == "
        "self._raw_cli_status_visible` (task-24453), so the attach "
        "reconcile's re-arming timer writes nothing while raw-CLI mode is "
        "unchanged; a CHANGED label also flips the row's display, width "
        "(w-auto / w-0) and height (h-1 / h-0) on the same path, so it "
        "NEEDS-LAYOUT (TASK-39129)."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_composer_bar.py",
        "None._clear_static_content",
        "widget",
    ): (
        "NOT-PER-TICK: the helper IS the equality gate -- an already-empty "
        "chip returns before update (TASK-33620.15.7); only a chip that "
        "still shows copy is emptied, once, with the default layout its "
        "display/width toggle on the same path needs. (Module-level helper, "
        "hence the None class.)"
    ),
    # -- tldw_chatbook/Widgets/Console/console_prompt_queue_modal.py
    (
        "tldw_chatbook/Widgets/Console/console_prompt_queue_modal.py",
        "ConsolePromptQueueModal._apply_snapshot",
        "state",
    ): "NEEDS-LAYOUT: modal state block is height:auto.",
    (
        "tldw_chatbook/Widgets/Console/console_prompt_queue_modal.py",
        "ConsolePromptQueueModal._apply_snapshot",
        "hint",
    ): (
        "NEEDS-LAYOUT: the notices under the list are height:auto and shown or "
        "hidden in the same call; the render key makes an unchanged tick a no-op."
    ),
    # -- tldw_chatbook/Widgets/Console/console_session_surface.py
    (
        "tldw_chatbook/Widgets/Console/console_session_surface.py",
        "ConsoleSessionSurface.set_session_title",
        "header",
    ): ("NEEDS-LAYOUT: session title width is auto and tracks the title text."),
    (
        "tldw_chatbook/Widgets/Console/console_session_surface.py",
        "ConsoleSessionSurface.show_fleet_coachmark",
        "content",
    ): ("NEEDS-LAYOUT: the fleet coachmark is a display-toggled auto-sized callout."),
    (
        "tldw_chatbook/Widgets/Console/console_session_surface.py",
        "ConsoleSessionSurface.sync_inline_guidance",
        "title",
    ): "NEEDS-LAYOUT: inline guidance is height:auto and display-toggled.",
    # -- tldw_chatbook/Widgets/Console/console_status_chips.py
    #    (TASK-35160: the strip is one text line. The former
    #    sync_run_chip 'chip' row and the _apply_cost_chip_label row
    #    retired with the chip widgets. TASK-33620.15.7: _rerender now
    #    passes layout= itself -- only a changed line WIDTH, the strip's
    #    scroll range, lays out -- so it needs no row.)
    # -- tldw_chatbook/Widgets/Console/console_transcript.py
    (
        "tldw_chatbook/Widgets/Console/console_transcript.py",
        "ConsoleTranscript.sync_jump_indicator",
        "pill",
    ): "NEEDS-LAYOUT: the jump pill is width:auto and display-toggled.",
    # -- tldw_chatbook/Widgets/Console/console_video_preview.py
    (
        "tldw_chatbook/Widgets/Console/console_video_preview.py",
        "ConsoleVideoPreview._update_frame",
        "frame",
    ): (
        "NEEDS-LAYOUT: .console-video-preview-frame is height:auto and the "
        "Pixels renderable's row count varies with the scaled image (and "
        "with the poster-text fallback), so the box really does resize per "
        "frame."
    ),
    # -- tldw_chatbook/Widgets/Library/library_file_notes_workspace.py
    (
        "tldw_chatbook/Widgets/Library/library_file_notes_workspace.py",
        "LibraryFileNotesWorkspace._update_static_content",
        "target",
    ): (
        "NOT-PER-TICK: equality-gated on Static.content, so an unchanged file "
        "poll does not repaint or lay out; changed auto-height status/path copy "
        "keeps the required default layout pass."
    ),
    # task-32614 removed this row's call: the breadcrumb no longer wraps (it
    # is one row, `text-wrap: nowrap`, middle-elided by
    # `_ElidedPath`), and every writer now goes through
    # `_update_static_content`, whose own NOT-PER-TICK row above covers it.
    (
        "tldw_chatbook/Widgets/Library/library_file_notes_workspace.py",
        "LibraryFileNotesWorkspace._dismiss_reload_confirmation",
        "self.query_one('#file-notes-reload-confirm-copy', Static)",
    ): ("NEEDS-LAYOUT: the reload-confirm callout is display-toggled and auto-sized."),
    (
        "tldw_chatbook/Widgets/Library/library_file_notes_workspace.py",
        "LibraryFileNotesWorkspace._set_action_status",
        "self.query_one('#file-notes-action-status', Static)",
    ): "NEEDS-LAYOUT: height:auto action status line.",
    (
        "tldw_chatbook/Widgets/Library/library_file_notes_workspace.py",
        "LibraryFileNotesWorkspace._sync_large_file_preview",
        "status",
    ): (
        "NEEDS-LAYOUT: the save/preview status lines are height:auto and "
        "display-toggled; the poll is a 1.5 s worker-backed reconcile, not "
        "an animation clock."
    ),
    (
        "tldw_chatbook/Widgets/Library/library_file_notes_workspace.py",
        "LibraryFileNotesWorkspace._update_controls",
        "self.query_one('#file-notes-action-status', Static)",
    ): "NEEDS-LAYOUT: height:auto action status line.",
    (
        "tldw_chatbook/Widgets/Library/library_file_notes_workspace.py",
        "LibraryFileNotesWorkspace._update_root_surface",
        "status",
    ): (
        "NEEDS-LAYOUT: the save/preview status lines are height:auto and "
        "display-toggled; the poll is a 1.5 s worker-backed reconcile, not "
        "an animation clock."
    ),
    # -- tldw_chatbook/Widgets/audio_troubleshooting_dialog.py
    (
        "tldw_chatbook/Widgets/audio_troubleshooting_dialog.py",
        "AudioTroubleshootingDialog._update_level_meter",
        "level_text",
    ): (
        "NEEDS-LAYOUT: 'Level: N%' is width:auto and its length changes "
        "with the digit count; the tick also only runs during an explicit "
        "user-started mic test, not at idle."
    ),
    (
        "tldw_chatbook/Widgets/audio_troubleshooting_dialog.py",
        "AudioTroubleshootingDialog._update_level_meter",
        "meter",
    ): ("NOT-A-WIDGET: ProgressBar.update(progress=...) has no layout kwarg."),
    # -- tldw_chatbook/Widgets/detailed_progress.py and
    # -- tldw_chatbook/Widgets/loading_states.py: their CLASSIFIED_SITES rows
    # (formerly "UNREACHABLE: no importer (prod or tests)") and
    # EXPECTED_CLOCK_ROOTS pins were removed when both modules were deleted
    # together with their dedicated tests (ADR-161 task 2). The files no
    # longer exist, so they contribute no clock roots or update sites.
    # -- tldw_chatbook/Widgets/splash_screen.py
    #    (the `_update_animation` 'self.effect_handler' row was retired by
    #    TASK-34991: the frame write moved into `_render_animation_frame`,
    #    whose own row below covers it.)
    (
        "tldw_chatbook/Widgets/splash_screen.py",
        "SplashScreen._display_static_fallback",
        "display",
    ): (
        "NOT-PER-TICK: _display_static_fallback runs once, on the error "
        "edge that also stops the animation timer. The per-frame repaint in "
        "_update_animation passes layout=False (TASK-21595)."
    ),
    # -- tldw_chatbook/Widgets/status_dashboard.py
    (
        "tldw_chatbook/Widgets/status_dashboard.py",
        "StatusDashboard._update_time_display",
        "time_display",
    ): ("UNREACHABLE: Widgets/status_dashboard.py has no importer (prod or tests)."),
    # -- TASK-34991: the repeating-clock census recap. Every site below was
    #    read at its receiver; the kinds are the four above. The rows
    #    originally marked FINDING (real per-tick writes whose emitting code
    #    was NOT equality-gated) have since been equality-gated and re-
    #    classified NOT-PER-TICK by TASK-35028; none remain NEEDS-LAYOUT.
    # -- Chat service layer (dict/hashlib/custom-object `.update` shares)
    (
        "tldw_chatbook/Chat/console_interrupt_rounds.py",
        "InterruptRoundHost.refresh_decision_clocks",
        "clock",
    ): (
        "NOT-A-WIDGET: `_DecisionClock.update(now, answerable)` is the "
        "interrupt round's own clock bookkeeping (console_interrupt_rounds."
        "py:204), not a Static."
    ),
    (
        "tldw_chatbook/Chat/console_runtime.py",
        "ConsoleRuntime.ensure_chat_controller",
        "kwargs",
    ): (
        "NOT-A-WIDGET: `kwargs` is the method's own mapping parameter; "
        "`kwargs.update(runtime_owned)` merges the runtime-owned kwarg "
        "defaults (TASK-34667)."
    ),
    (
        "tldw_chatbook/Metrics/metrics_logger.py",
        "MetricsLogger._get_labels",
        "final_labels",
    ): (
        "NOT-A-WIDGET: `final_labels` is `self._base_labels.copy()` -- a "
        "plain dict; this is `dict.update`."
    ),
    (
        "tldw_chatbook/Persona_Buddy/console_adapter.py",
        "PersonaBuddyConsoleAdapter._owner",
        "digest",
    ): (
        "NOT-A-WIDGET: `digest` is a `hashlib.sha256()` object; "
        "`digest.update` feeds encoded bytes into the hash."
    ),
    (
        "tldw_chatbook/Skills_Interop/local_skills_service.py",
        "LocalSkillsService._summary_for_record",
        "summary",
    ): (
        "NOT-A-WIDGET: `summary` is the dict being built from the record; "
        "this is `dict.update`."
    ),
    # -- UI/Console_Modules/left_rail.py (TASK-34991 FINDING x3, gated by
    #    TASK-35028: per-write equality gates, same shape as
    #    sync_model_section_values' `recovery.content != word` guard)
    (
        "tldw_chatbook/UI/Console_Modules/left_rail.py",
        "ConsoleLeftRail.sync_model_recovery",
        "title",
    ): (
        "NOT-PER-TICK: equality-gated on the widget's own stored content "
        "(`title.content != title_copy`, TASK-35028), so an unchanged "
        "Console sync tick does not repaint 'Model'/'Model ⚠'; a CHANGED "
        "value keeps the default layout pass because "
        "#console-rail-section-title-model is height:auto (.console-rail-"
        "section-title pins only the width). Content-compare keeps the "
        "gate correct across a same-instance recompose."
    ),
    (
        "tldw_chatbook/UI/Console_Modules/left_rail.py",
        "ConsoleLeftRail.sync_model_recovery",
        "context_static",
    ): (
        "NOT-PER-TICK: equality-gated on the widget's own stored content "
        "(TASK-35028), so an unchanged context-settings failure copy is "
        "not rewritten per tick; a CHANGED label keeps the default layout "
        "pass because the recovery copy row is height:auto."
    ),
    (
        "tldw_chatbook/UI/Console_Modules/left_rail.py",
        "ConsoleLeftRail.sync_model_recovery",
        "default_static",
    ): (
        "NOT-PER-TICK: equality-gated on the widget's own stored content "
        "(TASK-35028), so the tick path no longer rewrites the (usually "
        "empty) copy every sync; a CHANGED default-save sentence keeps "
        "the default layout pass because the row is height:auto."
    ),
    # -- UI/LLM_Management: Lab state and catalog polling
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_association_controls.py",
        "LlamaCppAssociationControls._render_setups",
        "self._status",
    ): (
        "NOT-PER-TICK: Matching setup presentation keys return before the summary "
        "is built."
    ),
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_fit_controls.py",
        "LlamaCppFitControls._update",
        "widget",
    ): "NOT-PER-TICK: The helper compares the rendered text before every write.",
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_model_details.py",
        "LlamaCppModelDetails._render_details",
        "self._status",
    ): "NOT-PER-TICK: Header checks skip an unchanged details message.",
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_projector_controls.py",
        "LlamaCppProjectorControls._render_controls",
        "self._status",
    ): "NOT-PER-TICK: The availability check compares the current status text first.",
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_runtime_controls.py",
        "LlamaCppRuntimeControls._render_history",
        "status",
    ): (
        "NOT-PER-TICK: The rollback message is compared with the displayed history "
        "first."
    ),
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_runtime_controls.py",
        "LlamaCppRuntimeControls._render_choices",
        "status",
    ): (
        "NOT-PER-TICK: The runtime summary is written only if the rendered text "
        "differs."
    ),
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_runtime_controls.py",
        "LlamaCppRuntimeControls._render_capabilities",
        "self.query_one('#llamacpp-device-status', Static)",
    ): (
        "NOT-PER-TICK: Device refresh requires a catalog or live claim change, or "
        "loss of registry access."
    ),
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_runtime_controls.py",
        "LlamaCppRuntimeControls._render_help",
        "status",
    ): (
        "NOT-PER-TICK: An unchanged catalog and live claim skip the help rebuild. "
        "Registry failure clears readiness."
    ),
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_runtime_controls.py",
        "LlamaCppRuntimeControls._render_help",
        "results",
    ): (
        "NOT-PER-TICK: The catalog and live claim guards also cover the results. "
        "Registry failure stops polling."
    ),
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py",
        "LlamaCppSetupView._render_observations",
        "status",
    ): (
        "NOT-PER-TICK: The observed context text must differ from the current "
        "renderable."
    ),
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py",
        "LlamaCppSetupView._render_qualification",
        "status",
    ): (
        "NOT-PER-TICK: The qualification message must differ from the current "
        "renderable."
    ),
    # -- UI/LLM_Management/llamacpp_setup_view.py
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py",
        "LlamaCppSetupView._refresh_state_locked",
        "bind_status",
    ): (
        "NOT-PER-TICK: equality-gated on the `_last_refresh_gate` tuple "
        "(task-34916): the 2 Hz refresh_state timer skips the whole DOM "
        "walk while idle, so this write only runs on a real snapshot/"
        "claim change."
    ),
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py",
        "LlamaCppSetupView._refresh_state_locked",
        "connection_status",
    ): (
        "NOT-PER-TICK: behind the same `_last_refresh_gate` equality gate "
        "(task-34916) as bind_status above."
    ),
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py",
        "LlamaCppSetupView._render_launch_state",
        "widget",
    ): (
        "NOT-PER-TICK: its own equality gate -- `if message != self._current_"
        "preview_text` -- plus the caller's `_last_refresh_gate` gate."
    ),
    (
        "tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py",
        "LlamaCppSetupView._render_launch_state",
        "title",
    ): (
        "NOT-PER-TICK: two fixed strings, written only behind the caller's "
        "`_last_refresh_gate` equality gate (task-34916)."
    ),
    # -- UI/MCP_Modules/mcp_tools_mode.py
    (
        "tldw_chatbook/UI/MCP_Modules/mcp_tools_mode.py",
        "MCPToolsMode.set_workspace_root_status",
        "status",
    ): (
        "NOT-PER-TICK: the 0.25 s `_sync_local_config_save_status` poll "
        "reaches this only through `_sync_root_save_status`'s projection-"
        "stamp equality gate, so an unchanged save state never repaints."
    ),
    # -- UI/Screens/backup_restore_screen.py
    (
        "tldw_chatbook/UI/Screens/backup_restore_screen.py",
        "BackupRestoreScreen._invalidate",
        "self.query_one('#backup-message', Static)",
    ): (
        "NOT-PER-TICK: the tick reaches _invalidate only through the "
        "new-credential-review edges (`codes != self._review_codes_seen` "
        "and twins), which fire once per changed code set, and the copy "
        "is the CREATE_NEEDS_REVIEW constant."
    ),
    (
        "tldw_chatbook/UI/Screens/backup_restore_screen.py",
        "BackupRestoreScreen._stop_restore_review_check",
        "self.query_one('#backup-restore-preview', Static)",
    ): (
        "NOT-PER-TICK: reached from the tick only through _invalidate's "
        "once-per-changed-code-set credential-review edges, as the "
        "#backup-message write above, and further gated on Review's "
        "\"Checking which credentials…\" line still being recorded "
        "(TASK-34100.16.1.3). Clearing that line shrinks the height:auto "
        "preview, so the write keeps the default layout pass."
    ),
    # -- UI/Screens/chat_screen.py
    (
        "tldw_chatbook/UI/Screens/chat_screen.py",
        "ChatScreen._sync_console_live_work_readiness_rows",
        "widget",
    ): (
        "NOT-PER-TICK: equality-gated on `str(widget.renderable) == row."
        "text`, so a settled tick costs one comparison per row and "
        "touches no widget (the method's own documented contract)."
    ),
    # -- UI/Screens/home_screen.py: the `#home-header-line` write passes
    #    layout=False (TASK-34991); its geometry-equivalence A/B lives in
    #    Tests/UI/test_timer_path_layout_cost.py.
    # -- UI/Screens/meetings_screen.py
    (
        "tldw_chatbook/UI/Screens/meetings_screen.py",
        "MeetingsScreen._tick",
        "self.query_one('#meetings-timer', Static)",
    ): (
        "NOT-PER-TICK: equality-gated on `_last_timer_text` (TASK-35028), so "
        "a 0.2 s tick whose formatted clock has not moved costs a string "
        "compare; a CHANGED value keeps the default layout pass because "
        "#meetings-timer is a bare height:auto Static."
    ),
    (
        "tldw_chatbook/UI/Screens/meetings_screen.py",
        "MeetingsScreen._tick",
        "self.query_one('#meetings-system-status', Static)",
    ): (
        "NOT-PER-TICK: the write sits behind the one-shot "
        "`if not self._lost_shown and ... == 'lost'` edge -- `_lost_shown` "
        "flips on the same arm, so a later tick cannot take the branch "
        "again."
    ),
    (
        "tldw_chatbook/UI/Screens/meetings_screen.py",
        "MeetingsScreen._set_live_labels",
        "self.query_one('#meetings-live-diarization-status', Static)",
    ): (
        "NOT-PER-TICK: equality-gated on `copy == self._live_labels_line` "
        "-- unchanged diarizer status costs no repaint."
    ),
    (
        "tldw_chatbook/UI/Screens/meetings_screen.py",
        "MeetingsScreen._set_enroll_progress",
        "self.query_one('#meetings-enroll-progress', Static)",
    ): (
        "NOT-PER-TICK: equality-gated on `_enroll_progress_line` "
        "(TASK-35028), so the 1 s countdown tick between whole-second "
        "boundaries costs a compare; a CHANGED value ('Recording… Ns "
        "left') keeps the default layout pass because the row is a bare "
        "height:auto Static."
    ),
    # -- UI/Screens/scheduling/definition_detail.py + Widgets/detail_value_row
    (
        "tldw_chatbook/UI/Screens/scheduling/definition_detail.py",
        "DefinitionDetail.set_definition",
        "self._question_static",
    ): (
        "NOT-PER-TICK: the 60 s relative-time ticker reaches set_definition "
        "only past the F12 unchanged-selection guard (`from_tick and row."
        "row_id == previously_selected_row_id: return`), so the question "
        "line is rewritten only when the selection really changed."
    ),
    (
        "tldw_chatbook/UI/Screens/scheduling/definition_detail.py",
        "DefinitionDetail._refresh_why_note",
        "self._why_static",
    ): (
        "NOT-PER-TICK: the content-bearing write sits behind the same F12 "
        "unchanged-selection guard as set_definition. The cleared-pane "
        "(empty-queue) branch rewrites an empty note once a minute -- a "
        "constant write at 1/60 Hz, not a per-tick cost."
    ),
    (
        "tldw_chatbook/Widgets/detail_value_row.py",
        "DetailValueRow.update_value",
        "self._value_static",
    ): (
        "NOT-PER-TICK: reached from the workbench ticker only past the F12 "
        "unchanged-selection guard, and a no-op while an inline editor is "
        "open (the method's own documented contract)."
    ),
    # -- UI/Screens/plugins_screen.py (TASK-39129)
    (
        "tldw_chatbook/UI/Screens/plugins_screen.py",
        "PluginsScreen._load",
        "self.query_one('#plugins-scope', Static)",
    ): (
        "NOT-PER-TICK: the 0.5 s `_check_scope_generation` poll reaches "
        "this only past `if generation != self._scope_generation`, i.e. "
        "when the workspace registry's mutation_generation moved, and then "
        "through the plugins-load worker; an unchanged scope repaints "
        "nothing; the scope line wraps, so it keeps layout."
    ),
    (
        "tldw_chatbook/UI/Screens/plugins_screen.py",
        "PluginsScreen._load",
        "self.query_one('#plugins-detail', Static)",
    ): (
        "NOT-PER-TICK: behind the same scope-generation gate as _load's "
        "#plugins-scope row; detail copy changes height, so it keeps "
        "layout."
    ),
    (
        "tldw_chatbook/UI/Screens/plugins_screen.py",
        "PluginsScreen._publish",
        "self.query_one('#plugins-page', Static)",
    ): (
        "NOT-PER-TICK: behind the same scope-generation gate as _load's "
        "#plugins-scope row."
    ),
    (
        "tldw_chatbook/UI/Screens/plugins_screen.py",
        "PluginsScreen._status",
        "self.query_one('#plugins-status', Static)",
    ): (
        "NOT-PER-TICK: behind the same scope-generation gate as _load's "
        "#plugins-scope row; status copy changes length, so it keeps "
        "layout."
    ),
    (
        "tldw_chatbook/UI/Screens/plugins_screen.py",
        "PluginsScreen._render_details",
        "self.query_one('#plugins-detail', Static)",
    ): (
        "NOT-PER-TICK: behind the same scope-generation gate as _load's "
        "#plugins-scope row; detail copy changes height, so it keeps "
        "layout."
    ),
    (
        "tldw_chatbook/UI/Screens/plugins_screen.py",
        "PluginsScreen._render_details",
        "self.query_one('#plugins-readme', Static)",
    ): (
        "NOT-PER-TICK: behind the same scope-generation gate as _load's "
        "#plugins-scope row."
    ),
    # -- UI/Screens/settings_screen.py
    (
        "tldw_chatbook/UI/Screens/settings_screen.py",
        "SettingsScreen._set_static_text",
        "self.query_one(selector, Static)",
    ): (
        "NOT-PER-TICK: the subscription poll reaches it only past two "
        "equality gates (the `gate` tuple, then the `observation` tuple), "
        "so unchanged credential state repaints nothing."
    ),
    (
        "tldw_chatbook/UI/Screens/settings_screen.py",
        "SettingsScreen._update_provider_test_result",
        "row",
    ): (
        "NOT-PER-TICK: behind the same two poll equality gates as "
        "_set_static_text above."
    ),
    # PR3166 integration 2026-10-31: individually reviewed new prompt-summary
    # reachability; retain the config-identity and category branch gates.
    (
        "tldw_chatbook/UI/Screens/settings_screen.py",
        "SettingsScreen._refresh_internal_prompts_customized_widgets",
        "row",
    ): "NOT-PER-TICK: the subscription poll reaches the loading/count rows only after _request_internal_prompts_count detects a changed config identity; the completed worker publishes once for that identity. The status can change width and wrap.",
    (
        "tldw_chatbook/UI/Screens/settings_screen.py",
        "SettingsScreen._update_category_state_banner",
        "banner",
    ): "NOT-PER-TICK: prompt-summary refresh enters after the config-identity gate (or its finite completion), then recomputes a variable-length category banner; unchanged polls return before this path.",
    (
        "tldw_chatbook/UI/Screens/settings_screen.py",
        "SettingsScreen._update_draft_status_widgets",
        "self.query_one('#settings-selected-category-draft-status', Static)",
    ): "NOT-PER-TICK: the new prompt-summary path passes INTERNAL_PROMPTS only after the config-identity gate or worker completion. Dirty status changes preserve their natural layout.",
    # TASK-1378.2: the next-chat note write moved from
    # SettingsScreen._update_draft_status_widgets into the panel's after_change,
    # reached through the CATEGORY_PANELS registry dispatch.
    (
        "tldw_chatbook/UI/Settings_Modules/category_panels.py",
        "ProvidersModelsPanel.after_change",
        "note",
    ): "NOT-PER-TICK: _update_draft_status_widgets calls this only for Providers & Models (its registry lookup); the clock-reachable prompt-summary path passes INTERNAL_PROMPTS, which has no panel, so it cannot execute it. Explicit provider draft edits may change wrapped note height.",
    (
        "tldw_chatbook/UI/Screens/settings_screen.py",
        "SettingsScreen._update_provider_return_widgets",
        "existing",
    ): "NOT-PER-TICK: the new prompt-summary path cannot enter the PROVIDERS_MODELS branch calling this helper; actual provider return events change variable-length handoff copy.",
    (
        "tldw_chatbook/UI/Screens/settings_screen.py",
        "SettingsScreen._update_provider_return_widgets",
        "self.query_one('#settings-provider-navigation-conflict-summary', Static)",
    ): "NOT-PER-TICK: the prompt-summary clock path passes INTERNAL_PROMPTS, so its draft-status helper cannot call the provider-return branch. Explicit conflict changes require natural wrapped layout.",
    (
        "tldw_chatbook/UI/Screens/settings_screen.py",
        "SettingsScreen._update_provider_return_widgets",
        "self.query_one('#settings-provider-return-continuation-status', Static)",
    ): "NOT-PER-TICK: the prompt-summary clock path passes INTERNAL_PROMPTS, so its draft-status helper cannot call the provider-return branch. Explicit continuation changes may change wrapped height.",
    # -- UI/Library_Modules/library_notes_controller.py (TASK-34000.29 N-14)
    (
        "tldw_chatbook/UI/Library_Modules/library_notes_controller.py",
        "LibraryNotesController.loader",
        "paths",
    ): (
        "NOT-A-WIDGET: `paths` is the enclosing "
        "`_choose_library_notes_bulk_move_target`'s `dict[str, str]`, read "
        "by the nested picker `loader` as a closure (so the per-scope "
        "collection inference cannot see its binding); `paths.update` is "
        "`dict.update` remembering the folder paths each page serves."
    ),
    # -- UI/Library_Modules/skills_trust_modals.py (moved verbatim out of
    #    UI/Screens/skills_screen.py by task-34893; the row follows it)
    (
        "tldw_chatbook/UI/Library_Modules/skills_trust_modals.py",
        "SkillRecoveryReviewModal._check_selection",
        "status",
    ): (
        "NOT-PER-TICK: equality-gated on the widget's own stored content "
        "(`status.content != STALE_SELECTION_COPY`, TASK-35028), so the "
        "0.2 s poll does not rewrite the constant stale-selection copy "
        "every tick; the copy only ever takes that one value, and a first "
        "transition onto it keeps the default layout pass because the "
        "status row is height:auto."
    ),
    # -- UI/Wizards/first_run_busy_status.py
    (
        "tldw_chatbook/UI/Wizards/first_run_busy_status.py",
        "SetupBusyStatus._show",
        "self",
    ): (
        "NOT-PER-TICK: equality-gated on `text == self._shown`, so the "
        "0.1 s tick repaints only when the elapsed-second copy actually "
        "changed; changed copy keeps the required default layout pass "
        "(the line is height:auto)."
    ),
    # -- UI/Wizards/first_run_provider_step.py
    (
        "tldw_chatbook/UI/Wizards/first_run_provider_step.py",
        "ProviderStep._refresh_auth_readiness",
        "status",
    ): (
        "NOT-PER-TICK: the tick reaches _refresh_auth_readiness only past "
        "`if status != self._subscription_readiness_status`, so an "
        "unchanged subscription state repaints nothing."
    ),
    # -- UI/Wizards/first_run_provider_detection.py (TASK-39129)
    (
        "tldw_chatbook/UI/Wizards/first_run_provider_detection.py",
        "ProviderDetectionStep._refresh_endpoint_status",
        "status",
    ): (
        "NOT-PER-TICK: ProviderStep's 0.25 s readiness tick reaches it only "
        "through _refresh_auth_readiness, past the same `status != "
        "self._subscription_readiness_status` gate as the row above; a "
        "changed line keeps the default layout pass because it wraps and "
        "its display follows its text."
    ),
    # -- Widgets/Chat_Widgets/chat_approval_card.py
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "ChatApprovalCard._render_deadline",
        "label",
    ): (
        "NOT-PER-TICK: equality-gated on `_last_deadline_text` (TASK-35028), "
        "so the card's 1 s deadline tick only repaints when the M:SS copy "
        "actually moved; a CHANGED value keeps the default layout pass "
        "because #approval-deadline is a bare height:auto Static. (The "
        "unarmed branch's '' write is gated the same way.)"
    ),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "ChatApprovalCard._render_summary_line",
        "summary",
    ): (
        "NOT-PER-TICK: reached from the buddy poll only through "
        "set_batch's unchanged-round early return (round id + phase + "
        "calls equality) or set_summary's round-id guard."
    ),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "None._show_row_identity",
        "header",
    ): (
        "NOT-PER-TICK: called only from set_batch's rebuild and reuse paths, "
        "whose unchanged-round early return means an unchanged poll tick "
        "never re-renders a row."
    ),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "None._show_row_identity",
        "profile",
    ): ("NOT-PER-TICK: behind set_batch's unchanged-round guard, as header above."),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "None._show_row_preview",
        "preview",
    ): ("NOT-PER-TICK: behind set_batch's unchanged-round guard, as header above."),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "ChatApprovalCard._update_mounted_single_row",
        "effect_widgets[0]",
    ): (
        "NOT-PER-TICK: behind set_batch's unchanged-round guard, as header "
        "above."
    ),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "ChatApprovalCard._update_mounted_single_row",
        "reason_widgets[0]",
    ): (
        "NOT-PER-TICK: behind set_batch's unchanged-round guard, as header "
        "above."
    ),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "ChatApprovalCard._update_mounted_single_row",
        "warning_widgets[0]",
    ): (
        "NOT-PER-TICK: behind set_batch's unchanged-round guard, as header "
        "above."
    ),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "ChatApprovalCard._update_mounted_single_row",
        "scope_static",
    ): (
        "NOT-PER-TICK: behind set_batch's unchanged-round guard, as header "
        "above."
    ),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "ChatApprovalCard._update_mounted_single_row",
        "context_widgets[0]",
    ): (
        "NOT-PER-TICK: behind set_batch's unchanged-round guard, as header "
        "above."
    ),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "ChatApprovalCard.set_batch",
        "title",
    ): (
        "NOT-PER-TICK: two fixed strings behind set_batch's own "
        "unchanged-round early return (round id + phase + calls equality); "
        "an unchanged poll tick returns before the write."
    ),
    # TASK-39129: four more buddy-poll sites, all behind the poll's
    # gate_key equality gate and then set_batch's unchanged-round guard.
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "ChatApprovalCard._save_presentation",
        "state",
    ): (
        "NOT-A-WIDGET: `state` is `self._presentation_state`, the "
        "caller-owned presentation dict (`dict[str, Any] | None`); "
        "`state.update(identity=...)` is dict.update."
    ),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "ChatApprovalCard._sync_batch_apply",
        "self.query_one('#approval-choices-hint', Static)",
    ): (
        "NOT-PER-TICK: behind set_batch's unchanged-round guard, as header "
        "above; the hint's copy changes length, so it keeps layout."
    ),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "ChatApprovalCard._sync_control_layout",
        "count_summary",
    ): (
        "NOT-PER-TICK: behind set_batch's unchanged-round guard, as header "
        "above; the summary's display follows its text, so it keeps layout."
    ),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "ChatApprovalCard._update_mounted_single_row",
        "withheld_scope",
    ): (
        "NOT-PER-TICK: behind set_batch's unchanged-round guard, as header "
        "above."
    ),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
        "ChatApprovalCard.set_batch",
        "self.query_one('#approval-request-summary', Static)",
    ): (
        "NOT-PER-TICK: after set_batch's own unchanged-round early return, "
        "as title above."
    ),
    # -- Widgets/Chat_Widgets/chat_question_card.py
    (
        "tldw_chatbook/Widgets/Chat_Widgets/chat_question_card.py",
        "ChatQuestionCard._sync_deadline",
        "label",
    ): (
        "NOT-PER-TICK: equality-gated on `_last_deadline_text` (TASK-35028), "
        "so the card's 1 s deadline tick only repaints when the M:SS copy "
        "actually moved; a CHANGED value keeps the default layout pass "
        "because #question-deadline is height:auto in the card's own "
        "stylesheet. (The unarmed branch's static copy is gated the same "
        "way.)"
    ),
    # -- Widgets/Chat_Widgets/skill_install_confirm_card.py
    (
        "tldw_chatbook/Widgets/Chat_Widgets/skill_install_confirm_card.py",
        "SkillInstallConfirmCard.set_install",
        "self.query_one('#skill-install-url', Static)",
    ): (
        "NOT-PER-TICK: the buddy poll's gate_key equality gate skips the "
        "whole render on unchanged ticks, and the decision identity in "
        "that gate moves with each new install request."
    ),
    # -- Widgets/Chat_Widgets/skill_script_confirm_card.py
    (
        "tldw_chatbook/Widgets/Chat_Widgets/skill_script_confirm_card.py",
        "SkillScriptConfirmCard.set_script",
        "self.query_one('#skill-script-target', Static)",
    ): (
        "NOT-PER-TICK: behind the buddy poll's gate_key equality gate, as "
        "set_install above."
    ),
    (
        "tldw_chatbook/Widgets/Chat_Widgets/skill_script_confirm_card.py",
        "SkillScriptConfirmCard.set_script",
        "self.query_one('#skill-script-args', Static)",
    ): (
        "NOT-PER-TICK: behind the buddy poll's gate_key equality gate, as "
        "set_install above."
    ),
    # -- Widgets/Console/console_agent_progress_modal.py
    #    (TASK-34991 FINDING x3, gated by TASK-35028)
    (
        "tldw_chatbook/Widgets/Console/console_agent_progress_modal.py",
        "ConsoleAgentProgressModal._set_status",
        "self.query_one('#agent-progress-status', Static)",
    ): (
        "NOT-PER-TICK: equality-gated on `_last_status_text` -- _set_status "
        "IS the gate (TASK-35028), reached from the 0.5 s poll's "
        "_refresh_snapshot error branch (and the two discard outcomes) -- "
        "so the inbox-error tick stops rewriting the same constant every "
        "tick; a CHANGED status keeps the default layout pass because the "
        "status line is a bare height:auto Static."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_agent_progress_modal.py",
        "ConsoleAgentProgressModal._refresh_snapshot",
        "self.query_one('#agent-progress-count', Static)",
    ): (
        "NOT-PER-TICK: equality-gated on `_last_count_text` (TASK-35028), "
        "so the 0.5 s poll with an unchanged snapshot (and so unchanged "
        "count copy) repaints nothing; a CHANGED count keeps the default "
        "layout pass because the count line is a bare height:auto Static. "
        "The snapshot-equality gate right above guards only the "
        "SelectionList."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_agent_progress_modal.py",
        "ConsoleAgentProgressModal._sync_body",
        "self.query_one('#agent-progress-body', Static)",
    ): (
        "NOT-PER-TICK: equality-gated on `_last_body_text` (TASK-35028), "
        "so the poll tail (_refresh_snapshot -> _sync_selection -> "
        "_sync_body) with unchanged highlighted/selected state costs a "
        "compare; a CHANGED body (user highlight/selection edges) keeps "
        "the default layout pass because the body is a multi-line "
        "height:auto report."
    ),
    # -- Widgets/Console/console_session_switcher_modal.py
    (
        "tldw_chatbook/Widgets/Console/console_session_switcher_modal.py",
        "ConsoleSessionSwitcherModal._update_selected_detail",
        "detail",
    ): (
        "NOT-PER-TICK: `_poll_active_projection` early-returns on its "
        "snapshot equality gate (generation + results + receipt state), "
        "so an unchanged tick reaches no DOM write."
    ),
    # -- Widgets/Console/console_settings_field_row.py
    (
        "tldw_chatbook/Widgets/Console/console_settings_field_row.py",
        "None._show",
        "widget",
    ): (
        "NOT-PER-TICK: _show IS the equality gate -- `if str(widget."
        "content) != text` -- the house pattern; unchanged copy never "
        "repaints. (Module-level helper, hence the None class.)"
    ),
    # -- Widgets/Console/console_settings_modal.py
    (
        "tldw_chatbook/Widgets/Console/console_settings_modal.py",
        "ConsoleSettingsModal._sync_readiness_display",
        "self.query_one('#console-settings-readiness', Static)",
    ): (
        "NOT-PER-TICK: the 0.25 s `_poll_subscription_readiness` returns "
        "on its snapshot equality gate (readiness revision + subscription "
        "status) before any DOM write."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_settings_modal.py",
        "ConsoleSettingsModal._sync_default_readiness",
        "default_scope",
    ): (
        "NOT-PER-TICK: behind the poll's snapshot equality gate (reached "
        "via _sync_readiness_display/_sync_completion_actions), so an "
        "unchanged credential state never repaints it."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_settings_modal.py",
        "ConsoleSettingsModal._sync_default_readiness",
        "disabled_reason",
    ): (
        "NOT-PER-TICK: behind the poll's snapshot equality gate, as "
        "default_scope above."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_settings_modal.py",
        "ConsoleSettingsModal._sync_default_readiness",
        "block",
    ): (
        "NOT-PER-TICK: behind the poll's snapshot equality gate, as "
        "default_scope above."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_settings_modal.py",
        "ConsoleSettingsModal._set_generation_test_status",
        "status",
    ): (
        "NOT-PER-TICK: behind the poll's snapshot equality gate (via "
        "_sync_readiness_display); its other callers are user actions."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_settings_modal.py",
        "ConsoleSettingsModal._set_model_discover_status",
        "status",
    ): (
        "NOT-PER-TICK: behind the poll's snapshot equality gate (via "
        "_readiness_for_current_draft); its other callers are discovery "
        "workers and user actions."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_settings_modal.py",
        "ConsoleSettingsModal._publish_context_window",
        "self.query_one(f'#{control_id}', Static)",
    ): (
        "NOT-PER-TICK: `_refresh_context_window` returns on its "
        "target-equality gate (provider/model/endpoint/credential "
        "revision) before publishing, so the poll repaints these rows "
        "only when the resolved target actually changed."
    ),
    # -- Widgets/Console/console_settings_unsaved.py
    (
        "tldw_chatbook/Widgets/Console/console_settings_unsaved.py",
        "ConsoleSettingsUnsavedGuardMixin._sync_unsaved_hint",
        "hint",
    ): (
        "NOT-PER-TICK: the tick reaches _sync_unsaved_hint only through "
        "_sync_completion_actions, behind the poll's snapshot equality "
        "gate; the Esc hint itself changes only with the edited-field "
        "set or a reset/compaction token."
    ),
    (
        "tldw_chatbook/Widgets/Console/console_settings_unsaved.py",
        "ConsoleSettingsUnsavedGuardMixin._sync_unsaved_hint",
        "title",
    ): (
        "NOT-PER-TICK: equality-gated on `str(title.content) != text` "
        "(TASK-33006.5), and behind the poll's snapshot equality gate "
        "besides."
    ),
    # -- Widgets/Console/console_workspace_files_modal.py (TASK-34991
    #    FINDING, gate fixed by TASK-35028)
    (
        "tldw_chatbook/Widgets/Console/console_workspace_files_modal.py",
        "ConsoleWorkspaceFilesModal.update_attention",
        "label",
    ): (
        "NOT-PER-TICK: displayed content equality also skips flag-only changes "
        "with identical status copy; equality-gated on the WorkspaceFilesAttention "
        "snapshot itself (`attention == self._attention`, TASK-35028) -- "
        "the publisher bumps its generation counter on every Console sync "
        "tick, so the counter alone never blocked one; an unchanged "
        "snapshot now adopts the ordering stamp and writes nothing, while "
        "a CHANGED snapshot keeps the default layout pass because the "
        "attention row is a bare height:auto Static. The stale-generation "
        "rejection (older counter, different content) is preserved behind "
        "the equality check."
    ),
    # -- Widgets/Persona_Widgets/buddy_conversation_modal.py
    (
        "tldw_chatbook/Widgets/Persona_Widgets/buddy_conversation_modal.py",
        "BuddyConversationModal.refresh_projection",
        "title_widget",
    ): (
        "NOT-PER-TICK: The original projection gate and displayed title equality "
        "precede this update."
    ),
    (
        "tldw_chatbook/Widgets/Persona_Widgets/buddy_conversation_modal.py",
        "BuddyConversationModal.refresh_projection",
        "activity_widget",
    ): (
        "NOT-PER-TICK: The original projection gate and displayed activity equality "
        "precede this update."
    ),
    (
        "tldw_chatbook/Widgets/Persona_Widgets/buddy_conversation_modal.py",
        "BuddyConversationModal.refresh_projection",
        "self.query_one('#buddy-transcript', Static)",
    ): (
        "NOT-PER-TICK: the changed-value arm is additionally gated on "
        "`transcript != self._last_transcript`; the unavailable arm is "
        "behind the poll's gate_key equality gate."
    ),
    (
        "tldw_chatbook/Widgets/Persona_Widgets/buddy_conversation_modal.py",
        "BuddyConversationModal.refresh_projection",
        "notice_widget",
    ): (
        "NOT-PER-TICK: Displayed notice equality guards updates, including direct "
        "forced refreshes."
    ),
    # -- Widgets/Persona_Widgets/buddy_speech_controls.py (TASK-34991
    #    FINDING, gated by TASK-35028)
    (
        "tldw_chatbook/Widgets/Persona_Widgets/buddy_speech_controls.py",
        "BuddySpeechControls.refresh_state",
        "status_widget",
    ): (
        "NOT-PER-TICK: equality-gated on `_last_speech_status` "
        "(TASK-35028), so the 0.5 s self-poll with an unchanged queue "
        "state costs a compare; a CHANGED status keeps the default layout "
        "pass because the speech status line is height:auto in the "
        "widget's own stylesheet."
    ),
    # -- Widgets/Persona_Widgets/buddy_workspace_modal.py
    #    (TASK-34991 FINDING x2, gated by TASK-35028)
    (
        "tldw_chatbook/Widgets/Persona_Widgets/buddy_workspace_modal.py",
        "BuddyWorkspaceModal.refresh_inbox",
        "self.query_one('#buddy-inbox-title', Static)",
    ): (
        "NOT-PER-TICK: equality-gated on `_last_inbox_title` (TASK-35028), "
        "so the 1 s self-poll no longer rewrites 'Buddy · <title>' before "
        "the `entries == self._entries` gate that guards the rest of the "
        "render; a CHANGED title keeps the default layout pass because "
        "the inbox title is a bare height:auto Static."
    ),
    (
        "tldw_chatbook/Widgets/Persona_Widgets/buddy_workspace_modal.py",
        "BuddyWorkspaceModal.refresh_inbox",
        "self.query_one('#buddy-inbox-error', Static)",
    ): (
        "NOT-PER-TICK: equality-gated on `_last_inbox_error` (TASK-35028), "
        "so the healthy 1 s tick no longer rewrites '' into the "
        "already-empty line before the entries gate, and a persistent "
        "failure stops rewriting the same message every poll; a CHANGED "
        "message keeps the default layout pass because the error line is "
        "a bare height:auto Static."
    ),
    # -- Widgets/Persona_Widgets/personas_inspector_pane.py
    (
        "tldw_chatbook/Widgets/Persona_Widgets/personas_inspector_pane.py",
        "PersonasInspectorPane._apply_action_state",
        "readiness",
    ): (
        "NOT-PER-TICK: the 0.25 s handoff poll returns on its gate-tuple "
        "equality compare and then again on `reason == self._console_"
        "readiness_block_reason and header_inputs == self._header_inputs`, "
        "so an unchanged state never reaches the inspector repaint."
    ),
    # -- Widgets/Settings_Widgets/personal_context_provenance.py
    (
        "tldw_chatbook/Widgets/Settings_Widgets/personal_context_provenance.py",
        "PersonalContextProvenanceDetails._expire",
        "self._content",
    ): (
        "NOT-PER-TICK: the write sits behind `if self._deadline and "
        "monotonic() >= self._deadline` and zeroes `_deadline` on the same "
        "arm -- a one-shot lease-expiry edge the interval cannot take "
        "again until a new lease is armed."
    ),
    # -- Widgets/Settings_Widgets/project_index_binding_card.py (TASK-42147)
    #    The 2 s `_poll` reloads only while a build runs (state "Building",
    #    no upgrade pending, no load in flight); otherwise a tick is a compare.
    (
        "tldw_chatbook/Widgets/Settings_Widgets/project_index_binding_card.py",
        "ProjectIndexBindingCard._paint",
        "self.query_one('.project-index-status', Static)",
    ): (
        "NEEDS-LAYOUT: each Building reload changes the counts and scan time, "
        "and the copy wraps over several lines of a height:auto Static in a "
        "Settings detail pane as narrow as 34 columns, so its height moves. "
        "The same pass toggles which action buttons display."
    ),
    (
        "tldw_chatbook/Widgets/Settings_Widgets/project_index_binding_card.py",
        "ProjectIndexBindingCard._feedback",
        "self.query_one('.project-index-feedback', Static)",
    ): (
        "NEEDS-LAYOUT: a tick's reload can swap the Building guidance for "
        "busy or error copy of another wrapped height (height:auto, 34-column "
        "pane). Not equality-gated: during a build an unchanged guidance "
        "still costs one layout pass per 2 s tick."
    ),
    # -- Widgets/Settings_Widgets/tool_profiles_panel.py
    (
        "tldw_chatbook/Widgets/Settings_Widgets/tool_profiles_panel.py",
        "ToolProfilesPanel._sync_results",
        "widget",
    ): (
        "NOT-PER-TICK: the poll reaches it only through "
        "_sync_tool_profile_operations' revision gate (`state.revision == "
        "self._tool_profile_operation_revision: return`)."
    ),
    # -- Widgets/Settings_Widgets/workspace_change_review.py
    (
        "tldw_chatbook/Widgets/Settings_Widgets/workspace_change_review.py",
        "WorkspaceChangeReviewPanel._row",
        "row",
    ): (
        "NOT-PER-TICK: the poll only launches a refresh worker while a "
        "root is PREPARING, and the worker repaints only on `latest != "
        "observed` -- an unchanged poll writes nothing."
    ),
    # -- Widgets/llamacpp_snapshot_manager.py
    # _paint_elapsed calls _paint only when a disabled reason appears
    # while Save or Restore is still enabled. _paint disables both controls,
    # so subsequent ticks go straight to the elapsed status writer.
    (
        "tldw_chatbook/Widgets/llamacpp_snapshot_manager.py",
        "LlamaCppSnapshotManager._paint",
        "self.query_one('#snapshot-details', Static)",
    ): "NOT-PER-TICK: The elapsed timer refreshes details only when disabling actions.",
    (
        "tldw_chatbook/Widgets/llamacpp_snapshot_manager.py",
        "LlamaCppSnapshotManager._paint",
        "self.query_one('#snapshot-disabled-reason', Static)",
    ): (
        "NOT-PER-TICK: The elapsed timer refreshes disabled reason only when "
        "disabling actions."
    ),
    (
        "tldw_chatbook/Widgets/llamacpp_snapshot_manager.py",
        "LlamaCppSnapshotManager._paint",
        "self.query_one('#snapshot-retention', Static)",
    ): (
        "NOT-PER-TICK: The elapsed timer refreshes retention only when disabling "
        "actions."
    ),
    (
        "tldw_chatbook/Widgets/llamacpp_snapshot_manager.py",
        "LlamaCppSnapshotManager._paint_operation_status",
        "self.query_one('#snapshot-operation-status', Static)",
    ): (
        "NOT-PER-TICK: equality-gated on `_last_operation_status` "
        "(TASK-35028), so the 1 s tick between elapsed-second boundaries "
        "(' · Ns') costs a compare; a CHANGED value keeps the default "
        "layout pass because the status row is a bare height:auto Static. "
        "_paint's non-tick path funnels through the same gated writer."
    ),
    # -- Widgets/splash_screen.py
    (
        "tldw_chatbook/Widgets/splash_screen.py",
        "SplashScreen._render_animation_frame",
        "self.effect_handler",
    ): (
        "NOT-A-WIDGET: `effect_handler.update()` is the animation effect's "
        "own frame producer (its return value is the frame content), not "
        "a Static. Retires the former _update_animation row: the call "
        "moved into this method."
    ),
    (
        "tldw_chatbook/Widgets/Persona_Widgets/buddy_conversation_modal.py",
        "BuddyConversationModal.refresh_projection",
        "transcript_widget",
    ): (
        "NOT-PER-TICK: unavailable content clears only a nonempty displayed body; "
        "the transcript key resets so the same recovered target renders again."
    ),
}


# ---------------------------------------------------------------------------
# root classification (TASK-23028)
# ---------------------------------------------------------------------------
#
# Key: (path relative to the repo root, enclosing `Class.method`, the clock
#       constructor call as unparsed source).
# Value: why this repeating-clock root is allowed to resolve to nothing.
#
# Empty on the current tree, deliberately: every root either resolves into
# the call graph or is a pass-through wrapper exposed inside the
# ^_?(create|set)_interval$ family. A row here is a last resort -- it means
# the census agrees to walk NOTHING out of that clock, so the reason must
# say where the callback's `.update(` cost is accounted for instead.
CLASSIFIED_ROOTS: dict[tuple[str, str, str], str] = {}


#: The full expected clock-root set, pinned (TASK-23028). Root-COUNT
#: stability is worthless evidence: in the very window that motivated this
#: task, one root left the census and another arrived, 35 -> 35, and nobody
#: saw either. Adding a repeating clock now means acknowledging it here in
#: the same diff -- after checking what its callback repaints (that is what
#: the census walks out of it).
EXPECTED_CLOCK_ROOTS: frozenset[tuple[str, str, str | None, str]] = frozenset(
    {
        # kind, file, class, callback
        # TASK-659.1: reads access off-loop; repaints only when it changed.
        (
            "set_interval",
            "tldw_chatbook/Widgets/Console/console_access.py",
            "ConsoleAccessButton",
            "_poll_access",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py",
            "ReviewDialog",
            "_recheck",
        ),
        # Starts a worker at most once a minute. It paints nothing.
        (
            "set_interval",
            "tldw_chatbook/app.py",
            "TldwCli",
            "_tick_radar_analysis",
        ),
        (
            "_create_interval",
            "tldw_chatbook/UI/Console_Modules/fleet.py",
            "ConsoleFleetLifecycleController",
            "_console_fleet_survivor_tick",
        ),
        (
            "_set_interval",
            "tldw_chatbook/UI/Console_Modules/realtime.py",
            "ConsoleRealtimeController",
            "_tick_console_realtime",
        ),
        # TASK-33621.12: focus recovery re-arms a 20 ms timer (at most 100
        # times) while the lost control's own container is mid-recompose.
        # Checked with census(): no `.update(` is reachable from it.
        (
            "rearming-set_timer",
            "tldw_chatbook/UI/Console_Modules/left_rail.py",
            "ConsoleLeftRail",
            "_recover_pending_focus",
        ),
        # 2026-11-27, TASK-41959: the fleet-section reveal re-checks on a 20 ms
        # timer while paints are held (`Screen._on_idle` runs after-refresh
        # callbacks at once under a hold, so `call_after_refresh` spun). It
        # stops at FLEET_REVEAL_PAINT_HOLD_CAP_SECONDS of wall-clock time.
        # Checked with census(): it reaches `_fleet_reveal_current`, `arm`,
        # `_paints_held`, `layout_settling`, `inner_scrolled_since` and
        # `scroll_visible`, and no `.update(`.
        (
            "rearming-set_timer",
            "tldw_chatbook/UI/Console_Modules/agent.py",
            "ConsoleAgentController",
            "run",
        ),
        # 2026-11-23, TASK-42422: the Library list-entry window's close
        # re-arms one 50 ms timer while the Notes filter it would land on is
        # being repainted. It stops after LIBRARY_LIST_ENTRY_FOCUS_EXPIRY_RETRIES
        # (20) re-arms, and a disarm (any key, click or new arm) stops it.
        # Checked with census(): it reaches only `_disarm_library_list_entry_
        # focus` and `_library_entry_target_replaced`, and no `.update(`.
        (
            "rearming-set_timer",
            "tldw_chatbook/UI/Screens/library_screen.py",
            "LibraryScreen",
            "_expire_library_list_entry_focus",
        ),
        (
            "rearming-set_timer",
            "tldw_chatbook/UI/Screens/model_installed_view.py",
            "InstalledView",
            "_focus_import_after_recompose",
        ),
        (
            "rearming-set_timer",
            "tldw_chatbook/UI/Screens/model_installed_view.py",
            "InstalledView",
            "_focus_revealed_after_recompose",
        ),
        (
            "rearming-set_timer",
            "tldw_chatbook/Widgets/Console/console_session_surface.py",
            "ConsoleSessionSurface",
            "_scroll_active_tab_into_view",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Console_Modules/dictation.py",
            "ConsoleDictationController",
            "_tick_console_dictation_elapsed",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Console_Modules/hands_free.py",
            "ConsoleHandsFreeController",
            "_tick_console_hands_free",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/LLM_Management_Window.py",
            "LLMManagementWindow",
            "_schedule_ollama_api_state",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Navigation/main_navigation.py",
            "MainNavigationBar",
            "_update_overflow_hints",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Research_Window.py",
            "ResearchWindow",
            "_auto_refresh_selected_run",
        ),
        # TASK-78214: projects waiting reply text only, through the transcript
        # sync that _poll_transcript already runs; idle without a reply.
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/chat_screen.py",
            "ChatScreen",
            "_poll_reply",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/chat_screen.py",
            "ChatScreen",
            "_poll_transcript",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Console_Modules/context_spend.py",
            "ConsoleContextSpendController",
            "_sync_console_cost_chip",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/llm_screen.py",
            "LLMScreen",
            "refresh_lab_status",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py",
            "SchedulesWorkbench",
            "_refresh_next_run_rendering",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/trajectory_screen.py",
            "TrajectoryScreen",
            "_poll_revision",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/video_player_screen.py",
            "VideoPlayerScreen",
            "_refresh_status",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Speech/speech_playground_pane.py",
            "SpeechPlaygroundPane",
            "_poll_audio_cpp_runtime_observation",
        ),
        # TASK-47377: the DB-size interval calls this method directly, and it
        # starts update_db_sizes as a tracked task. It used to be a
        # `lambda: app.call_later(update_db_sizes)` shim, pinned as both
        # update_db_sizes and call_later.
        (
            "set_interval",
            "tldw_chatbook/Utils/db_status_manager.py",
            "DBStatusManager",
            "start_update_task",
        ),
        (
            "set_interval",
            "tldw_chatbook/Widgets/Console/console_background_effect.py",
            "ConsoleBackgroundEffect",
            "_advance_frame",
        ),
        (
            "set_interval",
            "tldw_chatbook/Widgets/Console/console_composer_bar.py",
            "ConsoleComposerBar",
            "_toggle_cursor_blink",
        ),
        (
            "set_interval",
            "tldw_chatbook/Widgets/Console/console_prompt_queue_modal.py",
            "ConsolePromptQueueModal",
            "_poll_snapshot",
        ),
        # ConsoleSetupBackdrop was removed by TASK-33008.4; its _tick was retired by TASK-23021.
        (
            "set_interval",
            "tldw_chatbook/Widgets/Console/console_assistant_turn.py",
            "ConsoleActivityHeader",
            "_tick_raw_cli_elapsed",
        ),
        (
            "set_interval",
            "tldw_chatbook/Widgets/Console/console_transcript.py",
            "ConsoleMessageHeader",
            "_tick_raw_cli_elapsed",
        ),
        (
            "set_interval",
            "tldw_chatbook/Widgets/Console/console_video_preview.py",
            "ConsoleVideoPreview",
            "_pause_if_offscreen",
        ),
        (
            "set_interval",
            "tldw_chatbook/Widgets/Library/library_file_notes_workspace.py",
            "LibraryFileNotesWorkspace",
            "_start_poll",
        ),
        # task-32121: the folder-change busy row repaints its running entry
        # count on a patience tick; the interval only exists while a
        # structural wait is outstanding and is stopped by
        # _end_structural_wait, on_unmount and shutdown.
        (
            "set_interval",
            "tldw_chatbook/Widgets/Library/library_file_notes_workspace.py",
            "LibraryFileNotesWorkspace",
            "_update_root_surface",
        ),
        (
            "set_interval",
            "tldw_chatbook/Widgets/Persona_Widgets/persona_buddy_widget.py",
            "PersonaBuddyWidget",
            "refresh_from_controller",
        ),
        # -- TASK-34991 recap: roots that predate this pin block, acknowledged
        #    together with the classification of every `.update(` they reach.
        #    (The census now attributes methods to their DEFINING class, which
        #    is why app.TldwCli._perform_sync_log_retention retired: the method
        #    lives on LifecycleMixin, and the TldwCli spelling was a duplicate.)
        # Rearming retry chain for the Console attach reconciliation; bounded
        # by _CONSOLE_ATTACH_RECONCILIATION_RETRY_DELAYS. Reaches the general
        # Console sync chain (rails, composer, chips) -- all classified.
        (
            "rearming-set_timer",
            "tldw_chatbook/UI/Screens/chat_screen.py",
            "ChatScreen",
            "_reconcile_console_after_attach",
        ),
        # Dictation availability re-arm; reaches the composer's classified
        # composer-bar rows only.
        (
            "rearming-set_timer",
            "tldw_chatbook/UI/Console_Modules/dictation.py",
            "ConsoleDictationController",
            "_sync_console_dictation_availability",
        ),
        # Vendored fspicker listing poll. Checked with census(): no `.update(`
        # is reachable from it.
        (
            "set_interval",
            "tldw_chatbook/Third_Party/textual_fspicker/parts/progressive_directory_navigation.py",
            "ProgressiveDirectoryNavigation",
            "_poll_listing",
        ),
        # Console rail progress count. Checked with census(): no `.update(`
        # is reachable from it.
        (
            "set_interval",
            "tldw_chatbook/UI/Console_Modules/left_rail.py",
            "ConsoleLeftRail",
            "_sync_progress_count",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/LLM_Management/llamacpp_model_details.py",
            "LlamaCppModelDetails",
            "_check_current",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/LLM_Management/llamacpp_projector_controls.py",
            "LlamaCppProjectorControls",
            "_check_current",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/LLM_Management/llamacpp_runtime_controls.py",
            "LlamaCppRuntimeControls",
            "_refresh_selected_runtime",
        ),
        # 2 Hz server-state refresh; gated on the _last_refresh_gate equality
        # tuple (task-34916) -- its writes carry NOT-PER-TICK rows.
        (
            "set_interval",
            "tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py",
            "LlamaCppSetupView",
            "refresh_state",
        ),
        # MCP config save-status poll; _sync_root_save_status's projection-
        # stamp gate covers its one write.
        (
            "set_interval",
            "tldw_chatbook/UI/MCP_Modules/mcp_workbench.py",
            "MCPWorkbench",
            "_sync_local_config_save_status",
        ),
        # Buddy lifecycle decision projection; reaches only classified rows
        # (the adapter's dict/hashlib writes and the buddy modal's gated poll
        # shape).
        (
            "set_interval",
            "tldw_chatbook/UI/Navigation/buddy_management.py",
            "BuddyManagementCoordinator",
            "reconcile_scope",
        ),
        # 5 Hz backup/restore operation poll; the S19 equality gate covers its
        # status write and its _invalidate edge is one-shot per code set.
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/backup_restore_screen.py",
            "BackupRestoreScreen",
            "_refresh_status",
        ),
        # Credential-readiness polls; the cost chip sits behind
        # sync_cost_state's state-equality gate, the rest behind existing rows.
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/chat_screen.py",
            "ChatScreen",
            "_poll_console_credential_readiness",
        ),
        # Console environment poll. Checked with census(): no `.update(` is
        # reachable from it.
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/chat_screen.py",
            "ChatScreen",
            "_poll_console_environment",
        ),
        # Home auto-refresh; the header line passes layout=False (TASK-34991,
        # A/B-proved), rail/canvas sync through their own widget paths.
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/home_screen.py",
            "HomeScreen",
            "_home_auto_refresh_tick",
        ),
        # Controlled audio output confirmation modal request-liveness poll
        # (TASK-41034); dismisses if superseded, no `.update(` reachable.
        (
            "set_interval",
            "tldw_chatbook/UI/audio_output_admission.py",
            "_PlaybackConfirmation",
            "_check_request",
        ),
        # Meetings screen: the 5 Hz level/clock tick and the 1 Hz enrollment
        # countdown. The clock and countdown writes are equality-gated
        # (TASK-35028); the other two writes are one-shot/equality-gated.
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/meetings_screen.py",
            "MeetingsScreen",
            "_tick",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/meetings_screen.py",
            "MeetingsScreen",
            "_tick_countdown",
        ),
        # Personas handoff readiness poll; double equality gate covers the
        # inspector repaint.
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/personas_screen.py",
            "PersonasScreen",
            "_poll_console_handoff_readiness",
        ),
        # Scheduler-liveness line; _update_static_content's own
        # equality-gate row (above) covers its write.
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py",
            "SchedulesWorkbench",
            "_refresh_scheduler_liveness",
        ),
        # Settings subscription poll; two equality gates cover its three
        # writes.
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/settings_screen.py",
            "SettingsScreen",
            "_poll_subscription_readiness",
        ),
        # Skill recovery review modal (moved verbatim out of the retired
        # UI/Screens/skills_screen.py by task-34893): the root IS the site
        # (a constant copy in the stale-selection state, equality-gated by
        # TASK-35028).
        (
            "set_interval",
            "tldw_chatbook/UI/Library_Modules/skills_trust_modals.py",
            "SkillRecoveryReviewModal",
            "_check_selection",
        ),
        # First-run wizard busy line (TASK-34100.1): equality-gated on
        # _shown; the provider step's readiness poll is status-gated.
        (
            "set_interval",
            "tldw_chatbook/UI/Wizards/first_run_busy_status.py",
            "SetupBusyStatus",
            "_tick",
        ),
        (
            "set_interval",
            "tldw_chatbook/UI/Wizards/first_run_provider_step.py",
            "ProviderStep",
            "_refresh_subscription_readiness",
        ),
        # TASK-39129: the provider step's slow loopback re-check only starts
        # a quiet discovery worker; nothing it reaches repaints per tick.
        (
            "set_interval",
            "tldw_chatbook/UI/Wizards/first_run_provider_detection.py",
            "ProviderDetectionStep",
            "_quiet_recheck",
        ),
        # TASK-39129: Plugins' 0.5 s workspace-scope poll reloads only when
        # the registry's mutation_generation moved; its rows are below the
        # PluginsScreen comment in CLASSIFIED_SITES.
        (
            "set_interval",
            "tldw_chatbook/UI/Screens/plugins_screen.py",
            "PluginsScreen",
            "_check_scope_generation",
        ),
        # Approval/question deadline countdowns (TASK-32288 and the question
        # twin): 1 Hz countdown writes, equality-gated per TASK-35028 and
        # documented at their rows.
        (
            "set_interval",
            "tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py",
            "ChatApprovalCard",
            "_tick_deadline",
        ),
        (
            "set_interval",
            "tldw_chatbook/Widgets/Chat_Widgets/chat_question_card.py",
            "ChatQuestionCard",
            "_tick_deadline",
        ),
        # Character expression avatar: its own _paint write passes layout=
        # explicitly; the metrics_logger write it reaches is dict.update.
        (
            "set_interval",
            "tldw_chatbook/Widgets/Console/character_expression_avatar.py",
            "CharacterExpressionAvatar",
            "_tick",
        ),
        # Agent progress modal's 0.5 s poll (TASK-34991 findings at its rows).
        (
            "set_interval",
            "tldw_chatbook/Widgets/Console/console_agent_progress_modal.py",
            "ConsoleAgentProgressModal",
            "_refresh_snapshot",
        ),
        # Character context progress counts. Checked with census(): no
        # `.update(` is reachable from it.
        (
            "set_interval",
            "tldw_chatbook/Widgets/Console/console_character_context.py",
            "ConsoleCharacterContext",
            "_sync_progress_counts",
        ),
        # Session switcher's active-projection poll; snapshot equality gate.
        (
            "set_interval",
            "tldw_chatbook/Widgets/Console/console_session_switcher_modal.py",
            "ConsoleSessionSwitcherModal",
            "_poll_active_projection",
        ),
        # Console settings subscription poll; snapshot equality gate covers
        # all nine writes it reaches.
        (
            "set_interval",
            "tldw_chatbook/Widgets/Console/console_settings_modal.py",
            "ConsoleSettingsModal",
            "_poll_subscription_readiness",
        ),
        # Notes recovery dialog. Checked with census(): no `.update(` is
        # reachable from it.
        (
            "set_interval",
            "tldw_chatbook/Widgets/Library/notes_recovery_dialog.py",
            "NotesRecoveryDialog",
            "_check_current",
        ),
        # Prompt Studio dialog server/account liveness poll (#4059); dismisses
        # on mismatch, no `.update(` is reachable from it.
        (
            "set_interval",
            "tldw_chatbook/Widgets/Library/studio_compare_modal.py",
            "StudioDialog",
            "active",
        ),
        # Buddy conversation modal's change-gated poll (task-10): the whole
        # projection render sits behind the gate_key equality compare.
        (
            "set_interval",
            "tldw_chatbook/Widgets/Persona_Widgets/buddy_conversation_modal.py",
            "BuddyConversationModal",
            "_on_poll_tick",
        ),
        # Buddy speech controls' 0.5 s self-poll (TASK-34991 finding at its row).
        (
            "set_interval",
            "tldw_chatbook/Widgets/Persona_Widgets/buddy_speech_controls.py",
            "BuddySpeechControls",
            "refresh_state",
        ),
        # Buddy workspace inbox's 1 s self-poll (TASK-34991 findings at its rows).
        (
            "set_interval",
            "tldw_chatbook/Widgets/Persona_Widgets/buddy_workspace_modal.py",
            "BuddyWorkspaceModal",
            "refresh_inbox",
        ),
        # Provenance lease tick; the _expire write is a one-shot deadline edge.
        (
            "set_interval",
            "tldw_chatbook/Widgets/Settings_Widgets/personal_context_provenance.py",
            "PersonalContextProvenanceDetails",
            "_tick",
        ),
        # Folder keyword-index build poll (TASK-42147 rows at its sites).
        (
            "set_interval",
            "tldw_chatbook/Widgets/Settings_Widgets/project_index_binding_card.py",
            "ProjectIndexBindingCard",
            "_poll",
        ),
        # Change-review preparing poll; repaints only on `latest != observed`.
        (
            "set_interval",
            "tldw_chatbook/Widgets/Settings_Widgets/workspace_change_review.py",
            "WorkspaceChangeReviewPanel",
            "_poll_preparing",
        ),
        # llamacpp snapshot operation elapsed line (TASK-34991 finding at its row).
        (
            "set_interval",
            "tldw_chatbook/Widgets/llamacpp_snapshot_manager.py",
            "LlamaCppSnapshotManager",
            "_paint_elapsed",
        ),
        # -- end TASK-34991 recap roots
        (
            "set_interval",
            "tldw_chatbook/Widgets/Tamagotchi/base_tamagotchi.py",
            "BaseTamagotchi",
            "_periodic_update",
        ),
        (
            "set_interval",
            "tldw_chatbook/Widgets/Tamagotchi/base_tamagotchi.py",
            "BaseTamagotchi",
            "next_frame",
        ),
        # -- Widgets/activity_log.py: its EXPECTED_CLOCK_ROOTS pin was removed
        #    when the module was deleted with its dedicated tests (TASK-38605
        #    dead-code purge; no importer anywhere in the repo). The file no
        #    longer exists, so it contributes no clock roots or update sites.
        (
            "set_interval",
            "tldw_chatbook/Widgets/audio_troubleshooting_dialog.py",
            "AudioTroubleshootingDialog",
            "_update_level_meter",
        ),
        (
            "set_interval",
            "tldw_chatbook/Widgets/splash_screen.py",
            "SplashScreen",
            "_update_animation",
        ),
        (
            "set_interval",
            "tldw_chatbook/Widgets/status_dashboard.py",
            "StatusDashboard",
            "_update_time_display",
        ),
        (
            "set_interval",
            "tldw_chatbook/app_lifecycle.py",
            "LifecycleMixin",
            "_perform_change_review_retention",
        ),
        (
            "set_interval",
            "tldw_chatbook/app_lifecycle.py",
            "LifecycleMixin",
            "_perform_sync_log_retention",
        ),
        # TASK-34991: retired the app.TldwCli._perform_sync_log_retention pin.
        # The census attributes the method to its DEFINING class
        # (app_lifecycle.LifecycleMixin, pinned above); TldwCli only inherits
        # it, so the TldwCli spelling was a duplicate row, not a second clock.
        (
            "set_interval",
            "tldw_chatbook/app.py",
            "TldwCli",
            "_reconcile_boot_worker_slots",
        ),
        (
            "set_interval",
            "tldw_chatbook/app.py",
            "TldwCli",
            "_record_ui_heartbeat",
        ),
        (
            "set_interval",
            "tldw_chatbook/app_lifecycle.py",
            "LifecycleMixin",
            "perform_media_cleanup",
        ),
        # 2026-12-13, PR #4140 (TASK-45782): 60 s background poll for enrolled
        # Notes deletion receipts and approved portable library sync; reaches
        # no Static.update() calls (verified by census).
        (
            "set_interval",
            "tldw_chatbook/app_startup.py",
            None,
            "_poll_enrolled_notes_deletions",
        ),
    }
)


# ---------------------------------------------------------------------------
# census machinery
# ---------------------------------------------------------------------------


class _Module:
    __slots__ = ("path", "tree", "dotted", "classes", "methods", "funcs", "enclosing")

    def __init__(self, path: Path, tree: ast.Module, dotted: str) -> None:
        self.path = path
        self.tree = tree
        self.dotted = dotted
        self.classes: dict[str, ast.ClassDef] = {}
        self.methods: dict[tuple[str, str], ast.AST] = {}
        self.funcs: dict[str, ast.AST] = {}
        self.enclosing: dict[ast.AST, tuple[str | None, str | None]] = {}


def _registry_lookup(expr: ast.AST) -> str | None:
    """The registry ``expr`` reads (``REG.get(...)`` or ``REG[...]``), if any."""
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "get"
    ):
        expr = expr.func.value
    elif isinstance(expr, ast.Subscript):
        expr = expr.value
    else:
        return None
    if isinstance(expr, ast.Name) and expr.id in DISPATCH_REGISTRIES:
        return expr.id
    return None


def _dispatch_registry(func_node: ast.AST, call: ast.Call) -> str | None:
    """The registry a member call dispatches through, if its receiver is a
    registry lookup or a name ``func_node`` binds from one."""
    if not isinstance(call.func, ast.Attribute):
        return None
    receiver = call.func.value
    direct = _registry_lookup(receiver)
    if direct is not None or not isinstance(receiver, ast.Name):
        return direct
    for sub in ast.walk(func_node):
        if isinstance(sub, ast.NamedExpr):
            targets, value = [sub.target], sub.value
        elif isinstance(sub, ast.Assign):
            targets, value = sub.targets, sub.value
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == receiver.id for t in targets):
            if (found := _registry_lookup(value)) is not None:
                return found
    return None


def _registered_classes(module: "_Module") -> dict[str, list[str]]:
    """Classes whose instances ``module`` registers in a dispatch registry."""
    instances: dict[str, str] = {}
    registries: dict[str, list[str]] = {}
    for stmt in module.tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            target, value = stmt.target, stmt.value
        else:
            continue
        if not isinstance(target, ast.Name):
            continue
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            instances[target.id] = value.func.id
        if target.id in DISPATCH_REGISTRIES and isinstance(value, ast.Dict):
            classes = []
            for item in value.values:
                if isinstance(item, ast.Name):
                    cls = instances.get(item.id)
                elif isinstance(item, ast.Call) and isinstance(item.func, ast.Name):
                    cls = item.func.id
                else:
                    cls = None
                if cls in module.classes:
                    classes.append(cls)
            registries[target.id] = classes
    return registries


def _callee(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _callback_names(arg: ast.AST) -> list[str]:
    """Method/function names a timer callback argument can refer to."""
    names: list[str] = []
    if isinstance(arg, ast.Attribute):
        names.append(arg.attr)
    elif isinstance(arg, ast.Name):
        names.append(arg.id)
    elif isinstance(arg, ast.Lambda):
        for call in (n for n in ast.walk(arg) if isinstance(n, ast.Call)):
            names.append(_callee(call))
            # `lambda: app.call_later(self.update_db_sizes)` runs
            # update_db_sizes per tick; the shim's argument is the real
            # callback (TASK-23028).
            if _callee(call) in DEFERRAL_SHIMS and call.args:
                names.extend(_callback_names(call.args[0]))
    elif isinstance(arg, ast.Call) and _callee(arg) == "partial" and arg.args:
        names.extend(_callback_names(arg.args[0]))
    return [name for name in names if name]


def _index_enclosing(tree: ast.Module) -> dict[ast.AST, tuple[str | None, str | None]]:
    out: dict[ast.AST, tuple[str | None, str | None]] = {}

    def walk(node: ast.AST, cls: str | None, fn: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            child_cls, child_fn = cls, fn
            if isinstance(child, ast.ClassDef):
                child_cls, child_fn = child.name, None
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                child_fn = child.name
            out[child] = (child_cls, child_fn)
            walk(child, child_cls, child_fn)

    walk(tree, None, None)
    return out


def _parent_map(tree: ast.Module) -> dict[ast.AST, ast.AST]:
    """child -> parent for every node. Built lazily, per clock-bearing module."""
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _enclosing_callables(node: ast.AST, parents: dict[ast.AST, ast.AST]):
    """Innermost-first lambdas/defs enclosing *node*."""
    chain = []
    current: ast.AST | None = node
    while (current := parents.get(current)) is not None:
        if isinstance(current, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)):
            chain.append(current)
    return chain


def _param_names(fn) -> set[str]:
    args = fn.args
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names


def _exposed_name(fn, parents: dict[ast.AST, ast.AST]) -> str | None:
    """The name a pass-through wrapper's CALLERS use for it.

    A ``def`` is exposed as its own name. A lambda is exposed as the keyword
    argument it is passed as (``create_interval=lambda ...`` -- the Console
    wiring shape), or the assignment target it is bound to. Anything else
    (a bare positional lambda, a lambda in a data structure) has no name the
    census could match call sites against, so it returns None and the caller
    fails loudly.
    """
    if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return fn.name
    binder = parents.get(fn)
    if isinstance(binder, ast.keyword):
        return binder.arg
    if isinstance(binder, ast.Assign) and len(binder.targets) == 1:
        target = binder.targets[0]
        if isinstance(target, ast.Name):
            return target.id
        if isinstance(target, ast.Attribute):
            return target.attr
    if isinstance(binder, ast.AnnAssign):
        if isinstance(binder.target, ast.Name):
            return binder.target.id
        if isinstance(binder.target, ast.Attribute):
            return binder.target.attr
    return None


# ---------------------------------------------------------------------------
# receiver typing (TASK-23028)
# ---------------------------------------------------------------------------
#
# dict/set `.update()` is indistinguishable from `Static.update()` by callee
# name alone. A receiver is auto-classified NOT-A-WIDGET only on positive
# proof: EVERY binding of that name in the relevant scope is a dict/set
# constructor expression (or carries a dict/set-rooted annotation), and at
# least one such binding exists. One unprovable binding, a tuple-unpack, a
# loop target, a bare parameter -- and the site needs a CLASSIFIED_SITES row
# instead. The inference can therefore only err toward RED.

_COLLECTION_CONSTRUCTORS = frozenset(
    {"dict", "set", "frozenset", "defaultdict", "Counter", "OrderedDict", "ChainMap"}
)
_COLLECTION_ANNOTATION_ROOTS = frozenset(
    {
        "dict",
        "Dict",
        "defaultdict",
        "DefaultDict",
        "OrderedDict",
        "Counter",
        "MutableMapping",
        "Mapping",
        "ChainMap",
        "set",
        "Set",
        "frozenset",
        "FrozenSet",
        "MutableSet",
        "AbstractSet",
    }
)


def _annotation_root(node: ast.AST | None) -> str | None:
    while isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.split("[", 1)[0].strip().rsplit(".", 1)[-1]
    return None


def _provable_collection_value(node: ast.AST | None) -> bool:
    if isinstance(node, (ast.Dict, ast.Set, ast.DictComp, ast.SetComp)):
        return True
    if isinstance(node, ast.Call) and _callee(node) in _COLLECTION_CONSTRUCTORS:
        return True
    return False


def _provable_collection_annotation(node: ast.AST | None) -> bool:
    return _annotation_root(node) in _COLLECTION_ANNOTATION_ROOTS


def _name_bound_in(target: ast.AST, name: str) -> bool:
    """Does *target* REBIND the bare name?

    Store-context only: ``x[k] = v`` and ``x.y = v`` mutate ``x`` (its Name
    loads), they do not rebind it -- treating them as bindings made the
    inference reject every dict a function ever writes a key into.
    """
    return any(
        isinstance(sub, ast.Name) and sub.id == name and isinstance(sub.ctx, ast.Store)
        for sub in ast.walk(target)
    )


def _local_receiver_is_collection(func_node: ast.AST, name: str) -> bool:
    """True iff every binding of local *name* in *func_node* proves dict/set."""
    provable = 0
    for arg in (
        *func_node.args.posonlyargs,
        *func_node.args.args,
        *func_node.args.kwonlyargs,
    ):
        if arg.arg == name:
            if _provable_collection_annotation(arg.annotation):
                provable += 1
            else:
                return False
    for extra in (func_node.args.vararg, func_node.args.kwarg):
        if extra is not None and extra.arg == name:
            return False
    for node in ast.walk(func_node):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    if _provable_collection_value(node.value):
                        provable += 1
                    else:
                        return False
                elif not isinstance(target, ast.Name) and _name_bound_in(target, name):
                    return False  # tuple/star unpack: type unknowable
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name:
                if _provable_collection_value(
                    node.value
                ) or _provable_collection_annotation(node.annotation):
                    provable += 1
                else:
                    return False
        elif isinstance(node, ast.NamedExpr):
            if isinstance(node.target, ast.Name) and node.target.id == name:
                if _provable_collection_value(node.value):
                    provable += 1
                else:
                    return False
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            if _name_bound_in(node.target, name):
                return False
        elif isinstance(node, ast.comprehension):
            if _name_bound_in(node.target, name):
                return False
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None and _name_bound_in(
                    item.optional_vars, name
                ):
                    return False
        elif isinstance(node, ast.ExceptHandler):
            if node.name == name:
                return False
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            if name in node.names:
                return False
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if (alias.asname or alias.name.split(".")[0]) == name:
                    return False
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node is not func_node and node.name == name:
                return False
    return provable > 0


def _is_self_attr_store(node: ast.AST, attr: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr == attr
        and isinstance(node.ctx, ast.Store)
    )


def _self_attr_is_collection(class_node: ast.ClassDef | None, attr: str) -> bool:
    """True iff every ``self.<attr>`` binding in the class proves dict/set.

    ``self.<attr>[k] = v`` is a mutation, not a rebinding (the Attribute
    loads), so it neither proves nor disproves. A rebinding buried in a
    tuple-unpack target has an unknowable type and disqualifies.
    """
    if class_node is None:
        return False
    provable = 0
    for node in ast.walk(class_node):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if _is_self_attr_store(target, attr):
                    if _provable_collection_value(node.value):
                        provable += 1
                    else:
                        return False
                elif any(_is_self_attr_store(sub, attr) for sub in ast.walk(target)):
                    return False  # tuple/star unpack: type unknowable
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            hit = _is_self_attr_store(target, attr) or (
                isinstance(target, ast.Name) and target.id == attr
            )
            if hit:
                if _provable_collection_value(
                    node.value
                ) or _provable_collection_annotation(node.annotation):
                    provable += 1
                else:
                    return False
    return provable > 0


def _receiver_is_provably_collection(
    module: "_Module", klass: str | None, func_node: ast.AST, call: ast.Call
) -> bool:
    """dict/set proof for the ``.update(`` receiver, or False (needs a row)."""
    receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
    if isinstance(receiver, ast.Name):
        return _local_receiver_is_collection(func_node, receiver.id)
    if (
        isinstance(receiver, ast.Attribute)
        and isinstance(receiver.value, ast.Name)
        and receiver.value.id == "self"
        and klass is not None
    ):
        return _self_attr_is_collection(module.classes.get(klass), receiver.attr)
    return False


def _index_module(path: Path, tree: ast.Module, dotted: str) -> _Module:
    module = _Module(path, tree, dotted)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            module.classes[node.name] = node
            for sub in ast.walk(node):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    module.methods[(node.name, sub.name)] = sub
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            module.funcs[node.name] = node
    module.enclosing = _index_enclosing(tree)
    return module


@lru_cache(maxsize=1)
def _load_package() -> dict[str, _Module]:
    modules: dict[str, _Module] = {}
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeDecodeError):  # pragma: no cover
            continue
        dotted = ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
        modules[dotted] = _index_module(path, tree, dotted)
    return modules


def _modules_from_source(
    source: str, filename: str = "timer_census_fixture.py"
) -> dict[str, _Module]:
    """A one-module package for fixture/mutation tests of the census machinery.

    The path is synthesized under the real PACKAGE_ROOT so relative-path
    computation matches production; nothing is written to disk.
    """
    tree = ast.parse(textwrap.dedent(source))
    path = PACKAGE_ROOT / filename
    dotted = ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
    return {dotted: _index_module(path, tree, dotted)}


class _CallGraph:
    def __init__(self, modules: dict[str, _Module]) -> None:
        self.modules = modules
        self.by_method: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.bases: dict[tuple[str, str], list[str]] = {}
        #: registry name -> the (module, class) of each instance registered.
        self.registered: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for dotted, module in modules.items():
            for cls, method in module.methods:
                self.by_method[method].append((dotted, cls))
            for registry, classes in _registered_classes(module).items():
                self.registered[registry].extend((dotted, cls) for cls in classes)
            for cls, node in module.classes.items():
                names = []
                for base in node.bases:
                    if isinstance(base, ast.Name):
                        names.append(base.id)
                    elif isinstance(base, ast.Attribute):
                        names.append(base.attr)
                self.bases[(dotted, cls)] = names

    def resolve(self, dotted: str, cls: str | None, name: str):
        module = self.modules.get(dotted)
        if module is None:
            return None
        if cls and (cls, name) in module.methods:
            return (dotted, cls, name, module.methods[(cls, name)])
        for base in self.bases.get((dotted, cls or ""), []):
            if (base, name) in module.methods:
                return (dotted, base, name, module.methods[(base, name)])
        if name in module.funcs:
            return (dotted, None, name, module.funcs[name])
        return None

    def resolve_anywhere(self, dotted: str, cls: str | None, name: str):
        """resolve(), then the unique-global-candidate fallback."""
        target = self.resolve(dotted, cls, name)
        if target is None:
            candidates = self.by_method.get(name, [])
            if len(candidates) == 1:
                target = self.resolve(candidates[0][0], candidates[0][1], name)
        return target

    def reachable(self, dotted: str, cls: str | None, name: str) -> Iterator[tuple]:
        start = self.resolve_anywhere(dotted, cls, name)
        if start is None:
            return
        seen: set[tuple[str, str | None, str]] = set()
        frontier = [(start, 1)]
        while frontier:
            nxt = []
            for (mod, klass, meth, node), depth in frontier:
                key = (mod, klass, meth)
                if key in seen:
                    continue
                seen.add(key)
                yield (mod, klass, meth, node)
                if depth >= MAX_CALL_DEPTH:
                    continue
                for call in (n for n in ast.walk(node) if isinstance(n, ast.Call)):
                    callee = _callee(call)
                    if not callee:
                        continue
                    targets = [self.resolve_anywhere(mod, klass, callee)]
                    if (registry := _dispatch_registry(node, call)) is not None:
                        targets.extend(
                            self.resolve(entry_mod, entry_cls, callee)
                            for entry_mod, entry_cls in self.registered[registry]
                        )
                    for target in targets:
                        if target and (target[0], target[1], target[2]) not in seen:
                            nxt.append((target, depth + 1))
            frontier = nxt


def _collect_clock_roots(
    modules: dict[str, _Module], graph: "_CallGraph"
) -> tuple[list[tuple[str, str, str | None, str]], dict[tuple[str, str, str], str]]:
    """Every *repeating* clock in the package, plus every root that FAILED.

    Returns ``(roots, problems)``.

    ``roots`` entries are ``(kind, module, class, callback_name)``. Kinds:
    the interval-family callee as spelled (``set_interval``,
    ``_set_interval``, ``_create_interval``, ...) and ``rearming-set_timer``
    (a method that schedules itself again -- an interval written as a chain
    of one-shots, which is how the Persona Buddy frame clock is spelled).

    ``problems`` entries are keyed ``(relpath, Class.method, call_text)`` and
    describe a clock constructor call whose callback the census could NOT
    resolve into the call graph. Silence here was TASK-23028's defect: two
    such roots contributed nothing for weeks and nothing noticed. The one
    legitimate unresolvable shape -- a pass-through wrapper
    (``lambda seconds, callback: screen.set_interval(seconds, callback)``,
    or a ``*args`` forwarder) -- is recognized and excused ONLY when the
    wrapper is exposed under a name inside the ``CLOCK_CALLEE_RE`` family,
    because that is what makes its own call sites census-visible.
    """
    roots: list[tuple[str, str, str | None, str]] = []
    problems: dict[tuple[str, str, str], str] = {}
    for dotted, module in modules.items():
        parents: dict[ast.AST, ast.AST] | None = None
        for node in ast.walk(module.tree):
            if not (
                isinstance(node, ast.Call) and CLOCK_CALLEE_RE.match(_callee(node))
            ):
                continue
            kind = _callee(node)
            cls, fn = module.enclosing.get(node, (None, None))
            names: list[str] = []
            if len(node.args) > 1:
                names.extend(_callback_names(node.args[1]))
            for keyword in node.keywords:
                if keyword.arg == "callback":
                    names.extend(_callback_names(keyword.value))
            if parents is None:
                parents = _parent_map(module.tree)
            enclosing = _enclosing_callables(node, parents)
            # A callback name that is a PARAMETER of an enclosing callable is
            # that parameter, not a package symbol: barring it from graph
            # resolution is load-bearing. The wiring lambda
            # `lambda seconds, callback: screen.set_interval(seconds, callback)`
            # once resolved `callback` to the single package method of that
            # name -- a bogus root that also swallowed the pass-through check.
            shadowed = {
                name
                for name in names
                if any(name in _param_names(c) for c in enclosing)
            }
            resolved = [
                name
                for name in names
                if name not in shadowed and graph.resolve_anywhere(dotted, cls, name)
            ]
            if resolved:
                for name in resolved:
                    roots.append((kind, dotted, cls, name))
                continue

            # Nothing resolved. The only excusable shape is a pass-through
            # wrapper whose exposed name is itself in the clock family.
            rel = module.path.relative_to(REPO_ROOT).as_posix()
            where = f"{cls}.{fn}"
            call_text = ast.unparse(node)
            starred = {
                arg.value.id
                for arg in node.args
                if isinstance(arg, ast.Starred) and isinstance(arg.value, ast.Name)
            }
            wrapper = None
            for candidate in enclosing:
                params = _param_names(candidate)
                if names and set(names) <= params:
                    wrapper = candidate
                    break
                if not names and starred and starred <= params:
                    wrapper = candidate
                    break
            if wrapper is not None:
                exposed = _exposed_name(wrapper, parents)
                if exposed is not None and CLOCK_CALLEE_RE.match(exposed):
                    continue  # its call sites are clock roots in their own right
                problems[(rel, where, call_text)] = (
                    f"pass-through interval wrapper exposed as {exposed!r}: the "
                    "census can only see its call sites if the wrapper's name "
                    "matches ^_?(create|set)_interval$. Rename the wrapper into "
                    "that family, or add a CLASSIFIED_ROOTS row saying why its "
                    "callbacks need no census."
                )
                continue
            problems[(rel, where, call_text)] = (
                "repeating-clock callback resolves to NOTHING in the package "
                f"call graph (candidate names: {sorted(set(names)) or '<none>'}). "
                "An unresolved root silently censuses nothing -- name the real "
                "callback so the census can follow it, or add a "
                "CLASSIFIED_ROOTS row saying why it cannot."
            )
        for (cls, method), node in module.methods.items():
            for call in (n for n in ast.walk(node) if isinstance(n, ast.Call)):
                if _callee(call) != ONE_SHOT_CLOCK:
                    continue
                names = _callback_names(call.args[1]) if len(call.args) > 1 else []
                for keyword in call.keywords:
                    if keyword.arg == "callback":
                        names.extend(_callback_names(keyword.value))
                # A same-class launcher may hand this body to Textual's
                # finite worker manager instead of awaiting it on the pump.
                # Keep that exact one-hop back-edge visible in the census.
                for name in tuple(names):
                    launcher = module.methods.get((cls, name))
                    if launcher is None:
                        continue
                    if any(
                        isinstance(edge, ast.Call)
                        and ast.unparse(edge.func)
                        in {"self.run_worker", "self.run_exclusive_worker"}
                        and edge.args
                        and isinstance(edge.args[0], ast.Attribute)
                        and ast.unparse(edge.args[0]) == f"self.{method}"
                        for edge in ast.walk(launcher)
                    ):
                        names.append(method)
                if method in names:
                    roots.append((f"rearming-{ONE_SHOT_CLOCK}", dotted, cls, method))
    return roots, problems


def _receiver(call: ast.Call) -> str | None:
    if not isinstance(call.func, ast.Attribute):
        return None
    try:
        return ast.unparse(call.func.value)
    except Exception:  # pragma: no cover
        return None


def _repaint_static_receiver(call: ast.Call) -> str | None:
    """Return the widget expression passed to ``repaint_static(widget, ...)``."""
    target = (
        call.args[0]
        if call.args
        else next((kw.value for kw in call.keywords if kw.arg == "widget"), None)
    )
    if target is None:
        if any(kw.arg is None for kw in call.keywords):
            return "<**kwargs>"
        return None
    try:
        return ast.unparse(target)
    except (AttributeError, TypeError, ValueError):  # pragma: no cover
        return None


def _repaint_static_is_ungated_layout(call: ast.Call) -> bool:
    """True when ``repaint_static`` may perform an un-gated layout pass.

    ``repaint_static`` defaults to ``layout=False`` and ``skip_unchanged=True``.
    Fail closed on non-constant ``skip_unchanged=`` values and ``**kwargs``
    spreads whenever ``layout`` is not statically ``False`` and
    ``skip_unchanged`` is not statically ``True``.
    """
    has_spread = any(kw.arg is None for kw in call.keywords)
    layout_kw = next((kw.value for kw in call.keywords if kw.arg == "layout"), None)
    skip_kw = next(
        (kw.value for kw in call.keywords if kw.arg == "skip_unchanged"), None
    )
    layout_may_be_true = (
        has_spread
        if layout_kw is None
        else not (isinstance(layout_kw, ast.Constant) and layout_kw.value is False)
    )
    skip_may_be_false = (
        has_spread
        if skip_kw is None
        else not (isinstance(skip_kw, ast.Constant) and skip_kw.value is True)
    )
    return layout_may_be_true and skip_may_be_false


@lru_cache(maxsize=1)
def _package_graph() -> "_CallGraph":
    return _CallGraph(_load_package())


@lru_cache(maxsize=1)
def _package_clock_roots():
    """(roots, problems) for the real package, computed once per process."""
    return _collect_clock_roots(_load_package(), _package_graph())


def census(
    modules: dict[str, _Module] | None = None,
) -> dict[tuple[str, str, str], dict]:
    """Every ``.update(`` reachable from a repeating clock.

    Keyed ``(file, enclosing Class.method, receiver expression)``. The
    enclosing function is part of the key on purpose: a first draft keyed only
    ``(file, receiver)`` and the un-fixed ``SplashScreen._update_animation``
    site SURVIVED its mutation, because ``_display_static_fallback`` in the
    same module writes to a local also named ``display`` and its allowlist
    entry covered both.

    Receivers the AST PROVES to be dict/set collections (see
    ``_receiver_is_provably_collection``) are excluded here rather than
    carried as NOT-A-WIDGET rows; every unprovable receiver still lands in
    the census and must be classified.

    Args:
        modules: Override for fixture/mutation tests; defaults to the parsed
            package.
    """
    if modules is None:
        modules = _load_package()
        graph = _package_graph()
        roots, _problems = _package_clock_roots()
    else:
        graph = _CallGraph(modules)
        roots, _problems = _collect_clock_roots(modules, graph)
    found: dict[tuple[str, str, str], dict] = {}
    for kind, dotted, cls, callback in roots:
        for mod, klass, meth, node in graph.reachable(dotted, cls, callback):
            module = modules[mod]
            rel = module.path.relative_to(REPO_ROOT).as_posix()
            for call in (n for n in ast.walk(node) if isinstance(n, ast.Call)):
                callee = _callee(call)
                if callee == "repaint_static":
                    if not _repaint_static_is_ungated_layout(call):
                        continue
                    receiver = _repaint_static_receiver(call)
                    if receiver is None:
                        continue
                    explicit = False
                elif callee == "update":
                    receiver = _receiver(call)
                    if receiver is None:
                        continue
                    if _receiver_is_provably_collection(module, klass, node, call):
                        continue
                    explicit = any(kw.arg == "layout" for kw in call.keywords)
                else:
                    continue
                record = found.setdefault(
                    (rel, f"{klass}.{meth}", receiver),
                    {"lines": set(), "explicit": True, "roots": set()},
                )
                record["lines"].add(call.lineno)
                record["explicit"] = record["explicit"] and explicit
                record["roots"].add(
                    f"[{kind}] {dotted.split('.')[-1]}:{cls}.{callback}"
                )
    return found


@pytest.fixture(autouse=True)
def cleanup_file_descriptors() -> Iterator[None]:
    """Skip the root conftest's periodic ``gc.collect()`` in this pure-AST census.

    Overrides the root fixture of this name. Nothing here mounts an app, and
    while the package AST is cached a full collection walks ~13M objects
    (about 3 s each, TASK-39125).
    """
    yield


@pytest.fixture(autouse=True, scope="module")
def _release_package_ast() -> Iterator[None]:
    """Free the cached whole-package AST before the next test file (TASK-39125)."""
    yield
    for cached in (_load_package, _package_graph, _package_clock_roots):
        cached.cache_clear()


@pytest.fixture(scope="module")
def timer_path_census() -> dict[tuple[str, str, str], dict]:
    """Build the census once for the whole module.

    Module-scoped because :func:`census` parses every file in the package
    (1,889 modules at the time of writing) and every test below asks the same
    question of the same answer.

    Returns:
        The mapping :func:`census` returns -- see its docstring for the key
        and the per-site record.
    """
    return census()


# ---------------------------------------------------------------------------
# the guard
# ---------------------------------------------------------------------------


def test_census_actually_finds_the_known_clock_roots() -> None:
    """The census must be proven to see, or the guard below passes vacuously.

    A silently-broken AST walker that returns nothing would make every other
    assertion in this module green. This pins the floor and names three roots
    that must be found: an app-wide interval, the animation clock TASK-21595
    fixed, and the self-rearming one-shot chain that the naive
    "grep for set_interval" version of this census would miss entirely.
    """
    roots, _problems = _package_clock_roots()
    assert len(roots) >= 30, f"census collapsed to {len(roots)} clock roots"

    flattened = {
        (dotted.split(".")[-1], cls, name) for _kind, dotted, cls, name in roots
    }
    assert ("splash_screen", "SplashScreen", "_update_animation") in flattened
    assert (
        "console_composer_bar",
        "ConsoleComposerBar",
        "_toggle_cursor_blink",
    ) in flattened, "the TASK-21692 blink clock disappeared from the census"

    # TASK-23028 regression pins: the clocks the exact-name matcher missed.
    assert (
        "realtime",
        "ConsoleRealtimeController",
        "_tick_console_realtime",
    ) in flattened, (
        "the 10 Hz Console realtime clock (spelled `self._set_interval(...)` "
        "through a constructor-injected callable) left the census again"
    )
    assert (
        "fleet",
        "ConsoleFleetLifecycleController",
        "_console_fleet_survivor_tick",
    ) in flattened, (
        "the fleet survivor tick (spelled `self._create_interval(...)`) left "
        "the census again"
    )
    # TASK-47377 retired the package's last real deferral shim (the DB-size
    # poll's `lambda: app.call_later(update_db_sizes)`);
    # test_deferral_shim_callback_resolves_through keeps that shape covered.
    assert (
        "db_status_manager",
        "DBStatusManager",
        "start_update_task",
    ) in flattened, "the DB-size poll's callback left the census"

    rearming = {r for r in roots if r[0].startswith("rearming-")}
    assert rearming, (
        "no self-rearming set_timer found -- an interval spelled as a chain of "
        "one-shots is exactly the shape a set_interval-only sweep misses"
    )


def test_no_timer_path_update_defaults_to_layout_true(timer_path_census) -> None:
    """Every clock-reachable ``.update(`` is classified.

    Either the call passes ``layout=`` explicitly, or ``CLASSIFIED_SITES`` says
    why it does not have to. A new repaint on a timer lands here unclassified
    and fails, which is the only signal this cost ever gets -- no other test in
    the suite counts layout operations.
    """
    unclassified = sorted(
        (path, qualname, receiver, sorted(rec["lines"]), sorted(rec["roots"]))
        for (path, qualname, receiver), rec in timer_path_census.items()
        if not rec["explicit"] and (path, qualname, receiver) not in CLASSIFIED_SITES
    )
    assert not unclassified, (
        "These `.update(` calls are reachable from a repeating clock and do not "
        "pass `layout=`. Static.update defaults to layout=True, so each of "
        "these arms a whole screen reflow per tick.\n\n"
        "Fix by either passing `layout=False` (only where the rendered size "
        "genuinely cannot change -- prove it with a geometry-equivalence A/B, "
        "see Tests/UI/test_timer_path_layout_cost.py), or by adding an entry to "
        "CLASSIFIED_SITES saying why it does not need to.\n\n"
        + "\n".join(
            f"  {path}:{lines} in {qualname} recv={receiver!r}\n      via {roots[:2]}"
            for path, qualname, receiver, lines, roots in unclassified
        )
    )


def test_classified_sites_are_not_stale(timer_path_census) -> None:
    """Every classification still names a real ``.update(`` call.

    A refactor that deletes or renames one of these should retire its entry
    rather than leave folklore behind. Deliberately lenient about
    *reachability* (a call chain moving around is not a finding), strict about
    the call still existing.
    """
    stale: list[str] = []
    for (rel, qualname, receiver), reason in sorted(CLASSIFIED_SITES.items()):
        path = REPO_ROOT / rel
        if not path.exists():
            stale.append(f"  {rel}: file no longer exists ({reason})")
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:  # pragma: no cover
            continue
        enclosing = _index_enclosing(tree)
        live: set[tuple[str, str | None]] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            callee = _callee(node)
            if callee == "update":
                live.add(
                    (
                        "{}.{}".format(*enclosing.get(node, (None, None))),
                        _receiver(node),
                    )
                )
            elif callee == "repaint_static" and _repaint_static_is_ungated_layout(node):
                live.add(
                    (
                        "{}.{}".format(*enclosing.get(node, (None, None))),
                        _repaint_static_receiver(node),
                    )
                )
        if (qualname, receiver) not in live:
            stale.append(
                f"  {rel}: no `.update(` on {receiver!r} in {qualname} any more "
                f"({reason})"
            )
    assert not stale, "Stale CLASSIFIED_SITES entries:\n" + "\n".join(stale)


def test_every_classification_states_a_kind() -> None:
    """Reasons must carry one of the four kinds, not just prose.

    A reason that does not say *which* kind of exemption it is claiming cannot
    be reviewed, and "documented" would degrade into "mentioned".
    """
    kinds = ("NOT-A-WIDGET:", "NEEDS-LAYOUT:", "NOT-PER-TICK:", "UNREACHABLE:")
    bad = [
        f"  {rel} / {qualname} / {receiver}: {reason}"
        for (rel, qualname, receiver), reason in sorted(CLASSIFIED_SITES.items())
        if not reason.startswith(kinds)
    ]
    assert not bad, f"Classifications must start with one of {kinds}:\n" + "\n".join(
        bad
    )


# ---------------------------------------------------------------------------
# the guard, part 2: clock roots themselves (TASK-23028)
# ---------------------------------------------------------------------------


def test_clock_roots_all_resolve_loudly() -> None:
    """A clock root the census cannot follow FAILS -- silence is the defect.

    Two roots resolved to nothing for weeks and nothing noticed: the wiring
    lambda recorded its own *parameter* name, and the db-status root recorded
    ``call_later`` instead of the real callback. Both walked zero methods and
    censused zero repaints, while the module stayed green.
    """
    _roots, problems = _package_clock_roots()
    unexplained = {
        key: detail for key, detail in problems.items() if key not in CLASSIFIED_ROOTS
    }
    assert not unexplained, (
        "Repeating-clock roots the census cannot follow (each one censuses "
        "NOTHING until fixed):\n\n"
        + "\n".join(
            f"  {rel} in {where}\n    {call_text}\n    -> {detail}"
            for (rel, where, call_text), detail in sorted(unexplained.items())
        )
    )
    stale = set(CLASSIFIED_ROOTS) - set(problems)
    assert not stale, (
        "CLASSIFIED_ROOTS rows whose root now resolves (or no longer exists) "
        "-- retire them:\n" + "\n".join(f"  {row}" for row in sorted(stale))
    )


def test_clock_root_set_is_pinned() -> None:
    """The root SET is the evidence, never the root count.

    In the window that motivated TASK-23028 the count held at 35 while one
    root silently left the census and another arrived. Equality on the full
    set makes both directions loud.
    """
    modules = _load_package()
    roots, _problems = _package_clock_roots()
    rel_of = {
        dotted: module.path.relative_to(REPO_ROOT).as_posix()
        for dotted, module in modules.items()
    }
    actual = frozenset(
        (kind, rel_of[dotted], cls, name) for kind, dotted, cls, name in roots
    )
    new = actual - EXPECTED_CLOCK_ROOTS
    gone = EXPECTED_CLOCK_ROOTS - actual
    message = []
    if new:
        message.append(
            "NEW repeating-clock roots. Before adding each to "
            "EXPECTED_CLOCK_ROOTS, check what its callback repaints: every "
            "`.update(` it reaches must pass layout= or carry a "
            "CLASSIFIED_SITES row.\n" + "\n".join(f"  + {root}" for root in sorted(new))
        )
    if gone:
        message.append(
            "Clock roots DISAPPEARED from the census. If the timer was "
            "genuinely removed, retire its pin; if it was renamed or "
            "re-wired, make sure the census still sees it under the new "
            "spelling before touching the pin.\n"
            + "\n".join(f"  - {root}" for root in sorted(gone))
        )
    assert actual == EXPECTED_CLOCK_ROOTS, "\n\n".join(message)


# ---------------------------------------------------------------------------
# mutation fixtures: each TASK-23028 blind spot, reintroduced, must go RED
# ---------------------------------------------------------------------------
#
# Each fixture is the minimal module that exhibits one of the shapes the
# census was blind to. The assertions are phrased as "the detector fires",
# so deleting or weakening a detector turns exactly its fixture red.


def test_wrapper_spelled_interval_is_censused() -> None:
    """Defect 1: `self._set_interval(...)` is a clock, not a mystery callable.

    This is the exact shape of the 10 Hz Console realtime clock that left the
    census silently: a constructor-injected callable named into the
    ``_set_interval`` family. Reverting CLOCK_CALLEE_RE to the exact name
    ``set_interval`` turns this red.
    """
    modules = _modules_from_source(
        """
        class InjectedClockWidget:
            def __init__(self, set_interval):
                self._set_interval = set_interval

            def start(self):
                self._set_interval(0.1, self._tick)

            def _tick(self):
                self.status.update("tick")
        """
    )
    roots, problems = _collect_clock_roots(modules, _CallGraph(modules))
    assert not problems
    assert [(k, c, n) for k, _d, c, n in roots] == [
        ("_set_interval", "InjectedClockWidget", "_tick")
    ]
    sites = census(modules)
    key = (
        "tldw_chatbook/timer_census_fixture.py",
        "InjectedClockWidget._tick",
        "self.status",
    )
    assert key in sites and not sites[key]["explicit"], (
        "the wrapper-spelled clock's repaint did not reach the census"
    )


def test_worker_backed_retry_remains_a_clock_root() -> None:
    """A finite worker launcher must not hide its body's rearming timer."""
    modules = _modules_from_source(
        """
        class RetryWorker:
            def launch(self):
                self.run_worker(self.reconcile, group="retry", exclusive=False)

            async def reconcile(self):
                self.status.update("n")
                self.set_timer(0.1, self.launch)
        """
    )
    roots, problems = _collect_clock_roots(modules, _CallGraph(modules))
    assert not problems
    assert len(roots) == 1
    assert roots[0][0:1] + roots[0][2:] == (
        "rearming-set_timer", "RetryWorker", "reconcile"
    )
    assert (
        "tldw_chatbook/timer_census_fixture.py",
        "RetryWorker.reconcile",
        "self.status",
    ) in census(modules)


def test_registry_dispatch_reaches_every_registered_member() -> None:
    """TASK-1378.2: ``registered = CATEGORY_PANELS.get(c); registered.poll(self)``
    reaches each registered class's ``poll``. Two classes define ``poll``, so
    the by-name fallback alone resolves nothing and the write went unseen."""
    modules = _modules_from_source(
        """
        class Panel:
            def poll(self, screen):
                screen.status.update("n")

        class OtherPanel:
            def poll(self, screen):
                return False

        PANEL = Panel()
        CATEGORY_PANELS = {"a": PANEL, "b": OtherPanel()}

        class Screen:
            def on_mount(self):
                self.set_interval(0.25, self._poll)

            def _poll(self):
                if (registered := CATEGORY_PANELS.get(self.category)) is not None:
                    registered.poll(self)
        """
    )
    assert (
        "tldw_chatbook/timer_census_fixture.py",
        "Panel.poll",
        "screen.status",
    ) in census(modules)


def test_settings_subscription_poll_reaches_its_panel(timer_path_census) -> None:
    """TASK-1378.2: the 0.25 s Settings poll reaches Providers & Models'
    ``poll`` through the registry, and so the provider test row it repaints."""
    record = timer_path_census.get(
        (
            "tldw_chatbook/UI/Screens/settings_screen.py",
            "SettingsScreen._update_provider_test_result",
            "row",
        )
    )
    assert record is not None
    assert (
        "[set_interval] settings_screen:SettingsScreen._poll_subscription_readiness"
        in record["roots"]
    )


def test_deferral_shim_callback_resolves_through() -> None:
    """Defect 3, shape A: `lambda: app.call_later(cb)` censuses ``cb``.

    The db_status_manager root recorded the shim's name (``call_later``) and
    censused nothing. The shim's ARGUMENT is the callback.
    """
    modules = _modules_from_source(
        """
        class ShimClockManager:
            def start(self):
                self.app.set_interval(5.0, lambda: self.app.call_later(self.reconcile))

            def reconcile(self):
                self.status.update("n")
        """
    )
    roots, problems = _collect_clock_roots(modules, _CallGraph(modules))
    assert not problems
    assert ("set_interval", roots[0][1], "ShimClockManager", "reconcile") in roots
    key = (
        "tldw_chatbook/timer_census_fixture.py",
        "ShimClockManager.reconcile",
        "self.status",
    )
    assert key in census(modules)


def test_unresolvable_root_fails_loudly() -> None:
    """Defect 3, shape B: a root that resolves to nothing is a FAILURE.

    The pre-23028 census silently yielded zero reachable methods for such a
    root; deleting the `problems` bookkeeping turns this red.
    """
    modules = _modules_from_source(
        """
        class GhostClock:
            def start(self):
                self.set_interval(1.0, self._ghost)
        """
    )
    roots, problems = _collect_clock_roots(modules, _CallGraph(modules))
    assert not roots
    assert len(problems) == 1
    ((_rel, where, _call), detail) = next(iter(problems.items()))
    assert where == "GhostClock.start"
    assert "resolves to NOTHING" in detail
    assert "_ghost" in detail


def test_unregistered_passthrough_wrapper_fails_loudly() -> None:
    """Defect 3, shape C: a wrapper OUTSIDE the naming family is refused.

    ``arm_refresh(seconds, callback)`` forwards to set_interval, but its call
    sites are invisible to CLOCK_CALLEE_RE -- so accepting it silently would
    recreate the realtime blind spot under a different name. The failure
    must tell the author what to rename it to.
    """
    modules = _modules_from_source(
        """
        class RenamedWrapper:
            def arm_refresh(self, seconds, callback):
                return self.set_interval(seconds, callback)
        """
    )
    roots, problems = _collect_clock_roots(modules, _CallGraph(modules))
    assert not roots
    assert len(problems) == 1
    detail = next(iter(problems.values()))
    assert "pass-through interval wrapper" in detail
    assert "'arm_refresh'" in detail
    assert "_?(create|set)_interval" in detail


def test_clock_family_passthrough_wrappers_are_excused() -> None:
    """The Console wiring shape stays green -- by name, not by silence.

    Both live wiring spellings: the named-parameter forwarder bound to a
    ``create_interval=`` keyword, and the ``*args`` forwarder bound to
    ``set_interval=``. Their call sites are clock roots in their own right
    (CLOCK_CALLEE_RE), so the lambdas themselves census nothing ON PURPOSE.
    """
    modules = _modules_from_source(
        """
        def wire(screen, controller_cls):
            return controller_cls(
                create_interval=lambda seconds, callback: screen.set_interval(
                    seconds, callback
                ),
                set_interval=lambda *args, **kwargs: screen.set_interval(
                    *args, **kwargs
                ),
            )
        """
    )
    roots, problems = _collect_clock_roots(modules, _CallGraph(modules))
    assert not roots
    assert not problems


def test_provable_dict_receiver_is_auto_classified() -> None:
    """Defect 4: a receiver every binding proves to be a dict needs no row."""
    modules = _modules_from_source(
        """
        class DictTickWidget:
            def start(self):
                self.set_interval(1.0, self._tick)

            def _tick(self):
                merged: dict[str, str] = {}
                merged["k"] = "v"
                merged.update(self._pending)
        """
    )
    sites = census(modules)
    assert not any(receiver == "merged" for (_p, _q, receiver) in sites), (
        "a provably-dict receiver still demands a CLASSIFIED_SITES row"
    )


def test_self_attr_set_receiver_is_auto_classified() -> None:
    """Defect 4: `self._seen: set[str] = set()` proves the attribute."""
    modules = _modules_from_source(
        """
        class AttrSetWidget:
            def __init__(self):
                self._seen: set[str] = set()

            def start(self):
                self.set_interval(1.0, self._tick)

            def _tick(self):
                self._seen.update(("a",))
        """
    )
    sites = census(modules)
    assert not any(receiver == "self._seen" for (_p, _q, receiver) in sites)


def test_query_one_receiver_is_never_auto_classified() -> None:
    """The inference must still catch a real Static -- proven, not assumed.

    A guard that cannot fail is decorative (lessons-testing-evidence): this
    is the discrimination proof for _receiver_is_provably_collection. If the
    inference ever guesses toward silence, this fixture stops being censused
    and goes red.
    """
    modules = _modules_from_source(
        """
        class StaticTickWidget:
            def start(self):
                self.set_interval(1.0, self._tick)

            def _tick(self):
                label = self.query_one("#x", Static)
                label.update("y")
        """
    )
    sites = census(modules)
    key = (
        "tldw_chatbook/timer_census_fixture.py",
        "StaticTickWidget._tick",
        "label",
    )
    assert key in sites and not sites[key]["explicit"], (
        "a query_one receiver was auto-classified -- the inference is "
        "guessing toward silence"
    )


def test_mixed_binding_receiver_is_never_auto_classified() -> None:
    """One unprovable binding disqualifies the whole receiver."""
    modules = _modules_from_source(
        """
        class MixedTickWidget:
            def start(self):
                self.set_interval(1.0, self._tick)

            def _tick(self):
                target = {}
                if self.flag:
                    target = self.query_one("#x", Static)
                target.update("y")
        """
    )
    sites = census(modules)
    assert any(receiver == "target" for (_p, _q, receiver) in sites), (
        "a dict-then-widget receiver was auto-classified as a collection"
    )


def test_rebound_self_attr_is_never_auto_classified() -> None:
    """An attribute rebound to a widget anywhere in the class needs a row."""
    modules = _modules_from_source(
        """
        class ReboundAttrWidget:
            def __init__(self):
                self._panel = {}

            def rebind(self):
                self._panel = self.query_one("#p", Static)

            def start(self):
                self.set_interval(1.0, self._tick)

            def _tick(self):
                self._panel.update("y")
        """
    )
    sites = census(modules)
    assert any(receiver == "self._panel" for (_p, _q, receiver) in sites)


def test_repaint_static_ungated_layout_true_is_flagged() -> None:
    """Un-gated or unprovable ``repaint_static`` layout calls are flagged,
    while default ``repaint_static(...)`` and gated/non-layout calls pass."""
    modules = _modules_from_source(
        """
        class RepaintTickWidget:
            def start(self):
                self.set_interval(1.0, self._tick)

            def _tick(self, flag=False, opts=None):
                repaint_static(self.safe_default, "a")
                repaint_static(self.safe_gated_layout, "b", layout=True)
                repaint_static(
                    self.safe_no_layout, "c", layout=False, skip_unchanged=False
                )
                repaint_static(
                    self.safe_spread_false, "g", layout=False, **(opts or {})
                )
                repaint_static(
                    self.unsafe_ungated, "d", layout=True, skip_unchanged=False
                )
                repaint_static(
                    self.unsafe_var, "e", layout=True, skip_unchanged=flag
                )
                repaint_static(self.unsafe_spread, "f", **(opts or {}))
                repaint_static(**(opts or {}))
        """
    )
    sites = census(modules)
    flagged_receivers = {
        receiver for (_p, _q, receiver), rec in sites.items() if not rec["explicit"]
    }
    assert flagged_receivers == {
        "self.unsafe_ungated",
        "self.unsafe_var",
        "self.unsafe_spread",
        "<**kwargs>",
    }
