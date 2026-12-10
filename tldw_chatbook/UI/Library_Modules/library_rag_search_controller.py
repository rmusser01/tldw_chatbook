"""Library combined Search+RAG controller.

Controller PR of the combined Search+RAG extraction series (wave-3 task 3 of
``.superpowers/sdd/2026-09-03-library-decomposition-wave3-search-rag``;
search+RAG series 2/3; recipe: ``backlog/docs/library-decomposition-recipe.md``;
export/collections controllers -- ``library_export_controller.py``,
``library_collections_controller.py`` -- are the templates this mirrors
byte-for-byte in shape). Owns the entire top-search-bar + Search/RAG canvas
cluster: rail-search-box tracking/submit, query history (load/record/persist/
clear/rerun), mode/scope toggles, the retrieval run (everything up to and
including the ``@work`` boundary), the two-phase answer pipeline's non-worker
half (start/apply/chat-kwargs), evidence selection/open/console-handoff
(mouse AND keyboard paths), and every panel-region incremental-refresh
builder except the one lock-serialized top-level orchestrator excluded below.
``LibraryScreen`` keeps one-line delegators under every one of these
original names.

**Cluster derivation -- ownership.** Task 2 (state PR, this series) re-derived
the combined candidate set fresh (not carried over from wave-2): an ``ast``
scan of ``LibraryScreen`` for method names containing ``"search"`` (24 raw
matches) or ``"rag"`` (39 raw matches), unioned minus the 3-name overlap, is
**60** candidates. Reading each of the 60 bodies (not trusting the substring
match) finds **3 Prompts-owned** (``_flush_library_prompts_search``,
``_queue_library_prompts_search``, ``_stop_library_prompts_search_debounce``
-- an unrelated Prompts-search-box feature) and **7 Media-owned**
(``_focus_library_media_content_search_input``,
``_reset_library_media_search_on_mode_change``,
``handle_library_media_content_search_{next,prev,submitted}``,
``handle_library_media_trash_search_{changed,submitted}`` -- the Media
canvas's own content/trash search boxes), leaving **50** genuinely
combined-cluster candidates. This task re-ran that same census fresh at its
own execution time (recipe's "never trust a carried-over count" rule, §6)
and reconfirmed the identical 50.

**Single vs. split controller: single, reconfirmed at the METHOD level.**
Task 2's field-level census already found all 20 state fields consumed
inside one lock-serialized call graph rooted at
``_refresh_search_rag_panel_state_widgets``/``_library_rag_panel_state``.
This task re-verified the same conclusion independently, at the METHOD level
the task brief asked for, with an ``ast`` call-graph walk of all 50
candidates' bodies (every ``self.<name>(...)`` call where ``<name>`` is
itself another candidate): the two "search"-prefixed and "rag"-prefixed
naming families call directly into each other throughout, not just at one
seam -- ``handle_library_search_submitted``/``rerun_library_search_from_
history``/``submit_library_rag_query``/``run_library_rag_query`` (all
"search"/generic-named entry points) call ``_start_library_rag_query``
directly; ``_start_library_rag_query`` calls ``_record_library_search_
history`` (a "search"-named method) as an ordinary step in its own body;
``clear_library_search_history`` calls both ``_library_rag_panel_state`` and
``_refresh_library_rag_history_widget`` (both "rag"-named). There is no
subset of the 50 that only ever calls within itself -- any attempted split
would cut through calls that exist today, not around a natural seam. The
plan's own hypothetical clean seam ("rag-answer pipeline vs. search/history
surface") does not hold either: ``_sync_library_rag_scope_toggle_and_run_
gate_widgets`` (a scope/run-gate method) schedules
``_mirror_library_rag_scope_recovery`` as a worker, and the answer pipeline's
own ``_apply_library_rag_search_outcome`` calls ``_start_library_rag_answer``
unconditionally as one step of the SAME outcome-application sequence that
also updates retrieval state and history. **Decision: ONE combined
``LibraryRagSearchController``**, confirmed independently by two different
methods (Task 2's field census, this task's method call-graph) rather than
carried forward on the strength of either alone, per the task brief's own
instruction to re-verify rather than lean on the field-level finding.

**Exclusions -- 8 of the 50, not moved:**

1. **3 ``@work``-decorated methods** (export series' "framework-decorator
   self-type assertion" hazard -- Textual's ``@work`` closure asserts
   ``isinstance(self, DOMNode)`` at CALL time, which a plain controller
   instance would fail): ``_execute_library_rag_answer``
   (``@work(exclusive=True, group='library_rag_answer')``),
   ``_execute_library_rag_search``
   (``@work(exclusive=True, group='library_rag_search')``),
   ``_save_library_search_history`` (``@work(thread=True)``). Confirmed by
   reading every one of the 50 candidates' decorator lists -- no other
   candidate carries ``@work`` or any other self-type-asserting decorator.
2. **1 module-globals-coupling exclusion (recipe §3's SECOND documented
   bypass shape, distinct from instance-attribute monkeypatching) --
   found the hard way, by running the battery, not by the census below**:
   ``_load_library_search_history`` reads the bare name ``get_cli_setting``
   (a plain module-level import, not ``self.get_cli_setting``). Python
   resolves a free name against the DEFINING module's ``__globals__``,
   fixed at definition time -- moving this body to
   ``library_rag_search_controller.py`` (which carries its own independent
   ``from ...config import get_cli_setting``) would silently repoint every
   ``monkeypatch.setattr(library_screen_module, "get_cli_setting", ...)``
   test away from this method's own call, while leaving OTHER
   ``get_cli_setting`` call sites still on ``LibraryScreen`` (ingest
   options, rail-state) unaffected by the same patch -- exactly the
   "module-globals coupling" shape recipe §3 describes for
   ``_read_library_ingest_options_from_config``. Confirmed as a REAL
   regression, not a theoretical one: the full ``-k "(search or rag) and
   library"`` sweep (§ battery) failed
   ``test_library_shell_search_history_loads_from_cli_config_fallback``
   (``screen._library_search_history == ()`` instead of the expected
   fallback tuple) the one time this method was moved during this task's
   own execution -- a blanket per-test isolation fixture
   (``test_library_shell.py:1015``, "tests that want to exercise the
   CLI-config fallback itself re-patch ``library_screen_module.
   get_cli_setting`` after this fixture runs") depends on EVERY
   ``get_cli_setting`` call this subsystem makes resolving through
   ``library_screen_module``'s own globals, including this one. Fixed by
   reverting: ``_load_library_search_history`` stays a REAL, full-bodied
   ``LibraryScreen`` method, byte-for-byte as it always was -- not moved,
   not a delegator. Its only two callers are ``LibraryScreen.__init__``
   (the ``LibraryRagSearchState(history=...)`` computed default, task 2)
   and ``_record_library_search_history`` reads it only through the
   controller-owned STATE field it populates, never calls it directly. No
   named dependency binding was needed for this exclusion (no mover calls
   it).

   **A second, currently-latent instance of the SAME shape was found and
   deliberately NOT excluded for it**: ``cycle_library_rag_mode``/
   ``toggle_library_rag_scope_source`` forward ``self`` into the shared
   ``_sync_library_canvas(screen, kind, ...)`` dispatcher as a bare name
   (see binding-kind 1 above) -- also monkeypatched at the
   ``library_screen_module`` level in
   ``Tests/UI/test_library_entry_compose_once.py`` (4 sites, all
   ``Mock(wraps=...)``-style spies). Read each of the 4 patched tests'
   own bodies: none presses the RAG mode-toggle or scope-toggle buttons or
   asserts on a ``"search"``-kind sync call -- every one exercises
   ``landing``/``conversations``/``media`` kinds through screen-resident
   callers (``_apply_local_source_snapshot``, ``_reconcile_library_entry_
   state``), which still resolve ``_sync_library_canvas`` through
   ``library_screen_module``'s own globals correctly (those callers never
   moved). This is the IDENTICAL shape the conversations controller
   ALREADY shipped in wave-2 (its own ``_sync_library_conversation_
   canvas`` forwards ``self`` the same way) with no additional
   accommodation, and the same reasoning applies here: the risk is real in
   principle but unexercised by any current test, confirmed by the full
   3-root sweep (§ battery) finding zero failures attributable to it.
   Recorded here rather than silently accepted -- a future test that DOES
   press the RAG mode toggle while patching ``library_screen_module.
   _sync_library_canvas`` would hit this same bypass, and would need this
   paragraph's context to diagnose quickly.
3. **4 test-bypass exclusions -- the "instance-attribute monkeypatch"
   shape (conversations exemplar precedent, recipe §11 lesson 2), found by
   a repo-wide census (not just the 2 names Task 2's own characterization
   pass had already flagged) of every ``monkeypatch.setattr(screen,
   "<name>", ...)``/``monkeypatch.setattr(LibraryScreen, "<name>", ...)``/
   bare ``screen.<name> = ...`` site across ALL THREE test roots
   (``Tests/UI``, ``Tests/Library``, ``Tests/Live``) for all 50 candidate
   names**:

   - ``_refresh_search_rag_panel_state_widgets`` (Task 2's own forward
     note) -- patched as a full replacement in
     ``Tests/UI/test_product_maturity_gate16_library_search_rag.py:2905``
     (a ``fail_refresh`` that raises if reached, asserting the unmounted
     worker-completion path does NOT call it) and
     ``Tests/UI/test_library_shell.py:7310`` (a counting wrapper asserting
     it is called exactly twice for two rail-search keystrokes) and
     ``:28851`` (a ``Mock(wraps=...)`` asserting ``call_count == 0`` on an
     unrelated snapshot-driven path). Called internally by 5 other movers
     (``_apply_library_rag_answer``, ``_apply_library_rag_search_outcome``,
     ``_select_library_rag_result_by_index``, ``_start_library_rag_query``,
     ``update_library_rag_query``) -- if it moved, those same-controller
     calls would resolve ``self.<name>`` against the CONTROLLER, bypassing
     every one of the 3 SCREEN-instance patches above.
   - ``_patch_sibling_library_search_input`` (Task 2's own forward note)
     -- patched as a bounded wrapper in
     ``Tests/UI/test_library_shell.py:7307``, asserting the exact
     (selector, value) pairs it is called with when
     ``handle_library_search_changed``/``update_library_rag_query`` (both
     movers) fire. Same bypass shape.
   - ``_library_rag_panel_state`` (NEW finding, not in Task 2's narrower
     ``@on``-handler-only characterization scan) -- spied via
     ``_spy_panel_statuses`` in
     ``Tests/UI/test_product_maturity_gate16_library_search_rag.py:3014``
     (used by 2 tests, both asserting a transient ``"answering"`` status
     was actually observed mid-refresh, e.g. ``:3111``/``:3387``). This is
     the single most heavily-depended-on method in the whole cluster --
     called directly by 10 other movers
     (``_apply_library_rag_search_outcome``, ``_open_library_rag_result_
     by_index``, ``_select_library_rag_result_by_index``,
     ``_stage_library_rag_result_in_console``, ``_start_library_rag_
     answer``, ``_start_library_rag_query``, ``_sync_library_rag_scope_
     toggle_and_run_gate_widgets``, ``clear_library_search_history``, plus
     the 2 already-excluded ``_refresh_search_rag_panel_state_widgets``/
     ``_mirror_library_rag_scope_recovery``). Any of those becoming a
     controller-internal ``self._library_rag_panel_state()`` call would
     bypass a screen-instance patch on this name; several of them
     (``_start_library_rag_answer``, ``_apply_library_rag_search_
     outcome``) sit directly on the call path the ``"answering"``-status
     tests exercise (via ``run_library_rag_query`` -> ``_start_library_
     rag_query`` -> the ``@work``-excluded search/answer workers ->
     ``_apply_library_rag_search_outcome``/``_start_library_rag_answer``).
   - ``_mirror_library_rag_scope_recovery`` (NEW finding) -- spied via
     ``Mock(wraps=...)`` in ``Tests/UI/test_library_shell.py:29076``,
     asserting ``call_count == 0`` on a repeat steady-state snapshot (the
     change-gate's own no-op path). Its ONLY caller is
     ``_sync_library_rag_scope_toggle_and_run_gate_widgets`` (a mover),
     via ``self.run_worker(self._mirror_library_rag_scope_recovery(), ...)``
     -- if both moved to this controller, that call would resolve against
     the CONTROLLER's own method, bypassing the SCREEN-instance spy and
     making the ``call_count == 0`` assertion trivially (and silently)
     true regardless of whether the real logic still behaves correctly.

   Two additional monkeypatch sites the same repo-wide census found need a
   closer look than "only caller stays screen-resident, so it's safe" --
   fix-round correction (the caller counts below were wrong in the first
   pass of this docstring):

   - ``_focused_library_rag_result_card_index`` (patched in
     ``Tests/UI/test_screen_navigation.py:2430``) has FOUR callers, not
     one: ``LibraryScreen.check_action`` (screen-resident, never a cluster
     member) plus THREE controller-internal movers, all on THIS class --
     ``action_library_rag_result_card_select`` (~1123),
     ``action_library_rag_result_card_open`` (~1135), and
     ``action_library_rag_use_in_console`` (~1155). The one test that
     patches this name (``screen._focused_library_rag_result_card_index =
     lambda: ...``, a bare instance-attribute assignment) only ever calls
     ``screen.check_action(...)`` -- it never invokes any of the three
     ``action_library_rag_result_card_*``/``action_library_rag_use_in_
     console`` methods, so it happens to be safe today. But the bypass
     hazard is real and live, the SAME shape as the ``_sync_library_
     canvas`` paragraph above: because the three action methods moved to
     THIS controller, they call ``self._focused_library_rag_result_card_
     index()`` with ``self`` = the CONTROLLER instance. A future test that
     patches ``screen._focused_library_rag_result_card_index`` and then
     presses Enter/``o``/``u`` (rather than calling ``check_action``
     directly) would silently miss the patch on those three paths while
     ``check_action`` alone still observed it. MOVES normally today (no
     current test is broken by it), but this paragraph exists so that gap
     can be diagnosed quickly if it is ever tripped, rather than
     rediscovered from scratch.
   - ``_sync_library_rag_scope_toggle_and_run_gate_widgets`` itself
     (``Mock``-wrapped as a screen-instance attribute in
     ``test_library_shell.py:28843``) has exactly ONE external caller:
     ``_reconcile_library_entry_state`` (``library_screen.py:~12509``), a
     screen-resident method that was never a cluster candidate and never
     moved. It is NOT one of recipe §3's four permanently screen-routed
     names (``_list_local_source_snapshot``/``_refresh_local_source_
     snapshot``/``_apply_local_source_snapshot``/``_refresh_library_note_
     detail``, an unrelated list guarding unrelated shell infrastructure);
     it is simply screen-resident on its own, independent merits, with no
     protection borrowed from that list. Because that caller invokes
     ``self._sync_library_rag_scope_toggle_and_run_gate_widgets()`` with
     ``self`` = the real, patched screen instance, the instance-level
     ``Mock`` shadows the class-level delegator (instance attributes shadow
     class attributes in Python's attribute lookup) regardless of where
     the underlying implementation lives -- MOVES normally.

   ``_apply_library_rag_search_outcome`` is also patched (instance- and
   class-level, ``test_library_shell.py:7407``/``:7556``) but every site
   uses a REAL, fully-constructed ``LibraryScreen`` (never an unbound fake),
   so an unbound class-level call (``real_apply(screen, request, outcome)``)
   still resolves correctly through this method's own screen-side
   delegator -- MOVES normally; its own internal calls to the two excluded
   builder methods above are now safe by construction (bound as named
   dependencies, §-canon below).

**42 of the 50 candidates move onto this controller.**

**Byte-for-byte canon** (moved bodies never edited -- every name they
reference that is not this controller's own state is rebound under the SAME
name, per the two binding kinds; see ``ConsoleDictationController.__init__``,
``tldw_chatbook/UI/Console_Modules/dictation.py``, and
``LibraryCollectionsController.__init__`` for the sibling worked examples):

1. **Framework services** (``app_instance``, ``app``, ``call_after_
   refresh``, ``focused``, ``is_mounted``, ``is_running``, ``query``,
   ``query_one``, ``refresh``, ``run_worker``) are live-read from the screen
   via ``@property`` on every access -- never snapshotted. ``app``/
   ``is_running``/``refresh`` exist ONLY because ``cycle_library_rag_mode``/
   ``toggle_library_rag_scope_source`` forward ``self`` verbatim into the
   shared, multi-subsystem ``_sync_library_canvas(screen, kind, ...)``
   dispatcher (``canvas_sync.py``) -- the SAME real bug/fix shape the
   conversations controller's own ``app``/``is_running``/``refresh``
   properties document (its own docstring: "a real bug this task's
   characterization run caught"). Read that dispatcher's actual body (not
   just its signature) before assuming a controller exposes everything it
   touches: for ``kind == "search"`` plus the function's own
   kind-independent top/exception-handler code, it reads/writes
   ``query_one``, ``is_running``, ``app.capture_mouse(None)``, ``refresh``,
   ``call_after_refresh``, the state field ``_library_rag_answer_render_
   key`` (already covered by the generated state shim below), the excluded
   ``_library_rag_panel_state`` (bound as a named dependency, item 2 group
   (d) below), and two SHARED shell fields this cluster does not otherwise
   touch at all -- ``_library_canvas_projection_depth``/``_library_canvas_
   resync_pending`` (group (b) below).
2. **Everything else** the cluster depends on that is not its own state is a
   NAMED constructor dependency: (a) six general Library-wide shell helpers
   a moved body calls with explicit arguments (``_active_library_rail``,
   ``_console_setup_would_block``, ``_open_library_item_by_id``,
   ``_safe_text``, ``_select_library_rail_row``, ``_trailing_index`` -- the
   last two are ``@staticmethod``s shared with/exclusively used by this
   cluster today but never censused as cluster-owned by the name-matching
   script above, so they stay screen-resident per the same "shell helper,
   not cluster member" treatment ``library_adaptive_reader_allocation_is_
   current`` got in the collections controller); (b) one piece of shared
   shell state this cluster only READS
   (``_library_selected_row_id``) and one pair this cluster reads AND
   writes only via the ``_sync_library_canvas`` forwarding described above
   (``_library_canvas_projection_depth`` read-only,
   ``_library_canvas_resync_pending`` get+set -- mirroring the
   conversations controller's own identical pair, group (d) there); (c) the
   3 ``@work``-decorated methods excluded above, reached via named
   late-binding callables exactly like the export series' own ``@work``
   exclusions (``_execute_library_rag_answer``, ``_execute_library_rag_
   search``, ``_save_library_search_history``); (d) the 4 test-bypass
   exclusions above, ALSO reached via named late-binding callables --
   ``_library_rag_panel_state``, ``_mirror_library_rag_scope_recovery``,
   ``_patch_sibling_library_search_input``,
   ``_refresh_search_rag_panel_state_widgets`` -- which is exactly why a
   test's ``monkeypatch.setattr(screen, "<name>", ...)`` keeps working
   after this move: each dependency is a ``lambda`` that re-reads
   ``screen.<name>`` on every invocation, at CALL time, not a value
   captured once at construction.

**Construction order -- the usual position.** `LibraryScreen.__init__`
builds `self._rag_search_controller` right after `self._collections_
controller`, matching every other controller in this file. An EARLIER
draft of this task tried building it before `self._rag_search_state`
instead, on the mistaken premise that `_load_library_search_history`
(called eagerly, one line below the state's own construction, to compute
`LibraryRagSearchState`'s computed `history=` default) needed the
controller to already exist. It does not: that exclusion (module-globals
coupling, above) means `_load_library_search_history` stays a REAL screen
method, never a delegator, so `LibraryScreen.__init__`'s eager call
resolves directly against `self` with no controller involved at all --
the standard construction position was always safe once that method was
excluded correctly.

This subsystem's OWN state (every ``_library_rag_<field>``/``_library_
search_history`` name the moved bodies reference) is exposed through
generated properties reading ``self._rag_search_state_accessor().<field>``
-- the same two-prefix generator shape task 2 installed on
``LibraryScreen`` (deleted at cleanup, task 4, once this controller's own
copy below made the screen's copy dead) and the conversations
controller's own ``_library_conversation*``/
``_library_conversations_*`` split mirrors exactly (recipe §11's
``CONVERSATIONS_PLURAL_STATE_FIELDS`` drift lesson, applied here from the
start): ``SEARCH_PREFIXED_STATE_FIELDS`` is imported from ``library_rag_
search_state`` -- the dataclass's own module, task 2's single authoritative
home for the one-field (``history``) prefix exception -- rather than
redefined as a second, independently-drifting literal copy.
"""
from __future__ import annotations

import dataclasses
from typing import Any, TYPE_CHECKING
from weakref import ref

from loguru import logger
from textual import on
from textual.containers import Vertical
from textual.css.query import NoMatches, QueryError
from textual.widgets import Button, Collapsible, Input, Static

from ...Library.library_rag_answer_service import (
    LibraryRagAnswer,
    library_rag_answer_provider_gate,
)
from ...Library.library_rag_service import LibraryRagSearchOutcome, LibraryRagSearchRequest
from ...Library.library_rag_state import (
    LIBRARY_RAG_QUERY_MAX_LENGTH,
    LIBRARY_RAG_RAIL_RAN_AS_SEARCH_NOTE,
    LIBRARY_RAG_ROUTE_NOTES_KEY,
    LIBRARY_RAG_RUN_ACTION_ID,
    LIBRARY_RAG_SCOPE_TOGGLE_SOURCE_TYPES,
    LIBRARY_RAG_USE_IN_CONSOLE_LOCKED_NOTICE,
    LibraryRagPanelState,
    library_rag_history_row_fills,
    library_rag_query_changes_run,
    library_rag_scope_summary,
    update_search_history,
)
from ...Workspaces.display_state import library_workspace_item_type
from ...Workspaces.link_on_use import (
    LinkOnUseDecision,
    UnlinkOutcome,
    decide_link_on_use,
    unlink_item_from_workspace,
)
from ...Library.library_shell_state import LIBRARY_ROW_BROWSE_SEARCH, LIBRARY_ROW_INGEST_MEDIA
from ...Widgets.Library import (
    LibrarySearchRagPanel,
    library_rag_answer_children,
    library_rag_history_children,
    library_rag_query_quiet_text,
    library_rag_query_shows_full_recovery,
    library_rag_query_status_children,
    library_rag_retrieval_notice_text,
    library_rag_results_body_children,
    library_rag_scope_recovery_children,
    library_rag_scope_shows_recovery,
    results_heading_text,
    scope_toggle_label,
)
from ...Widgets.Library.library_search_rag_panel import (
    LIBRARY_RAG_ASK_AS_ANSWER_ID,
    LIBRARY_RAG_RAIL_ASK_PROMPT_ID,
    LibraryRagLandingButton,
    library_rag_rail_ask_prompt_text,
    library_rag_select_evidence_label,
    library_rag_use_in_console_button,
)
from ..Views.RAGSearch.search_handoff import build_library_rag_console_live_work_payload
from .canvas_sync import _sync_library_canvas
from .library_rag_search_state import SEARCH_PREFIXED_STATE_FIELDS, LibraryRagSearchState
from .screen_constants import (
    LIBRARY_RAG_ANSWERABLE_RETRIEVAL_STATUSES,
    LIBRARY_RAG_RESULTS_STATIC_WIDGET_IDS,
)

if TYPE_CHECKING:
    from ..Screens.library_screen import LibraryScreen


def _pressed_by_pointer(button: Any) -> bool:
    """Whether a landing button's press came from a Click (fix round 3)."""
    return isinstance(button, LibraryRagLandingButton) and button.take_pointer_press()


class LibraryRagSearchController:
    """Owns the combined top-search-bar + Search/RAG canvas cluster (42 methods).

    Holds no state of its own beyond what it reads and writes through
    ``LibraryRagSearchState`` (via the injected accessor) and the shared
    shell/framework bindings below. ``LibraryScreen`` constructs exactly one
    of these, in ``__init__`` right after ``self._collections_controller``,
    and keeps one-line delegators for every original name this cluster
    moved (42 -- see the module docstring for the full derivation and the 8
    exclusions).
    """

    def __init__(
        self,
        screen: "LibraryScreen",
        *,
        rag_search_state_accessor,
        # -- general Library-wide shell helpers, not moved (shared with/
        # incidentally exclusive to this cluster today; see module
        # docstring group (a)).
        active_library_rail,
        console_setup_would_block,
        # -- TASK-34000.24: the workspace depth state and its invalidation,
        # for the link-on-use rule Search `u` shares with the readers.
        library_workspace_depth_state,
        invalidate_library_workspace_depth_state,
        open_library_item_by_id,
        safe_text,
        select_library_rail_row,
        trailing_index,
        # -- shared shell state this cluster reads (group (b)); the
        # canvas-projection pair exists only for the `_sync_library_canvas`
        # forwarding described in the module docstring.
        library_selected_row_id_accessor,
        library_canvas_projection_depth_accessor,
        library_canvas_resync_pending_accessor,
        set_library_canvas_resync_pending,
        # -- the 3 `@work`-decorated methods excluded from this move
        # (group (c)).
        execute_library_rag_answer,
        execute_library_rag_search,
        save_library_search_history,
        # -- the 4 test-bypass exclusions (group (d)).
        library_rag_panel_state,
        mirror_library_rag_scope_recovery,
        patch_sibling_library_search_input,
        refresh_search_rag_panel_state_widgets,
    ) -> None:
        """Build the controller and bind everything its moved bodies need.

        Every one of the 42 method bodies below is a byte-for-byte copy of
        the pre-extraction ``LibraryScreen`` method: no internal line was
        edited to retarget a call or an attribute. That is possible because
        this constructor binds every name those bodies reference that is
        not this controller's own state, under the SAME name the original
        method used. See the module docstring for the binding kinds this
        follows.

        Args:
            screen: The Library screen. Used ONLY for the ten framework
                services below (``app_instance``, ``app``, ``call_after_
                refresh``, ``focused``, ``is_mounted``, ``is_running``,
                ``query``, ``query_one``, ``refresh``, ``run_worker``) --
                this cluster owns no DOM of its own.
            rag_search_state_accessor: Returns the live
                ``LibraryRagSearchState`` (``LibraryScreen._rag_search_
                state``, task 2). Backs every generated ``_library_rag_
                <field>``/``_library_search_history`` property below.
            active_library_rail: ``LibraryScreen._active_library_rail`` --
                used by ``_focus_library_search_input`` to re-find the
                mounted rail after a submit-triggered recompose.
            console_setup_would_block: ``LibraryScreen._console_setup_
                would_block`` -- used by ``_stage_library_rag_result_in_
                console`` to decide whether to show the pre-navigation
                Console-locked notice.
            open_library_item_by_id: ``LibraryScreen._open_library_item_by_
                id`` -- used by ``_open_library_rag_result_by_index`` to
                jump an evidence "Open" action straight to its detail
                surface.
            safe_text: ``LibraryScreen._safe_text`` -- used by ``_load_
                library_search_history``/``handle_library_search_
                submitted`` to sanitize history entries/the submitted
                query.
            select_library_rail_row: ``LibraryScreen._select_library_rail_
                row`` -- used by ``handle_library_search_submitted``/
                ``open_import_export_from_library_rag`` to drive the rail
                selection.
            trailing_index: ``LibraryScreen._trailing_index`` (a
                ``@staticmethod``) -- used by 4 evidence-row handlers to
                parse a button id's trailing index.
            library_selected_row_id_accessor: Reads ``LibraryScreen.
                _library_selected_row_id`` -- the recipe's own canonical
                >=2-subsystems shared field (226 refs). Read-only in this
                cluster: confirmed by an AST Store-context check that no
                moved body writes it directly, so no setter is bound.
            library_canvas_projection_depth_accessor: Reads ``LibraryScreen.
                _library_canvas_projection_depth`` -- NOT referenced by any
                moved body directly; needed only because ``cycle_library_
                rag_mode``/``toggle_library_rag_scope_source`` forward
                ``self`` verbatim into ``_sync_library_canvas``, whose own
                body reads this shared shell field via ``getattr(screen,
                ..., 0)`` at its own top/exception-handler code (mirrors the
                conversations controller's identical pair, for the
                identical reason).
            library_canvas_resync_pending_accessor /
            set_library_canvas_resync_pending: Read/write ``LibraryScreen.
                _library_canvas_resync_pending`` -- same ``_sync_library_
                canvas``-forwarding reason as the projection-depth pair
                immediately above; that dispatcher WRITES this field on its
                reentrancy-guard path, so both a getter and a setter are
                bound.
            execute_library_rag_answer: ``LibraryScreen._execute_library_
                rag_answer`` (``@work``-excluded) -- called from ``_start_
                library_rag_answer`` with one positional arg plus keyword
                arguments.
            execute_library_rag_search: ``LibraryScreen._execute_library_
                rag_search`` (``@work``-excluded) -- called from ``_start_
                library_rag_query`` with one positional arg.
            save_library_search_history: ``LibraryScreen._save_library_
                search_history`` (``@work``-excluded) -- called from
                ``_persist_library_search_history`` with one positional
                arg.
            library_rag_panel_state: ``LibraryScreen._library_rag_panel_
                state`` (test-bypass-excluded -- see module docstring) --
                the panel-state builder, called directly by 10 moved
                bodies.
            mirror_library_rag_scope_recovery: ``LibraryScreen._mirror_
                library_rag_scope_recovery`` (test-bypass-excluded) --
                called from ``_sync_library_rag_scope_toggle_and_run_gate_
                widgets`` via ``run_worker``.
            patch_sibling_library_search_input: ``LibraryScreen._patch_
                sibling_library_search_input`` (test-bypass-excluded) --
                called from ``handle_library_search_changed``/``update_
                library_rag_query``.
            refresh_search_rag_panel_state_widgets: ``LibraryScreen._
                refresh_search_rag_panel_state_widgets`` (test-bypass-
                excluded) -- the full-panel refresh orchestrator, called
                from 5 moved bodies.
        """
        self._screen = screen
        self._rag_search_state_accessor = rag_search_state_accessor
        self._active_library_rail_fn = active_library_rail
        self._console_setup_would_block_fn = console_setup_would_block
        self._library_workspace_depth_state_fn = library_workspace_depth_state
        self._invalidate_library_workspace_depth_state_fn = (
            invalidate_library_workspace_depth_state
        )
        self._open_library_item_by_id_fn = open_library_item_by_id
        self._safe_text_fn = safe_text
        self._select_library_rail_row_fn = select_library_rail_row
        self._trailing_index_fn = trailing_index
        self._library_selected_row_id_accessor = library_selected_row_id_accessor
        self._library_canvas_projection_depth_accessor = (
            library_canvas_projection_depth_accessor
        )
        self._library_canvas_resync_pending_accessor = (
            library_canvas_resync_pending_accessor
        )
        self._set_library_canvas_resync_pending_fn = set_library_canvas_resync_pending
        self._execute_library_rag_answer_fn = execute_library_rag_answer
        self._execute_library_rag_search_fn = execute_library_rag_search
        self._save_library_search_history_fn = save_library_search_history
        self._library_rag_panel_state_fn = library_rag_panel_state
        self._mirror_library_rag_scope_recovery_fn = mirror_library_rag_scope_recovery
        self._patch_sibling_library_search_input_fn = patch_sibling_library_search_input
        self._refresh_search_rag_panel_state_widgets_fn = (
            refresh_search_rag_panel_state_widgets
        )

    # -- framework services: live-read properties, never snapshotted -----

    @property
    def app_instance(self) -> Any:
        """This project's screen-level analogue of Textual's own ``self.app``,
        live-read from the screen. See ``__init__``'s docstring."""
        return self._screen.app_instance

    @property
    def app(self) -> Any:
        """``Screen.app``, live-read -- Textual's OWN app property (distinct
        from ``app_instance`` above). Needed ONLY for the ``_sync_library_
        canvas`` forwarding -- see ``__init__``'s docstring."""
        return self._screen.app

    @property
    def call_after_refresh(self) -> Any:
        """``Screen.call_after_refresh``, bound. See ``__init__``'s
        docstring."""
        return self._screen.call_after_refresh

    @property
    def focused(self) -> Any:
        """``Screen.focused``, live-read. See ``__init__``'s docstring."""
        return self._screen.focused

    @property
    def is_mounted(self) -> bool:
        """``Screen.is_mounted``, live-read. See ``__init__``'s docstring."""
        return self._screen.is_mounted

    @property
    def is_running(self) -> bool:
        """``Screen.is_running``, live-read. Needed ONLY for the
        ``_sync_library_canvas`` forwarding -- see ``__init__``'s
        docstring."""
        return self._screen.is_running

    @property
    def query(self) -> Any:
        """``DOMNode.query``, bound. See ``__init__``'s docstring."""
        return self._screen.query

    @property
    def query_one(self) -> Any:
        """``DOMNode.query_one``, bound. See ``__init__``'s docstring."""
        return self._screen.query_one

    @property
    def refresh(self) -> Any:
        """``Screen.refresh``, bound. Needed ONLY for the ``_sync_library_
        canvas`` forwarding's fallback path -- see ``__init__``'s
        docstring."""
        return self._screen.refresh

    @property
    def run_worker(self) -> Any:
        """``Screen.run_worker``, bound. See ``__init__``'s docstring."""
        return self._screen.run_worker

    # -- named constructor dependencies -----------------------------------

    @property
    def _active_library_rail(self) -> Any:
        """The injected ``active_library_rail``. See ``__init__``'s
        docstring."""
        return self._active_library_rail_fn

    @property
    def _console_setup_would_block(self) -> Any:
        """The injected ``console_setup_would_block``. See ``__init__``'s
        docstring."""
        return self._console_setup_would_block_fn

    @property
    def _library_workspace_depth_state(self) -> Any:
        """The injected ``library_workspace_depth_state`` (TASK-34000.24)."""
        return self._library_workspace_depth_state_fn

    @property
    def _invalidate_library_workspace_depth_state(self) -> Any:
        """The injected ``invalidate_library_workspace_depth_state``
        (TASK-34000.24)."""
        return self._invalidate_library_workspace_depth_state_fn

    @property
    def _open_library_item_by_id(self) -> Any:
        """The injected ``open_library_item_by_id``. See ``__init__``'s
        docstring."""
        return self._open_library_item_by_id_fn

    @property
    def _safe_text(self) -> Any:
        """The injected ``safe_text``. See ``__init__``'s docstring."""
        return self._safe_text_fn

    @property
    def _select_library_rail_row(self) -> Any:
        """The injected ``select_library_rail_row``. See ``__init__``'s
        docstring."""
        return self._select_library_rail_row_fn

    @property
    def _trailing_index(self) -> Any:
        """The injected ``trailing_index``. See ``__init__``'s docstring."""
        return self._trailing_index_fn

    @property
    def _library_selected_row_id(self) -> str:
        """Calls the injected ``library_selected_row_id_accessor``.
        Read-only in this cluster (no setter -- see ``__init__``'s
        docstring)."""
        return self._library_selected_row_id_accessor()

    @property
    def _library_canvas_projection_depth(self) -> int:
        """Calls the injected ``library_canvas_projection_depth_accessor``
        (``getattr(screen, "_library_canvas_projection_depth", 0)``); shared
        shell state this cluster reads only via the ``_sync_library_canvas``
        forwarding -- see ``__init__``'s docstring."""
        return self._library_canvas_projection_depth_accessor()

    @property
    def _library_canvas_resync_pending(self) -> bool:
        """Calls the injected ``library_canvas_resync_pending_accessor``.
        See ``_library_canvas_projection_depth`` immediately above."""
        return self._library_canvas_resync_pending_accessor()

    @_library_canvas_resync_pending.setter
    def _library_canvas_resync_pending(self, value: bool) -> None:
        """Calls the injected ``set_library_canvas_resync_pending``. See
        ``_library_canvas_projection_depth`` above."""
        self._set_library_canvas_resync_pending_fn(value)

    @property
    def _execute_library_rag_answer(self) -> Any:
        """The injected ``execute_library_rag_answer`` (``@work``-excluded).
        See ``__init__``'s docstring."""
        return self._execute_library_rag_answer_fn

    @property
    def _execute_library_rag_search(self) -> Any:
        """The injected ``execute_library_rag_search`` (``@work``-excluded).
        See ``__init__``'s docstring."""
        return self._execute_library_rag_search_fn

    @property
    def _save_library_search_history(self) -> Any:
        """The injected ``save_library_search_history`` (``@work``
        -excluded). See ``__init__``'s docstring."""
        return self._save_library_search_history_fn

    @property
    def _library_rag_panel_state(self) -> Any:
        """The injected ``library_rag_panel_state`` (test-bypass-excluded --
        see module docstring). See ``__init__``'s docstring."""
        return self._library_rag_panel_state_fn

    @property
    def _mirror_library_rag_scope_recovery(self) -> Any:
        """The injected ``mirror_library_rag_scope_recovery`` (test-bypass
        -excluded). See ``__init__``'s docstring."""
        return self._mirror_library_rag_scope_recovery_fn

    @property
    def _patch_sibling_library_search_input(self) -> Any:
        """The injected ``patch_sibling_library_search_input`` (test-bypass
        -excluded). See ``__init__``'s docstring."""
        return self._patch_sibling_library_search_input_fn

    @property
    def _refresh_search_rag_panel_state_widgets(self) -> Any:
        """The injected ``refresh_search_rag_panel_state_widgets``
        (test-bypass-excluded). See ``__init__``'s docstring."""
        return self._refresh_search_rag_panel_state_widgets_fn

    # -- moved bodies (byte-for-byte; see module docstring) ---------------

    def _record_library_search_history(self, query: str) -> None:
        """Update in-memory and persisted Library Search/RAG query history."""
        self._library_search_history = update_search_history(
            self._library_search_history, query
        )
        self._persist_library_search_history(list(self._library_search_history))

    def _persist_library_search_history(self, history_list: list[str]) -> None:
        """Write `history_list` into the in-memory config and to disk.

        Shared by `_record_library_search_history` (append a new query) and
        `clear_library_search_history` (D1: empty the list) so both funnel
        through one persistence path.
        """
        app_config = getattr(self.app_instance, "app_config", None)
        if isinstance(app_config, dict):
            library_config = app_config.get("library")
            if not isinstance(library_config, dict):
                library_config = {}
                app_config["library"] = library_config
            search_config = library_config.get("search")
            if not isinstance(search_config, dict):
                search_config = {}
                library_config["search"] = search_config
            search_config["history"] = history_list
        self._save_library_search_history(history_list)

    @on(Input.Changed, "#library-search-input")
    def handle_library_search_changed(self, event: Input.Changed) -> None:
        """Track rail-search text as the user types it (task-2016).

        Without this the screen's ``_library_rag_query`` echo only moved on
        SUBMIT, so every rail rebuild -- and the persisted shell state --
        re-seeded the box from the last submitted query: text the user typed
        (or deleted) without submitting resurrected on the next recompose or
        visit. The mount-echo ``Input.Changed`` Textual fires for the
        ``value=`` kwarg re-announces the same value, so storing it is
        idempotent.
        """
        event.stop()
        if self._library_selected_row_id != LIBRARY_ROW_BROWSE_SEARCH:
            # task-32226 (critique #9 row 25): task-32069 empties the BOX off
            # the Search/RAG canvas, but every keystroke still landed in
            # ``_rag_search_state.query`` -- so a word typed into the rail on
            # Media and abandoned was waiting in the Search/RAG query box the
            # next time that canvas opened. Off the canvas the query drives,
            # the keystrokes stay in the widget; only a SUBMIT (which selects
            # the Search/RAG row first) commits them.
            return
        if event.value != self._library_rag_query:
            # Final review I1: an edit ends the "Press Enter again" prompt.
            self._hide_library_rag_rail_ask_prompt()
        # The question Run would send, not the raw text: the rule the query
        # box and the Recent searches fill share (`library_rag_query_changes_run`).
        changes_run = library_rag_query_changes_run(self._library_rag_query, event.value)
        self._library_rag_query = event.value
        # task-4023 AC#6 (RC-08): mirror into the Search canvas's query box
        # when it is mounted, so the two visible inputs can never disagree
        # (the state is one; the widgets used to drift until a recompose).
        self._patch_sibling_library_search_input(
            "#library-rag-query-input", event.value
        )
        # TASK-34000.34 L-13 (Q2 ruling; R5): a rail Enter on this canvas runs
        # in the current mode, so in RAG Answer it spends -- keep the run gate
        # and the "To <provider> · <model>" line above Run in step with the
        # rail text, as typing in the query box itself does
        # (`update_library_rag_query`): a new question un-sticks a gate an
        # older in-flight or failed run left behind (B5, task-284; pre-flight
        # D5), while a whitespace-only edit -- or the mount echo -- leaves a
        # run in flight alone, so its Enter cannot bill the same question
        # twice. Residue, same as the snapshot path's documented trade-off: a
        # LOUD blocked callout is remounted by the next full refresh, not
        # here; Run stays disabled under any closed gate, so nothing can spend.
        if changes_run:
            self._reset_library_rag_in_flight_status()
        try:
            run_button = self.query_one("#library-rag-run-query", Button)
        except (NoMatches, QueryError):
            return
        panel_state = self._library_rag_panel_state()
        self._sync_library_rag_query_gate_widgets(panel_state, run_button)
        if changes_run:
            self._reveal_library_rag_paid_line(panel_state, run_button)

    def _reveal_library_rag_paid_line(
        self, panel_state: LibraryRagPanelState, run_button: Button
    ) -> None:
        """Bring the paid line and Run into view, once per rail edit session.

        TASK-34000.34 L-13 fix round 1 (review I1): after an answer, the
        Evidence reveal scrolls the line above Run off screen and focus is
        back in the rail, outside the panel, so a follow-up typed there
        would spend with no destination in sight. The session's first real
        edit that leaves RAG Answer ready to ask decides it: if
        "To <provider> · <model>: question + evidence" or Run is off screen,
        the panel scrolls just enough to paint both, never moving focus.
        Either way no later keystroke scrolls (an admitted run starts the
        next session), so a reader who scrolls away while typing is never
        pulled back (re-review N1).
        """
        query_state = panel_state.query_state
        if self._library_rag_rail_paid_line_revealed:
            return
        if query_state.mode != "rag" or not query_state.run_action.enabled:
            return
        try:
            panel = self.query_one("#library-search-rag-panel", LibrarySearchRagPanel)
            line = panel.query_one("#library-rag-query-quiet-line", Static)
        except (NoMatches, QueryError):
            return
        self._library_rag_rail_paid_line_revealed = True
        viewport = panel.scrollable_content_region
        if viewport.contains_region(line.region) and viewport.contains_region(
            run_button.region
        ):
            return
        # Run first, then the line above it: the two minimal scrolls leave
        # both painted (they share the query controls, a few rows apart).
        panel.scroll_to_widget(run_button, animate=False, immediate=True)
        panel.scroll_to_widget(line, animate=False, immediate=True)

    @on(Input.Submitted, "#library-search-input")
    async def handle_library_search_submitted(self, event: Input.Submitted) -> None:
        """Submit the rail-top query to the Search canvas.

        The rail search box is the single query truth for Library
        Search/RAG: submitting it seeds ``_library_rag_query``, selects the
        promoted Search canvas, and (for a non-blank query) runs it through
        the same exclusive-worker gate as the in-panel query box
        (``_start_library_rag_query``). A blank submit still lands on the
        Search canvas -- so a bare Enter always goes somewhere sensible --
        but never invokes the search service.

        TASK-34000.34 L-13 (AC#3): on the Search canvas the submit runs in the
        canvas's current mode (RAG Answer asks, like the in-panel Enter);
        from any other canvas it runs Search, and when that overrides a
        remembered RAG Answer the run's Evidence note line says so.

        Args:
            event: Input submit event emitted by the rail's search box.
        """
        event.stop()
        query = self._safe_text(event.value, max_length=LIBRARY_RAG_QUERY_MAX_LENGTH)
        # TASK-34000.34 L-13 (final review I1): whether "To <provider> ·
        # <model>" is painted at this Enter -- measured now, because the
        # submit below rebuilds the canvas. Only the Search canvas can ask.
        destination_painted = (
            self._library_rag_paid_line_painted()
            if self._library_selected_row_id == LIBRARY_ROW_BROWSE_SEARCH
            else None
        )
        changes_run = library_rag_query_changes_run(self._library_rag_query, query)
        self._library_rag_query = query
        remembered_mode = self._library_rag_mode
        ran_as_search_from_rail = False
        if self._library_selected_row_id != LIBRARY_ROW_BROWSE_SEARCH:
            ran_as_search_from_rail = self._library_rag_mode != "search"
            self._library_rag_mode = "search"
        await self._select_library_rail_row(LIBRARY_ROW_BROWSE_SEARCH)
        if self._library_selected_row_id != LIBRARY_ROW_BROWSE_SEARCH:
            # A dirty note editor sitting in an unresolved save conflict
            # aborts the row switch (`_select_library_rail_row` returns
            # early without moving `_library_selected_row_id`) -- the rail
            # submit must not run a query against a canvas the user never
            # actually reached, and must not record a history entry for it.
            # TASK-34000.34 L-13 fix round 1 (review Minor 4): nothing ran,
            # so a remembered RAG Answer was not overridden.
            self._library_rag_mode = remembered_mode
            return
        if changes_run or ran_as_search_from_rail:
            # Fix round 1 (review Minor 3): the shared rule typing uses. A
            # new question, or the forced Search replacing a RAG run (whose
            # outcome is discarded), must not be refused by that
            # older run's "Searching…"/"Answering…" gate and leave it stuck.
            # After the veto check, so a vetoed switch resets nothing.
            self._reset_library_rag_in_flight_status()
            self._sync_library_rag_scope_toggle_and_run_gate_widgets()
        if query.strip():
            await self._start_library_rag_query(
                ran_as_search_from_rail=ran_as_search_from_rail,
                rail_destination_painted=destination_painted,
            )
        self.call_after_refresh(self._focus_library_search_input)

    def _library_rag_paid_line_painted(self) -> bool:
        """Whether the line above Run is fully on screen (final review I1)."""
        try:
            panel = self.query_one("#library-search-rag-panel", LibrarySearchRagPanel)
            line = panel.query_one("#library-rag-query-quiet-line", Static)
        except (NoMatches, QueryError):
            return False
        return bool(panel.display) and panel.scrollable_content_region.contains_region(
            line.region
        )

    def _show_library_rag_rail_ask_prompt(self, panel_state: LibraryRagPanelState) -> None:
        """Ask for a second Enter, with the line above Run brought into view.

        TASK-34000.34 L-13 (final review I1, coordinator ruling: two-step). A
        rail Enter that would ask while "To <provider> · <model>: question +
        evidence" is off screen asks nothing: this fills the prompt row
        ("Press Enter again to ask <model>") and, once it is laid out,
        scrolls Run and the line (the prompt sits between them) into view.
        Focus stays in the rail; the next Enter asks only while the line is
        painted.

        Args:
            panel_state: The state the refused Enter would have run.
        """
        text = library_rag_rail_ask_prompt_text(panel_state.query_state)
        for prompt in self.query(f"#{LIBRARY_RAG_RAIL_ASK_PROMPT_ID}"):
            prompt.update(text)
            prompt.display = True
        self._library_rag_rail_ask_prompt_shown = True
        self.call_after_refresh(self._reveal_library_rag_rail_ask)

    def _reveal_library_rag_rail_ask(self) -> None:
        """Scroll Run, the prompt and the line above them into view."""
        try:
            panel = self.query_one("#library-search-rag-panel", LibrarySearchRagPanel)
            line = panel.query_one("#library-rag-query-quiet-line", Static)
            run_button = panel.query_one("#library-rag-run-query", Button)
        except (NoMatches, QueryError):
            return
        # Run first, then the line above it: two minimal scrolls paint both.
        panel.scroll_to_widget(run_button, animate=False, immediate=True)
        panel.scroll_to_widget(line, animate=False, immediate=True)

    def _hide_library_rag_rail_ask_prompt(self) -> None:
        """Clear the rail's second-Enter prompt: an edit, or a run, ends it."""
        if not self._library_rag_rail_ask_prompt_shown:
            return
        self._library_rag_rail_ask_prompt_shown = False
        for prompt in self.query(f"#{LIBRARY_RAG_RAIL_ASK_PROMPT_ID}"):
            prompt.update("")
            prompt.display = False

    def _focus_library_search_input(self) -> None:
        """Re-focus the search box after a submit-triggered recompose.

        ``handle_library_search_submitted`` rebuilds the whole screen, which
        remounts a brand-new ``#library-search-input``; without this, focus
        silently falls back to the screen after every search.
        """
        rail = self._active_library_rail()
        if rail is None:
            return
        try:
            rail.query_one("#library-search-input", Input).focus()
        except (NoMatches, QueryError):
            pass

    def _library_rail_search_placeholder(self) -> str:
        """Placeholder for the rail search box.

        The rail box always feeds the Search canvas now (see
        ``handle_library_search_submitted``), never a source-specific
        filter, so the placeholder is unconditional regardless of which
        rail row is active.

        Returns:
            The rail search placeholder text.
        """
        return "Search Library…"

    @on(Input.Changed, "#library-rag-query-input")
    async def update_library_rag_query(self, event: Input.Changed) -> None:
        """Refresh the run gate/status region without rebuilding results/history.

        B5 (task-284): unsubmitted query text affects the run gate
        (enabled/disabled, quiet-line/recovery messaging) and the scope
        summary/recovery widgets and inspector -- all cheap, bounded
        refreshes -- but never the Evidence results list or Recent-searches
        history (search runs on Submitted). This used to call the full
        panel refresh unconditionally, which tears down and remounts
        ~100+ widgets (every result row + every history row) on every
        keystroke even though neither depends on the query text.

        Resets only the in-flight/service-reported status
        (`_reset_library_rag_in_flight_status`), not the landed results --
        unlike a full reset, this can't desync the (deliberately untouched)
        results widget from what `_library_rag_results` says it holds, so
        clicking an already-visible evidence row keeps working while the
        user types a new, not-yet-submitted query. Without resetting the
        status at all, a query typed while a prior search is still
        in-flight (or just failed) would leave the run gate stuck showing
        "Searching..."/disabled forever, since that stale request's own
        outcome gets discarded by `_apply_library_rag_search_outcome`'s
        query mismatch guard once it lands. `_start_library_rag_query`
        (Submit/Run) does its own full reset immediately before it
        replaces the results/history widgets.

        Args:
            event: The Input.Changed event carrying the query field's
                current text.
        """
        event.stop()
        # A restored query can already match state while the retained rail
        # still shows its off-canvas empty value. Repair that sibling even
        # for the panel's mount echo, without resetting settled results.
        self._patch_sibling_library_search_input("#library-search-input", event.value)
        if event.value == self._library_rag_query:
            return
        # Final review I1: an edit ends the rail's "Press Enter again" prompt.
        self._hide_library_rag_rail_ask_prompt()
        changes_run = library_rag_query_changes_run(self._library_rag_query, event.value)
        self._library_rag_query = event.value
        if changes_run:
            # TASK-34000.34 L-27 fix round 2: a whitespace-only edit leaves
            # the question Run sends -- and any run of it in flight -- as is.
            self._reset_library_rag_in_flight_status()
        await self._refresh_search_rag_panel_state_widgets(
            include_results_and_history=False
        )

    @on(Input.Submitted, "#library-rag-query-input")
    async def submit_library_rag_query(self, event: Input.Submitted) -> None:
        """Run Library Search/RAG from the query field for keyboard-only users."""
        event.stop()
        await self._start_library_rag_query()

    def _reset_library_rag_retrieval_state(self) -> None:
        self._library_rag_results = ()
        self._library_rag_retrieval_status = ""
        self._library_rag_recovery_state = None
        self._library_rag_selected_result_id = ""
        self._library_rag_diagnostics = {}
        self._library_rag_searched_query = ""
        self._reset_library_rag_answer_state()

    def _reset_library_rag_answer_state(self) -> None:
        """Drop the answer and its staleness guards (PR-3 Task 4).

        Called wherever the results an answer was grounded in stop being the
        results on screen -- the mode toggle (via
        `_reset_library_rag_retrieval_state`) and the start of a new search.
        Clearing the two guard fields is what makes an in-flight answer's
        eventual arrival a no-op: `_apply_library_rag_answer` compares the
        request it was generated for against them, so an answer for a query
        (or mode) the panel has moved on from can never overwrite a newer
        one. The in-flight flag goes with them, so no reset path can leave a
        dangling "answering" status behind.
        """
        self._library_rag_answer = None
        self._library_rag_answer_query = ""
        self._library_rag_answer_mode = ""
        self._library_rag_answer_in_flight = False
        self._library_rag_answer_in_flight_provider = ""

    def _reset_library_rag_in_flight_status(self) -> None:
        """Un-stick the run gate without touching landed results (B5/task-284).

        Narrower than `_reset_library_rag_retrieval_state`: clears only the
        service-reported `retrieval_status`/`recovery_state` (the fields
        that can otherwise pin the run gate at "Searching..."/disabled or a
        stale failure/recovery message), leaving `_library_rag_results` and
        `_library_rag_selected_result_id` exactly as they are. Used by the
        query-edit path, which deliberately never touches the results/
        history widgets -- resetting those fields there without also
        rebuilding the widget would desync the two.

        The in-flight ANSWER flag (PR-3 Task 4) is cleared for the same
        reason its retrieval counterpart is: it too disables the Run button
        ("Answering…"), and a provider call has no bounded duration, so a
        user who starts typing a new query must not be locked out of running
        it until some model finishes. The landed `_library_rag_answer` itself
        is deliberately left alone -- it belongs to the results still on
        screen, exactly like them. The generation still running underneath
        keeps its guard fields, so its answer still applies when it lands
        (it answers the query those visible results were retrieved for).
        """
        self._library_rag_retrieval_status = ""
        self._library_rag_recovery_state = None
        self._library_rag_answer_in_flight = False
        self._library_rag_answer_in_flight_provider = ""

    @on(Button.Pressed, "#library-rag-run-query")
    async def run_library_rag_query(self, event: Button.Pressed) -> None:
        event.stop()
        await self._start_library_rag_query()

    @on(Button.Pressed, "#library-rag-open-import-export")
    async def open_import_export_from_library_rag(self, event: Button.Pressed) -> None:
        event.stop()
        # Drive the shell selection so the recomposed canvas resolves to the
        # Ingest canvas. The Import/Export row/mode this used to target is
        # retired -- the Ingest ▸ Import media canvas row is its only
        # surviving successor.
        await self._select_library_rail_row(LIBRARY_ROW_INGEST_MEDIA)

    @on(Button.Pressed, "#library-rag-mode-toggle")
    @on(Button.Pressed, "#library-rag-ask-as-answer")
    def cycle_library_rag_mode(self, event: Button.Pressed) -> None:
        """Cycle Library Search/RAG mode between keyword search and RAG answer.

        Also routes the "Ask as RAG Answer" offer to
        `_ask_library_rag_query_as_answer` (TASK-34000.34 L-13).
        """
        if event.button.id == LIBRARY_RAG_ASK_AS_ANSWER_ID:
            self._ask_library_rag_query_as_answer(event)
            return
        event.stop()
        self._library_rag_mode = (
            "rag" if self._library_rag_mode == "search" else "search"
        )
        self._reset_library_rag_retrieval_state()
        _sync_library_canvas(self, "search")

    def _ask_library_rag_query_as_answer(self, event: Button.Pressed) -> None:
        """Ask as RAG Answer: switch modes, keep the question, call nothing.

        TASK-34000.34 L-13 (AC#1). Offered under a Search that found nothing
        for a question-shaped query. An Answer is a paid provider call, so
        this only switches: the query box keeps its text (R4); the empty
        Search outcome is cleared, because it belongs to Search mode and an
        Answer needs a retrieval of its own; and Run takes focus with
        "To <provider> · <model>: question + evidence" on screen. The user's
        own Run is the only thing that spends. The review ruled out a silent
        fall-back to semantic retrieval.

        The landing waits one refresh past the recompose: inside the
        recompose's own callback the new children have no layout, so the
        query box could not be scrolled to the top, and Run's own reveal left
        the box and the paid-mode line clipped above it at 100x30. It is told
        the control focused at the press (the offer). The recompose removes
        the offer and the panel blurs it, so focus `None` is the expected
        state; focus anywhere else means the user moved on in between, and
        the landing leaves it alone (`_focus_library_rag_run_or_query`). A
        click-pressed offer makes it a pointer landing (fix round 3).
        """
        event.stop()
        origin = self.focused
        pointer = _pressed_by_pointer(event.button)
        self._library_rag_mode = "rag"
        self._reset_library_rag_retrieval_state()
        _sync_library_canvas(
            self,
            "search",
            then=lambda: self.call_after_refresh(
                self._focus_library_rag_run_or_query, origin, pointer
            ),
        )

    @on(Button.Pressed, ".library-rag-scope-toggle")
    def toggle_library_rag_scope_source(self, event: Button.Pressed) -> None:
        """Toggle one source type in/out of the Search/RAG retrieval scope (B2).

        Unlike the mode toggle, this does NOT reset in-flight retrieval or
        search history. It used to leave already-landed RESULTS visible too
        ("scope only affects the NEXT run") -- D4/task-5 fixed that:
        `LibraryRagPanelState.from_values` now filters already-landed rows
        against the current scope on every build, so a source toggled off
        hides its rows (and clears a selection pointing at one) in this
        exact recompose, not just the next run. Still a transition (like
        the mode toggle), so the canvas recomposes to pick up the new
        toggle labels, run-gate state, the now-filtered evidence list, and
        (if the scope is now empty) the A1 quiet line. (A double-click's
        stray second click never gets here: the panel's guard stops it,
        `LibrarySearchRagPanel._stray_press_absorbed`.)
        """
        event.stop()
        button_id = event.button.id or ""
        source_type = button_id.removeprefix("library-rag-scope-toggle-")
        if source_type not in LIBRARY_RAG_SCOPE_TOGGLE_SOURCE_TYPES:
            return
        if source_type in self._library_rag_scope_deselected:
            self._library_rag_scope_deselected.discard(source_type)
        else:
            self._library_rag_scope_deselected.add(source_type)
        _sync_library_canvas(self, "search")

    @on(Collapsible.Toggled, "#library-rag-history")
    def sync_library_rag_history_collapsed(self, event: Collapsible.Toggled) -> None:
        """Track manual expand/collapse so recomposes preserve the user's choice.

        `Collapsible._watch_collapsed` posts this message whenever the
        `collapsed` reactive changes through the normal watcher path -- in
        practice the user clicking the title. The results-arrival
        force-collapse in `_refresh_library_rag_history_widget` deliberately
        BYPASSES the watcher (`set_reactive` + `_update_collapsed`, task-4023
        AC#6 / RC-08: the watcher's animated `scroll_visible` sailed past the
        Evidence region), so it never reaches this handler; that path keeps
        the field honest itself -- `_apply_library_rag_search_outcome` sets
        `_library_rag_history_collapsed` at the transition.
        """
        event.stop()
        self._library_rag_history_collapsed = event.collapsible.collapsed

    @on(Button.Pressed, "#library-rag-history-clear")
    async def clear_library_search_history(self, event: Button.Pressed) -> None:
        """Clear all Library Search/RAG query history, in memory and on disk (D1)."""
        event.stop()
        self._library_search_history = ()
        self._persist_library_search_history([])
        await self._refresh_library_rag_history_widget(self._library_rag_panel_state())

    @on(Button.Pressed, ".library-rag-history-row")
    async def rerun_library_search_from_history(self, event: Button.Pressed) -> None:
        """Re-run (Search) or fill the query box with (RAG Answer) a Recent
        searches entry (TASK-34000.34 L-27)."""
        event.stop()
        pointer = _pressed_by_pointer(event.button)
        index = self._trailing_index(event.button.id)
        if index is None or index >= len(self._library_search_history):
            return
        query = self._library_search_history[index]
        # The question Run would send, not the raw box text (fix round 2):
        # the shared rule typing uses, see `library_rag_query_changes_run`.
        text_changed = library_rag_query_changes_run(self._library_rag_query, query)
        self._library_rag_query = query
        # Repopulate the visible query input too -- otherwise it keeps
        # whatever text (or blank) it held before the history row was
        # clicked. Set this before the run (Search) or the fill (RAG
        # Answer): `update_library_rag_query`'s `Input.Changed` handler is a
        # no-op once its value already equals `_library_rag_query` (true
        # here), so it can't clobber a new run's "searching" status either
        # way, but setting it first keeps the widget and state in lockstep.
        try:
            self.query_one("#library-rag-query-input", Input).value = query
        except (NoMatches, QueryError):
            pass
        # The equal-value Changed guard above also skips sibling synchronization.
        self._patch_sibling_library_search_input("#library-search-input", query)
        if library_rag_history_row_fills(self._library_rag_mode):
            # TASK-34000.34 L-27 (AC#7): a RAG Answer replay is a paid call,
            # so the row only fills the query. Reverses TASK-32716's
            # replay-answers rule on purpose (the spec wins); Search still
            # re-runs at once (AC#8). The row copy asks the same predicate.
            await self._fill_library_rag_query_from_history(
                text_changed=text_changed, pointer=pointer
            )
            return
        await self._start_library_rag_query()

    async def _fill_library_rag_query_from_history(
        self, *, text_changed: bool = True, pointer: bool = False
    ) -> None:
        """Put a Recent searches entry back in the query; ask nothing.

        TASK-34000.34 L-27 (AC#7). The run gate and the quiet line above Run
        refresh in place -- the same no-rebuild path typing takes (B5,
        task-284) -- and focus moves to Run, so the next Enter is the user's
        own, made with "To <provider> · <model>: question + evidence" on
        screen. When the gate is closed (no ready provider, no source in
        scope) Run cannot take focus, so the query box takes it -- the same
        landing as "Ask as RAG Answer" (pre-flight PF5) -- and the gate's
        own reason is shown, as an attempted run said before (R1).

        Args:
            text_changed: Whether the entry changes the question Run would
                send (`library_rag_query_changes_run`). Only a change resets
                an in-flight run's status, as typing does. The likeliest row is
                the question being answered (Run puts it first), and a reset
                there re-opened Run while the provider call went on, so one
                more Enter billed again (fix round 1, I1).
            pointer: Whether a Click pressed the row, which makes the
                landing a pointer landing (L-13 fix round 3).
        """
        origin = self.focused
        if text_changed:
            self._reset_library_rag_in_flight_status()
        await self._refresh_search_rag_panel_state_widgets(
            include_results_and_history=False
        )
        self.call_after_refresh(self._focus_library_rag_run_or_query, origin, pointer)
        run_action = self._library_rag_panel_state().query_state.run_action
        if run_action.enabled:
            return
        try:
            notify = self.app_instance.notify
        except AttributeError:  # No app, or a double without one (PR #4184 dev red).
            notify = None
        if callable(notify):
            notify(run_action.disabled_reason, severity="warning")

    def _focus_library_rag_run_or_query(
        self, origin: Any = None, pointer: bool = False
    ) -> None:
        """Land on Run with the mode, the query and its paid-mode line in view.

        TASK-34000.34 L-27/L-13. When the span from the mode toggle to Run
        fits the viewport, the panel scrolls just enough to show all of it:
        the mode ("✓ RAG Answer"), the text Run will send, the "To
        <provider> · <model>: question + evidence" line and Run (L-13 fix
        round 1, review Minor 1). Otherwise the query box goes to the top.
        Run is then focused without a scroll of its own. A closed gate
        disables Run, which cannot take focus, so the query box takes it.
        Nothing is scrolled or focused when the panel is gone, when neither
        target can take focus, or when the user has moved focus since the
        landing was asked for (L-27 fix round 1, Minor 2).

        Args:
            origin: The control focused when the landing was asked for (the
                Recent searches row, or the "Ask as RAG Answer" offer).
                Focus elsewhere now means the user moved on, and their
                choice wins; `None` focus means `origin` was removed or
                blurred by the panel's recompose. Pass `None` to skip this
                check.
            pointer: Whether a Click asked for the landing. A pointer landing
                stamps the panel (`LibrarySearchRagPanel.note_pointer_landing`),
                so whatever panel button its scroll puts under the pointer --
                Run itself, a Sources toggle -- absorbs a double-click's second
                click (L-13 fix round 3; final review C1).
        """
        try:
            panel = self.query_one("#library-search-rag-panel", LibrarySearchRagPanel)
            field = panel.query_one("#library-rag-query-input", Input)
            run = panel.query_one("#library-rag-run-query", Button)
            toggle = panel.query_one("#library-rag-mode-toggle", Button)
        except (NoMatches, QueryError):
            return
        focused = self.focused
        if origin is not None and focused is not None and focused is not origin:
            return
        target = run if run.focusable else field
        if not target.focusable:
            return
        # The toggle and Run share one parent (the query controls), so their
        # regions compare directly. Two minimal scrolls show the whole span:
        # Run first, then the toggle above it, which keeps Run in view.
        span = run.virtual_region_with_margin.bottom - toggle.virtual_region_with_margin.y
        if span <= panel.scrollable_content_region.height:
            panel.scroll_to_widget(run, animate=False, immediate=True)
            panel.scroll_to_widget(toggle, animate=False, immediate=True)
        else:
            panel.scroll_to_widget(field, animate=False, top=True, immediate=True)
        # Written at once, so nothing can move focus between the check above
        # and the write (`Widget.focus` defers through `call_later`).
        self._screen.set_focus(target, scroll_visible=False)
        target.call_after_refresh(target.scroll_visible, animate=False)
        # The newest landing decides: a keyboard one clears an older stamp.
        # The panel's guard reads it (`_stray_press_absorbed`, final review C1).
        panel.note_pointer_landing((target.id or None) if pointer else None)

    async def _start_library_rag_query(
        self,
        *,
        ran_as_search_from_rail: bool = False,
        rail_destination_painted: bool | None = None,
    ) -> None:
        panel_state = self._library_rag_panel_state()
        run_action = panel_state.query_state.run_action
        if not run_action.enabled:
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify(run_action.disabled_reason, severity="warning")
            return
        if rail_destination_painted is False and panel_state.query_state.mode == "rag":
            # TASK-34000.34 L-13 (final review I1): a rail ask spends only
            # with its destination painted; this Enter shows it instead.
            self._show_library_rag_rail_ask_prompt(panel_state)
            return
        self._hide_library_rag_rail_ask_prompt()
        # TASK-34000.34 L-13 (AC#3): only the newest ADMITTED start decides
        # whether the outcome carries the rail's "ran as Search" note -- a
        # refused one (a second Enter while the forced Search still runs)
        # leaves the in-flight run's note alone (fix round 1, review I2). It
        # also begins the next rail edit session (review I1).
        self._library_rag_rail_forced_search = ran_as_search_from_rail
        self._library_rag_rail_paid_line_revealed = False
        # TASK-34000.34 (R2, pre-flight PF3; AC#5, AC#7): Run disables itself
        # in place while a run is in flight, and Textual blurs a focused
        # control that disables; `Screen._reset_focus` then fell back to
        # Run's first focusable sibling, the mode toggle, so a keyboard
        # user's next Enter flipped the mode. A RAG replay and "Ask as RAG
        # Answer" now land on Run, so move focus to the query box first --
        # synchronously, before the disable, so focus never visits the
        # toggle. The box shows the question just sent; Enter there runs
        # again.
        focused = self.focused
        if focused is not None and focused.id == LIBRARY_RAG_RUN_ACTION_ID:
            for field in self.query("#library-rag-query-input"):
                self.app.set_focus(field, scroll_visible=False)

        request = LibraryRagSearchRequest(
            query=panel_state.query_state.query,
            source_types=panel_state.scope.selected_source_types,
            mode=panel_state.query_state.mode,
            top_k=panel_state.query_state.top_k,
            include_citations=panel_state.query_state.include_citations,
        )
        self._record_library_search_history(request.query)
        self._library_rag_results = ()
        self._library_rag_recovery_state = None
        self._library_rag_selected_result_id = ""
        self._library_rag_retrieval_status = "searching"
        self._library_rag_diagnostics = {}
        self._library_rag_searched_query = ""
        # PR-3 Task 4: a new search invalidates the previous answer AND any
        # generation still running for it -- clearing the guard fields is
        # what makes that older answer's arrival a discarded no-op rather
        # than a stale overwrite (`_apply_library_rag_answer`).
        self._reset_library_rag_answer_state()
        # The rail-top search box can invoke this mid-recompose -- it selects
        # the Search canvas via ``_select_library_rail_row`` and then runs the
        # query immediately after, before the scheduled recompose has mounted
        # ``#library-search-rag-panel``. The widget refresh is only attempted
        # when the panel is actually mounted; when it isn't, skipping is
        # non-fatal because the subsequent recompose renders the same state
        # (the status fields set above already carry it). This is an
        # explicit presence check, not a broad NoMatches/QueryError catch --
        # a prior version wrapped the whole refresh (results rows included)
        # in a blanket ``except (NoMatches, QueryError): pass``, which also
        # silently swallowed unrelated mid-rebuild query failures instead of
        # only tolerating the "panel not mounted yet" case it was meant for.
        if self.query("#library-search-rag-panel"):
            await self._refresh_search_rag_panel_state_widgets()
            # task-4023 AC#6 (RC-08): results used to land ~30 rows below
            # the fold behind the configuration region -- pressing Run left
            # the visible half of the canvas pixel-identical. Reveal the
            # Evidence region the moment a run starts (it already shows the
            # in-flight "Searching…" line), so the action visibly did
            # something at the point of action. The reveal keeps any live
            # panel control visible instead when it still owns focus.
            self.call_after_refresh(self._reveal_library_rag_results)
        self._execute_library_rag_search(request)

    @on(Button.Pressed, ".library-rag-result-action")
    async def select_library_rag_result(self, event: Button.Pressed) -> None:
        """Select an evidence row for inspector review and Console handoff."""
        event.stop()
        result_index = self._trailing_index(event.button.id)
        await self._select_library_rag_result_by_index(result_index)

    async def _select_library_rag_result_by_index(
        self, result_index: int | None
    ) -> None:
        """Shared select-evidence implementation (Task 12).

        Used by the "Select evidence" button handler above AND by the
        focused-card Enter key path (`action_library_rag_result_card_select`)
        so both routes run the exact same selection logic -- no duplicated
        implementation between the mouse and keyboard paths.

        Resolves `result_index` against the CURRENT panel state's
        (scope-filtered, D4/task-5) `results`, not the screen's raw
        `_library_rag_results` -- the rendered cards' indices come from
        `library_rag_results_body_children`'s `enumerate(state.results)`,
        which is that same filtered tuple. Indexing the raw list instead
        would misalign as soon as any earlier row is scope-hidden: e.g.
        clicking the second VISIBLE card after an earlier source is
        toggled off would select whatever sits at raw position 1, not the
        row actually shown at that card.
        """
        rows = self._library_rag_panel_state().results
        if result_index is None or result_index >= len(rows):
            return
        self._library_rag_selected_result_id = rows[result_index].result_id
        # TASK-34000.34 L-17 (AC#4): show the selection in place. The full
        # refresh remounted every card, so focus fell off the pressed control
        # to the last Sources toggle (scrolling the panel up to it) and the
        # next Enter flipped that source. It stays only as the fallback for a
        # mounted card set that no longer matches the results.
        if await self._apply_library_rag_selection_in_place():
            return
        await self._refresh_search_rag_panel_state_widgets()

    async def _apply_library_rag_selection_in_place(self) -> bool:
        """Update the evidence cards for a new selection without remounting them.

        TASK-34000.34 L-17 (AC#4). A selection changes three things on
        screen: each card title's ``is-selected`` class, each card's select
        label ("Selected evidence" on the chosen one), and where the single
        ``#library-rag-use-selected-in-console`` button sits (right after the
        selected card). This updates exactly those, under the same
        ``panel_refresh_lock`` the full refresh holds, so the control the
        user pressed is never removed: focus and the panel's scroll offset
        stay where they were.

        Returns:
            ``True`` when the panel now shows the selection, or when no
            Search panel is mounted (the next compose renders it from
            state). ``False`` when the mounted cards are not the current
            results (a newer outcome landed, or a rebuild is under way);
            the caller then runs the full refresh.
        """
        if self._library_selected_row_id != LIBRARY_ROW_BROWSE_SEARCH or not self.query(
            "#library-search-rag-panel"
        ):
            return True
        async with self._library_rag_panel_refresh_lock:
            panel_state = self._library_rag_panel_state()
            try:
                results = self.query_one("#library-rag-results", Vertical)
            except (NoMatches, QueryError):
                return False
            cards = list(results.query_children(".library-rag-result-card"))
            if (
                not results.is_attached
                or results._pruning
                or len(cards) != len(panel_state.results)
                or any(
                    card.name != row.result_id
                    for card, row in zip(cards, panel_state.results, strict=True)
                )
            ):
                return False
            selected_card = None
            for index, (card, row) in enumerate(zip(cards, panel_state.results, strict=True)):
                selected = row.result_id == panel_state.selected_result_id
                try:
                    title = card.query_one(f"#library-rag-result-{index}", Static)
                    action = card.query_one(
                        f"#library-rag-select-result-{index}", Button
                    )
                except (NoMatches, QueryError):
                    return False
                title.set_class(selected, "is-selected")
                action.label = library_rag_select_evidence_label(selected)
                # Button.label repaints but does not re-measure: without a
                # layout pass the button keeps "Select evidence"'s width and
                # the terminal shows "Selected" (AC#10 live run, 2026-12-13).
                action.refresh(layout=True)
                if selected and selected_card is None:
                    selected_card = card
            for stale in list(
                results.query_children("#library-rag-use-selected-in-console")
            ):
                await stale.remove()
            # TASK-41711: the exit fence.
            if selected_card is not None and results.is_attached and not results._pruning:
                await results.mount(
                    library_rag_use_in_console_button(panel_state),
                    after=selected_card,
                )
            return True

    @on(Button.Pressed, ".library-rag-result-open")
    async def open_library_rag_result(self, event: Button.Pressed) -> None:
        """Open a Search/RAG evidence result straight to its Library detail surface."""
        event.stop()
        index = self._trailing_index(event.button.id)
        await self._open_library_rag_result_by_index(index)

    async def _open_library_rag_result_by_index(self, index: int | None) -> None:
        """Shared open-evidence implementation (Task 12).

        Used by the "Open" button handler above AND by the focused-card `o`
        key path (`action_library_rag_result_card_open`) so both routes run
        the exact same open logic -- no duplicated implementation between
        the mouse and keyboard paths.

        Resolves `index` against the CURRENT panel state's (scope-filtered,
        D4/task-5) `results` -- see `_select_library_rag_result_by_index`'s
        docstring for why the raw `_library_rag_results` list is the wrong
        source once scope filtering can remove earlier rows.
        """
        rows = self._library_rag_panel_state().results
        if index is None or not (0 <= index < len(rows)):
            return
        row = rows[index]
        try:
            record_id = row.resolve_local_open_id()
        except ValueError as error:
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify(str(error), severity="warning")
            return
        await self._open_library_item_by_id(
            row.open_source_type,
            record_id,
            display_name=row.title,
        )

    def _focused_library_rag_result_card_index(self) -> int | None:
        """Return the evidence index of the focused `.library-rag-result-card`.

        Task 12/RAG-36: Enter/`o`/the `u` fast path all gate on the
        CURRENTLY FOCUSED widget being one of the per-result cards (not
        just any Button.Pressed/global key) -- this is the single place
        that resolves "which card" via the same `_trailing_index` helper
        the button handlers already use on their own ids. Returns `None`
        when nothing is focused or the focused widget isn't a result card
        (e.g. the query Input, a Button, or nothing at all), which every
        caller treats as a no-op.
        """
        focused = self.focused
        if focused is None or not focused.id:
            return None
        if not focused.id.startswith("library-rag-result-card-"):
            return None
        return self._trailing_index(focused.id)

    async def action_library_rag_result_card_select(self) -> None:
        """Enter on a focused evidence card: select it (Task 12/RAG-36).

        Mirrors clicking the row's own "Select evidence" button -- routes
        through the identical `_select_library_rag_result_by_index` no
        matter which input method triggered it.
        """
        index = self._focused_library_rag_result_card_index()
        if index is None:
            return
        await self._select_library_rag_result_by_index(index)

    async def action_library_rag_result_card_open(self) -> None:
        """`o` on a focused evidence card: open it (Task 12/RAG-36).

        Mirrors clicking the row's own "Open" button -- routes through the
        identical `_open_library_rag_result_by_index` no matter which input
        method triggered it.
        """
        index = self._focused_library_rag_result_card_index()
        if index is None:
            return
        await self._open_library_rag_result_by_index(index)

    @on(Button.Pressed, "#library-rag-use-selected-in-console")
    def use_selected_library_rag_result_in_console(
        self,
        event: Button.Pressed,
    ) -> None:
        """Stage selected evidence from the center results lane."""
        self._use_library_rag_result_in_console(event)

    async def action_library_rag_use_in_console(self) -> None:
        """Keyboard shortcut for staging selected Search/RAG evidence in Console.

        Task 12/RAG-36 focused-card fast path: when a `.library-rag-result-
        card` currently holds keyboard focus, `u` selects THAT evidence
        (same as Enter would) and then stages it, in one keystroke --
        instead of requiring the user to Tab to the card, press Enter to
        select, then press `u` to stage. This does not change `u`'s
        meaning when no card is focused (still stages whatever evidence
        was already selected, unchanged from before this task); it only
        adds a shortcut for the case where the user is looking straight at
        the evidence they want staged but hasn't explicitly selected it
        yet -- the same "act on what's focused" idiom Enter/`o` use.
        """
        if self._library_selected_row_id != LIBRARY_ROW_BROWSE_SEARCH:
            return
        index = self._focused_library_rag_result_card_index()
        if index is not None:
            await self._select_library_rag_result_by_index(index)
        self._stage_library_rag_result_in_console()

    def _use_library_rag_result_in_console(self, event: Button.Pressed) -> None:
        """Shared implementation for inspector and results-lane handoff controls."""
        event.stop()
        self._stage_library_rag_result_in_console()

    def _stage_library_rag_result_in_console(self) -> None:
        """Stage the selected Search/RAG evidence result in Console."""
        panel_state = self._library_rag_panel_state()
        console_action = panel_state.use_in_console_action
        if not console_action.enabled or panel_state.selected_result is None:
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify(console_action.disabled_reason, severity="warning")
            return

        opener = getattr(self.app_instance, "open_console_for_live_work", None)
        if not callable(opener):
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify(
                    "Use in Console is unavailable for Library Search/RAG.",
                    severity="warning",
                )
            return

        # TASK-34000.24: the same link-on-use decision the Media reader's
        # `c` acts on (fix round 1, I-2: ONE decision function) -- a local
        # item is linked into the active workspace before it is staged, so
        # `u` and `c` leave the same membership behind; a sampled row whose
        # block a link cannot resolve refuses here exactly as the reader
        # would; an item the depth state never sampled links too (I-1).
        decision, item_type, item_id = self._link_library_rag_result_on_use(
            panel_state.selected_result
        )
        if decision.kind == "refuse":
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify(decision.copy, severity="warning", markup=False)
            return
        link = decision.result

        # Task-2852 (b): Console's blocking first-run setup card visually
        # covers the whole workbench, so if we said nothing the user's
        # selection would silently vanish into a locked "Get started"
        # screen. The handoff still proceeds -- the evidence really is
        # staged, and a matching receipt appears on the locked Console
        # surface (AC #2, `console_setup_staged_receipt`) -- this is the
        # immediate half of that receipt. Final review of TASK-34000.24
        # (F7, 2026-10-20): the lock is read here but the notice is sent
        # only AFTER the opener reports success -- a refused stage now says
        # "Console could not take it", and "staged" beside it would be a
        # second, false sentence.
        console_locked = bool(self._console_setup_would_block())

        try:
            staged = opener(
                source="Library Search/RAG",
                title=panel_state.selected_result.title,
                payload=build_library_rag_console_live_work_payload(
                    panel_state.selected_result,
                    query=panel_state.query_state.query,
                ),
                status="staged",
                recovery="Review citations before sending.",
                action_label="Review evidence in Console",
            )
        except Exception:
            logger.opt(exception=True).warning(
                "Library Search/RAG Console handoff failed."
            )
            staged = False
        # Fix round 1 (I-2): the receipt is said only AFTER Console took the
        # stage, and a refused stage (``False``) or a raising opener takes
        # the membership this press wrote back with it -- the reader's own
        # rule. ``None`` is a caller that does not report. Fix round 2
        # (item 3): either way the user hears ONE plain sentence in the
        # reader's grammar -- the "stayed linked" variant when the unlink
        # failed, the plain one otherwise -- never silence.
        if staged is False:
            failure = (
                f"Can't use this {item_type or 'item'} in Console — Console could "
                "not take it. Next: try again."
            )
            if link is not None and link.written:
                outcome = unlink_item_from_workspace(
                    getattr(self.app_instance, "workspace_registry_service", None),
                    link.workspace_id,
                    item_type=item_type,
                    item_id=item_id,
                )
                self._invalidate_library_workspace_depth_state()
                if outcome is UnlinkOutcome.FAILED:
                    failure = (
                        f"Can't use this {item_type} in Console — Console could "
                        f"not take it, and the {item_type} stayed linked to "
                        f"{link.workspace_name}. Next: try again."
                    )
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify(failure, severity="warning", markup=False)
            return
        if console_locked:
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify(
                    LIBRARY_RAG_USE_IN_CONSOLE_LOCKED_NOTICE,
                    severity="information",
                )
        if link is not None and link.written:
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify(
                    f"Linked to {link.workspace_name} · staged in Console",
                    severity="information",
                    markup=False,
                )

    def _link_library_rag_result_on_use(
        self, result: Any
    ) -> tuple[LinkOnUseDecision, str, str]:
        """Decide a LOCAL evidence row's link-on-use (TASK-34000.24).

        The membership is keyed by the record's own id -- what
        ``LibraryRagResultRow.local_record_id`` parses off the retrieval
        spelling (``local:media:3`` -> ``3``) and what the Library row model
        reads -- never under the retrieval spelling, or the reader's gate
        would stay closed after the link. A row that is not a local record
        (server authority, an unusable id) stages as-is, unlinked.

        Args:
            result: The selected ``LibraryRagResultRow``.

        Returns:
            ``(decision, item_type, item_id)`` -- the seam's one decision
            (fix round 1, I-2) plus the membership key the caller needs to
            take its own write back.
        """
        item_type = library_workspace_item_type(
            str(getattr(result, "open_source_type", "") or "")
        )
        if item_type not in {"media", "note", "conversation"}:
            return LinkOnUseDecision(kind="stage"), "", ""
        try:
            item_id = str(result.local_record_id() or "").strip()
        except (ValueError, AttributeError):
            # Not a local record (server authority, unusable id): no local
            # membership to write.
            return LinkOnUseDecision(kind="stage"), "", ""
        decision = decide_link_on_use(
            self._library_workspace_depth_state().source_rows,
            getattr(self.app_instance, "workspace_registry_service", None),
            item_type=item_type,
            item_id=item_id,
            title=str(getattr(result, "title", "") or ""),
        )
        if decision.result is not None and decision.result.written:
            self._invalidate_library_workspace_depth_state()
        return decision, item_type, item_id

    async def _apply_library_rag_search_outcome(
        self,
        request: LibraryRagSearchRequest,
        outcome: LibraryRagSearchOutcome,
    ) -> None:
        """Resolve a completed Library Search/RAG worker's outcome into state.

        The state fields (results/status/recovery) always apply once the
        stale-query and stale-mode guards pass -- even if the user has since
        left the Search canvas (a different rail row, e.g. Media) -- so a
        dangling "searching" status can never survive: an outcome that lands
        while the user is elsewhere still resolves it, and re-entering the
        Search canvas composes from settled state instead of a stale
        in-flight line. Only the live widget refresh is skipped when the
        panel isn't mounted; there is nothing on screen to update.
        """
        if not self.is_mounted:
            return
        current_query = self._library_rag_panel_state().query_state.query
        if request.query != current_query:
            # Stale: a newer query has since replaced this one.
            return
        if request.mode != self._library_rag_mode:
            # Stale: the mode toggled mid-flight; this result belongs to
            # the mode the user has since left.
            return
        self._library_rag_results = outcome.results
        self._library_rag_retrieval_status = outcome.status
        self._library_rag_recovery_state = outcome.recovery_state
        self._library_rag_diagnostics = outcome.diagnostics
        if self._library_rag_rail_forced_search and request.mode == "search":
            # TASK-34000.34 L-13 (AC#3): disclose the rail's override on the
            # run's own note line (rendered at zero rows too).
            diagnostics = dict(outcome.diagnostics or {})
            diagnostics[LIBRARY_RAG_ROUTE_NOTES_KEY] = [
                *(diagnostics.get(LIBRARY_RAG_ROUTE_NOTES_KEY) or ()),
                LIBRARY_RAG_RAIL_RAN_AS_SEARCH_NOTE,
            ]
            self._library_rag_diagnostics = diagnostics
        self._library_rag_rail_forced_search = False
        # task-15 finding I3: `request.query` is what this outcome was
        # actually retrieved for -- already verified equal to the panel's
        # query at the top of this method (the stale-query guard above), so
        # it is safe to record as "the searched query" here.
        self._library_rag_searched_query = request.query
        self._library_rag_selected_result_id = ""
        # D1: the results-arrival transition is the ONLY place allowed to
        # force the `Recent searches` collapsible open/closed -- collapse it
        # once evidence lands (results take visual priority), expand it
        # when a search settles with nothing to show. Every other refresh
        # path leaves the user's manual expand/collapse alone.
        self._library_rag_history_collapsed = bool(self._library_rag_results)
        # Phase two. Deliberately before the mounted-panel check below: the
        # answer must be generated whether or not the user is looking at the
        # Search canvas right now (same reason the state fields above always
        # apply), and setting the in-flight flag here means the single
        # refresh below already paints "Answering…" instead of needing a
        # second one.
        self._start_library_rag_answer(request, outcome)
        if self._library_selected_row_id != LIBRARY_ROW_BROWSE_SEARCH or not self.query(
            "#library-search-rag-panel"
        ):
            return
        await self._refresh_search_rag_panel_state_widgets(force_history_collapse=True)
        # task-4023 AC#6 (RC-08): the landed evidence must be visible at
        # the point of action, unless a focused panel control needs the
        # viewport (TASK-32751). A newer focus choice takes precedence.
        self.call_after_refresh(self._reveal_library_rag_results)

    def _reveal_library_rag_results(self) -> None:
        """Reveal Evidence without scrolling the live keyboard target away.

        Mirrors the prompt-history idiom (``scroll_to_widget(..., top=True)``)
        on the panel's own ``VerticalScroll``. Called after a run starts and
        after its results land; a missing panel (user navigated away
        mid-flight) is a silent no-op. A focused descendant takes precedence:
        the user may still be editing the query or have moved to another
        control while retrieval was in flight. Read focus here, after refresh,
        rather than restoring a stale submit-time target (TASK-32751).

        In Search mode the Evidence heading and its count line are revealed
        beside that focused control too (final re-review Minor A): the count
        line was in view at 80x24 only by layout, and one more row above the
        results put it below the fold. Focus still wins when both cannot fit.
        """
        try:
            panel = self.query_one("#library-search-rag-panel", LibrarySearchRagPanel)
            heading = self.query_one("#library-rag-results-heading", Static)
        except (NoMatches, QueryError):
            return
        focused = self.focused
        if focused is not None and panel in focused.ancestors:
            panel.scroll_to_widget(focused, animate=False)
            if self._library_rag_mode == "search":
                for count_line in panel.query("#library-rag-results-count-line"):
                    panel.reveal_heading_and_first_line(heading, count_line)
            return
        panel.scroll_to_widget(heading, animate=False, top=True)

    def _start_library_rag_answer(
        self,
        request: LibraryRagSearchRequest,
        outcome: LibraryRagSearchOutcome,
    ) -> None:
        """Kick off phase two -- generate an answer from what retrieval found.

        Only rag mode ever answers: keyword Search is a retrieval mode and
        never reaches a provider. Only a settled `ready`/`empty` retrieval
        does either -- a `blocked`/`failed` outcome already renders its own
        recovery copy, and an answer built on a retrieval that did not run
        would be a guess wearing an answer's clothes.

        The zero-row (`empty`) case still generates: `generate_library_rag_
        answer` answers it honestly ("Nothing in your library supports an
        answer to that.") WITHOUT calling a provider, and keeping one path
        here means that rule lives in exactly one place instead of being
        re-derived by the screen. What it does NOT do is raise the
        "answering" in-flight status: no provider call is made, so there is
        no in-flight window worth showing -- and showing one would swap the
        quiet no-match line for the idle "No evidence yet" line for a frame,
        which is precisely the state that line exists to replace.

        Args:
            request: The retrieval request this outcome answers.
            outcome: The settled retrieval outcome.
        """
        # A new retrieval invalidates whatever answer was on screen, whatever
        # happens next in this method.
        self._reset_library_rag_answer_state()
        if request.mode != "rag":
            return
        if outcome.status not in LIBRARY_RAG_ANSWERABLE_RETRIEVAL_STATUSES:
            return
        chat_kwargs = self._library_rag_answer_chat_kwargs()
        if chat_kwargs is None:
            return
        # The run gate (`_library_rag_panel_state`'s `provider_name=`) and
        # this call both go through `library_rag_answer_provider_gate()`
        # (PR-T2 Task 7 -- endpoint name AND resolvable credentials, the
        # same question Console's readiness check asks); a `None` provider
        # below means the gate would already have blocked `rag` mode. One
        # gate call resolves both halves, where this used to resolve the
        # endpoint twice (finding I1).
        answer_gate = library_rag_answer_provider_gate()
        provider, model = answer_gate.provider, answer_gate.model
        if provider is None:
            # The run gate blocks rag mode without a ready provider, so
            # this is unreachable through the UI; if it ever is reached,
            # saying nothing is honest -- that gate's copy already explains
            # why.
            logger.debug("Library RAG answer skipped: no provider configured.")
            return
        # Built from state that has just been applied, so the note describes
        # THESE results (`library_rag_coverage_note` derives it from the
        # outcome's diagnostics + rows). Read before the in-flight flag is
        # raised so the status overlay can't affect it.
        coverage_note = self._library_rag_panel_state().coverage_note
        self._library_rag_answer_query = request.query
        self._library_rag_answer_mode = request.mode
        self._library_rag_answer_in_flight = bool(outcome.results)
        # PR-3 Task 3: named for the in-flight "Asking <provider>..." line
        # -- set unconditionally alongside the flag above (never gated on
        # `outcome.results` itself) since the panel-state builder is what
        # decides whether to forward it, keyed off that same flag.
        self._library_rag_answer_in_flight_provider = provider
        self._execute_library_rag_answer(
            request,
            results=outcome.results,
            coverage_note=coverage_note,
            provider=provider,
            model=model,
            chat_kwargs=chat_kwargs,
        )

    def _library_rag_answer_chat_kwargs(self) -> dict[str, Any] | None:
        """The `chat=` seam override for `generate_library_rag_answer`.

        Three cases, and the distinction between the last two is the whole
        point: an app with no `library_rag_answer_chat` attribute at all
        (the shipping `TldwCli`) gets `{}` -- i.e. the service's own default,
        `chat_api_call` -- so production needs no wiring to answer. An app
        that DOES carry the attribute owns the decision: a callable is used
        as the chat seam, and a non-callable (`None`) disables generation
        entirely, which is how `Tests/UI/app_factory.py` keeps every pilot
        that never opted into a fake off the network.

        Returns:
            Keyword arguments to forward to `generate_library_rag_answer`,
            or `None` when generation is disabled for this app.
        """
        if not hasattr(self.app_instance, "library_rag_answer_chat"):
            return {}
        chat_seam = self.app_instance.library_rag_answer_chat
        return {"chat": chat_seam} if callable(chat_seam) else None

    async def _apply_library_rag_answer(
        self,
        request: LibraryRagSearchRequest,
        answer: LibraryRagAnswer,
    ) -> None:
        """Resolve a completed answer worker's outcome into state.

        The two guards mirror `_apply_library_rag_search_outcome`'s: an
        answer generated for a query the panel has moved past, or for a mode
        the user has since left, is discarded rather than applied. They
        compare against `_library_rag_answer_query`/`_library_rag_answer_mode`
        -- the fields recording what the CURRENT generation is for -- because
        every invalidating transition clears them (`_reset_library_rag_
        answer_state`), and unlike the live query box those fields do not
        move when the user merely types (an answer belongs to the results
        still on screen, and typing deliberately leaves those alone: B5).

        Discarding never leaves a dangling "answering" status: the same
        transitions that clear the guard fields clear the in-flight flag with
        them, so whatever superseded this answer already settled the panel.
        """
        if not self.is_mounted:
            return
        if request.query != self._library_rag_answer_query:
            # Stale: a newer search (or a reset) owns the panel now.
            return
        if request.mode != self._library_rag_answer_mode:
            # Stale: the mode toggled mid-flight; this answer belongs to the
            # mode the user has since left.
            return
        self._library_rag_answer = answer
        self._library_rag_answer_in_flight = False
        if self._library_selected_row_id != LIBRARY_ROW_BROWSE_SEARCH or not self.query(
            "#library-search-rag-panel"
        ):
            return
        # Results and history are untouched by an answer landing -- only the
        # answer region, the run gate and the query status line change.
        await self._refresh_search_rag_panel_state_widgets(
            include_results_and_history=False
        )
        # Answer growth can move focused history below the viewport. Reveal
        # live focus after layout without restoring a superseded focus choice.
        for panel in self.query(LibrarySearchRagPanel):
            self.call_after_refresh(panel._reveal_focused_control)
        # TASK-34000.34 (AC#5): then the Answer heading and its first line,
        # never at the cost of that focus (`reveal_heading_and_first_line`).
        self.call_after_refresh(self._reveal_library_rag_answer)

    def _reveal_library_rag_answer(self) -> None:
        """Paint the landed Answer heading and its first line (AC#5)."""
        try:
            panel = self.query_one("#library-search-rag-panel", LibrarySearchRagPanel)
            heading = panel.query_one("#library-rag-answer-heading", Static)
            text = panel.query_one("#library-rag-answer-text", Static)
        except (NoMatches, QueryError):
            return
        panel.reveal_heading_and_first_line(heading, text)

    def _sync_library_rag_scope_toggle_and_run_gate_widgets(self) -> None:
        """Refresh the scope-toggle counts and the Run gate in place, with
        NO `await` (RAG-27 fix-review).

        Called by the snapshot-driven `_reconcile_library_entry_state`
        Search branch. Full panel refreshes serialize with each other using
        `panel_refresh_lock`, but this synchronous path deliberately does
        not wait for that lock. It can run during their awaited conditional
        widget removal/mounting.

        The Run button and reserved quiet line (which carries the named
        provider disclosure) stay mounted and are updated together through
        `_sync_library_rag_query_gate_widgets`. Full refreshes use the same
        helper before their first yield and never rebuild the quiet line.
        Thus a newer snapshot's gate/disclosure pair survives an older full
        refresh resuming, including the first real counts after a cold
        zero-count compose (task-2530).

        Trade-off (narrowed): the blocked-callout/recovery block below the
        quiet line is still NOT refreshed here -- it is the part that
        requires remove/mount, and `#library-rag-query-controls`'
        `has-recovery` class with it. So a snapshot that lifts the
        quiet no-scope blocker only to land on a LOUD one (rag mode with
        no provider configured: "Select a provider/model...") still shows
        no callout until the next full refresh. That residue cannot spend
        money -- every blocker it covers leaves Run disabled, and the
        quiet line, derived from the same state, shows no paid notice
        while one is in force. Accepted narrowly for this snapshot-driven
        path only; other panel refresh callers still run the full
        `_refresh_search_rag_panel_state_widgets` and are unaffected:
        `update_library_rag_query`, `_start_library_rag_query`,
        `_apply_library_rag_search_outcome` and `_apply_library_rag_answer`.
        `_select_library_rag_result_by_index` runs it only on its stale-card
        fallback (TASK-34000.34 L-17), so a selection is not such a trigger.

        (task-2075 D5) The *scope* region's own recovery block --
        `#library-rag-source-scope`'s `has-recovery` class plus its
        `library_rag_scope_recovery_children` -- gets different treatment:
        it IS kept honest here, but change-gated rather than refreshed on
        every call. A cold boot lands on this canvas before the first
        compose (`_library_selected_row_id` is already
        `LIBRARY_ROW_BROWSE_SEARCH`), so `compose()` renders the recovery
        banner from the zero-count defaults every fresh screen starts
        with; the very next snapshot -- real counts, taken by this
        in-place branch precisely because the row is already Search --
        previously never told that banner counts had arrived, leaving a
        stale "No Library sources yet" beside populated, enabled toggles.
        The change gate pairs the current scope container's weak identity
        with `library_rag_scope_shows_recovery(...)`. A new container from
        compose, navigation or panel recompose always gets a first mirror;
        repeated snapshots for that same container and visibility are no-ops.
        The weak reference avoids retaining a replaced widget tree (task-2377).
        """
        if self._library_selected_row_id != LIBRARY_ROW_BROWSE_SEARCH or not self.query(
            "#library-search-rag-panel"
        ):
            return
        panel_state = self._library_rag_panel_state()

        try:
            run_button = self.query_one("#library-rag-run-query", Button)
        except (NoMatches, QueryError):
            return
        self._sync_library_rag_query_gate_widgets(panel_state, run_button)

        options_by_source_type = {
            option.source_type: option for option in panel_state.scope.options
        }
        for toggle in self.query(".library-rag-scope-toggle"):
            if not isinstance(toggle, Button) or toggle.id is None:
                continue
            source_type = toggle.id.removeprefix("library-rag-scope-toggle-")
            option = options_by_source_type.get(source_type)
            if option is None:
                continue
            toggle.label = scope_toggle_label(option)
            toggle.disabled = not option.available

        try:
            self.query_one("#library-rag-scope-summary", Static).update(
                self._library_rag_scope_summary(panel_state)
            )
        except (NoMatches, QueryError):
            pass

        try:
            scope_container = self.query_one("#library-rag-source-scope", Vertical)
        except (NoMatches, QueryError):
            return
        recovery_key = (
            ref(scope_container),
            library_rag_scope_shows_recovery(panel_state.scope),
        )
        if recovery_key != self._library_rag_scope_recovery_key:
            # Updated eagerly (before the worker even starts) so a burst of
            # snapshots landing faster than the worker can run only ever
            # schedules one mirror per actual flip -- a repeat call with the
            # SAME new value during that window already matches the cache
            # and takes the branch above instead.
            self._library_rag_scope_recovery_key = recovery_key
            self.run_worker(
                self._mirror_library_rag_scope_recovery(),
                exclusive=True,
                group="library_rag_scope_recovery_mirror",
            )

    async def _apply_library_rag_scope_recovery_block(
        self,
        scope_container: Vertical,
        panel_state: LibraryRagPanelState,
    ) -> None:
        """Remove/mount `#library-rag-source-scope`'s recovery children.

        Shared by `_refresh_search_rag_panel_state_widgets` (the full
        refresh every OTHER panel caller awaits directly) and
        `_mirror_library_rag_scope_recovery` (the change-gated snapshot
        path above) so the two can never render this block differently.
        """
        scope_container.set_class(
            library_rag_scope_shows_recovery(panel_state.scope), "has-recovery"
        )
        recovery_widgets = scope_container.query("#library-rag-scope-recovery")
        import_buttons = scope_container.query("#library-rag-open-import-export")
        for widget in (*recovery_widgets, *import_buttons):
            await widget.remove()
        for child in library_rag_scope_recovery_children(panel_state):
            # TASK-41500: the awaits above can let the app's exit fence land
            # (``_exit``, set first by ``App.exit`` and ``TldwCli._shutdown``),
            # and Textual then refuses any mount here with MountError.
            if not scope_container.is_attached or scope_container._pruning:
                return
            await scope_container.mount(child)

    def _sync_library_rag_query_gate_widgets(
        self,
        panel_state: LibraryRagPanelState,
        run_button: Button,
        query_controls: Any = None,
    ) -> None:
        """Update the retained disclosure and Run from one state without yielding."""
        owner = self if query_controls is None else query_controls
        run_action = panel_state.query_state.run_action
        run_button.label = run_action.label
        run_button.tooltip = run_action.tooltip
        try:
            owner.query_one("#library-rag-query-quiet-line", Static).update(
                library_rag_query_quiet_text(panel_state)
            )
        except (NoMatches, QueryError):
            # A missing disclosure must never leave a runnable paid action.
            run_button.disabled = True
            return
        run_button.disabled = not run_action.enabled
        if self._library_rag_rail_ask_prompt_shown:
            # The rail's "Press Enter again to ask <model>" follows a provider
            # or model change while it shows; with none ready it clears.
            if not panel_state.query_state.ready_answer_provider:
                self._hide_library_rag_rail_ask_prompt()
            else:
                prompt_text = library_rag_rail_ask_prompt_text(panel_state.query_state)
                for prompt in owner.query(f"#{LIBRARY_RAG_RAIL_ASK_PROMPT_ID}"):
                    prompt.update(prompt_text)
        try:
            notice = owner.query_one("#library-rag-retrieval-notice", Static)
        except (NoMatches, QueryError):
            return
        notice_text = library_rag_retrieval_notice_text(panel_state)
        notice.update(notice_text)
        notice.display = bool(notice_text)

    async def _refresh_library_rag_query_status_widgets(
        self,
        panel_state: LibraryRagPanelState,
    ) -> bool:
        """Sync the Run button and the query region's conditional status block.

        Keep the always-present quiet line mounted: snapshot sync can run
        during the conditional callout's awaited remove/mount below. Both
        paths write the disclosure and gate together, before yielding, so
        this refresh cannot overwrite a newer snapshot's pair (task-2530).

        Returns:
            Whether the query controls are still mounted and not pruning, so
            the caller stops with this refresh once they are going.
        """
        owner = getattr(self, "_active_rag_refresh_panel", None) or self
        # TASK-44962: a recompose or removal prunes leaf first, so the
        # controls or Run can be gone while the panel is still found.
        controls = owner.query("#library-rag-query-controls")
        if not controls or not controls[0].is_attached or controls[0]._pruning:
            return False
        query_controls = controls[0]
        run_buttons = query_controls.query("#library-rag-run-query")
        if not run_buttons or run_buttons[0]._pruning:
            return False
        query_controls.set_class(
            library_rag_query_shows_full_recovery(panel_state.query_state),
            "has-recovery",
        )

        run_button = run_buttons[0]
        self._sync_library_rag_query_gate_widgets(panel_state, run_button, query_controls)

        for widget_id in (
            "library-rag-query-blocked-callout",
            "library-rag-query-recovery",
            # Remove the blocked callout's action too (task-32236).
            "library-rag-open-provider-settings",
        ):
            for widget in list(query_controls.query(f"#{widget_id}")):
                await widget.remove()
        kept = {
            "library-rag-query-quiet-line",
            "library-rag-retrieval-notice",
            LIBRARY_RAG_RAIL_ASK_PROMPT_ID,
        }
        callouts = [
            child
            for child in library_rag_query_status_children(panel_state)
            if child.id not in kept
        ]
        if (
            callouts
            and query_controls.is_attached
            and not query_controls._pruning
            and query_controls.query("#library-rag-query-quiet-line")
        ):  # TASK-41711: the exit fence
            await query_controls.mount(*callouts, after="#library-rag-query-quiet-line")
        return query_controls.is_attached and not query_controls._pruning

    async def _refresh_library_rag_answer_widgets(
        self,
        panel_state: LibraryRagPanelState,
    ) -> None:
        """Render Answer before the captured Evidence region when state changes.

        Use the same builder as compose and keep Answer a sibling of Evidence
        so rebuilding results leaves it alone. Compare the frozen answer by
        identity to avoid comparing its evidence bundle or remounting answer
        text during query edits.
        """
        panel_widgets = list(self.query("#library-search-rag-panel"))
        if not panel_widgets:
            return
        panel = panel_widgets[0]
        render_key = (
            panel_state.query_state.mode,
            panel_state.retrieval_status == "answering",
            panel_state.answer,
        )
        previous_key = self._library_rag_answer_render_key
        if (
            previous_key is not None
            and previous_key[0] == render_key[0]
            and previous_key[1] == render_key[1]
            and previous_key[2] is render_key[2]
        ):
            return
        anchors = panel.query_children("#library-rag-results")
        if not anchors:
            return
        results_anchor = anchors[0]
        if not results_anchor.is_attached or results_anchor._pruning:
            return
        for widget in list(panel.query("#library-rag-answer")):
            await widget.remove()
        # Textual marks retiring children before unlinking them.
        if not results_anchor.is_attached or results_anchor._pruning:
            return
        children = library_rag_answer_children(panel_state)
        if children:
            await panel.mount(*children, before=results_anchor)
        if results_anchor.is_attached and not results_anchor._pruning:
            self._library_rag_answer_render_key = render_key

    async def _refresh_library_rag_history_widget(
        self,
        panel_state: LibraryRagPanelState,
        *,
        force_collapsed: bool | None = None,
    ) -> None:
        """Rebuild the `Recent searches` collapsible content from state.

        Mutates the compose-time `Collapsible` in place (its `collapsed`
        reactive, then its `Contents` children) rather than replacing the
        whole widget -- two refreshes can be triggered back to back (the
        synchronous "searching" status refresh, then the search worker's
        own "outcome" refresh), and remove-then-mount of the same fixed ID
        from overlapping calls raises `DuplicateIds`. The lock serializes
        those calls so one full rebuild always finishes before the next
        starts.

        `force_collapsed` (D1) is `None` for every caller except the
        results-arrival transition in `_apply_library_rag_search_outcome`:
        `None` leaves the live widget's `collapsed` reactive exactly as the
        user left it; a `bool` applies the collapse below WITHOUT the
        watcher (task-4023 AC#6 / RC-08 -- see the inline comment). This is
        safe for full recomposes too (scope toggles, the mode toggle) -- not
        just in-place refreshes (query edits, and the stale-card fallback of
        `_select_library_rag_result_by_index`, TASK-34000.34 L-17) --
        because both writers keep the state field mirrored: a USER'S title click
        takes the watcher path and `sync_library_rag_history_collapsed`
        copies it into `_library_rag_history_collapsed`, while the
        force-collapse caller already set that same field at the transition,
        so `compose()` always rebuilds the `Collapsible` from the last
        choice instead of a stale field.
        """
        async with self._library_rag_history_refresh_lock:
            history_widgets = list(self.query("#library-rag-history"))
            if not history_widgets:
                return
            collapsible = history_widgets[0]
            if not isinstance(collapsible, Collapsible):
                return
            if force_collapsed is not None and (
                collapsible.collapsed != force_collapsed
            ):
                # task-4023 AC#6 (RC-08): assigning the reactive here used
                # to run Textual's ``Collapsible._watch_collapsed``, which
                # schedules an ANIMATED ``self.scroll_visible()`` -- at
                # results arrival that animation scrolled the panel to the
                # Recents strip at the BOTTOM, sailing past the Evidence
                # region (and overriding `_reveal_library_rag_results`,
                # found by spying ``panel.scroll_to``). Apply the visual
                # collapse without the watcher: the state field was already
                # set by the results-arrival transition, so skipping the
                # Collapsed/Expanded message loses nothing (the handler
                # only mirrors the value back into the same field). A
                # USER'S own title click still takes the normal watcher
                # path, scroll and all.
                collapsible.set_reactive(Collapsible.collapsed, force_collapsed)
                collapsible._update_collapsed(force_collapsed)
                collapsible.refresh(layout=True)
            try:
                contents = collapsible.query_one(Collapsible.Contents)
            except (NoMatches, QueryError):
                # Defensive, mirroring the two guards above: an "exclusive"
                # search worker can be cancelled mid-refresh by a newer one
                # (e.g. re-running a history entry while a prior query is
                # still settling), which can catch this specific
                # `Collapsible` instance between un/remounting its own
                # `Contents` child. The next refresh (there is always one --
                # every query/scope/selection change triggers one) picks up
                # the settled state; there is nothing to safely rebuild here.
                return
            for child in list(contents.children):
                await child.remove()
            if contents.is_attached:  # TASK-41711: the exit fence
                await contents.mount(*library_rag_history_children(panel_state))

    async def _refresh_library_rag_results_widgets(
        self,
        panel_state: LibraryRagPanelState,
    ) -> None:
        """Rebuild the Evidence region body from `library_rag_results_body_children`.

        Shared with `LibrarySearchRagPanel.compose()` (C1): both build rows,
        the searching line, recovery copy, and the empty state from the
        same function, closing the compose-vs-refresh duplication that
        previously let the two paths drift apart. Each row is now ONE
        `.library-rag-result-card` (Task 12/RAG-36) instead of several flat
        sibling widgets, but that card is still just another direct child
        of `results_container` -- the remove/remount loop below (skip
        `LIBRARY_RAG_RESULTS_STATIC_WIDGET_IDS`, tear down everything else,
        remount from `library_rag_results_body_children`) needed no change
        to stay in lockstep with the new structure.

        What DOES need explicit handling: this remove/remount cycle
        destroys and recreates the card widget INSTANCES, including
        whichever one currently holds keyboard focus (e.g. a refresh that
        lands while a card has focus, or the stale-card fallback of
        `_select_library_rag_result_by_index`; since TASK-34000.34 L-17 a
        normal selection updates the cards in place and never reaches
        here). Textual does not carry focus across a removed widget being
        replaced by a same-id successor, so without the save/restore below,
        a focused card would silently drop focus back to nothing --
        breaking the "Enter selects, then keep going" keyboard flow Task 12
        added.
        """
        results_container = self.query_one("#library-rag-results", Vertical)
        self.query_one("#library-rag-results-heading", Static).update(
            results_heading_text(panel_state)
        )
        focused = self.focused
        focused_card_id = (
            focused.id
            if focused is not None
            and focused.id
            and focused.id.startswith("library-rag-result-card-")
            else None
        )
        for child in list(results_container.children):
            if child.id in LIBRARY_RAG_RESULTS_STATIC_WIDGET_IDS:
                continue
            await child.remove()
        if results_container.is_attached:  # TASK-41711: the exit fence
            await results_container.mount(*library_rag_results_body_children(panel_state))
        if focused_card_id is not None:
            try:
                self.query_one(f"#{focused_card_id}").focus()
            except (NoMatches, QueryError):
                # The just-focused card's result can legitimately be gone
                # after the rebuild (e.g. a re-run landed a shorter result
                # set) -- falling back to no focus is correct there, not a
                # bug to paper over.
                pass

    @staticmethod
    def _library_rag_scope_summary(panel_state: LibraryRagPanelState) -> str:
        return library_rag_scope_summary(panel_state.scope)


# --- BEGIN generated search+rag-state shims (permanent; byte-for-byte canon) ---
# task 3: exposes every `LibraryRagSearchState` field under its original
# `_library_rag_<field>`/`_library_search_<field>` name on THIS controller
# too, reading/writing through the injected `rag_search_state_accessor`
# instead of a direct `self._rag_search_state` attribute (this class has
# none) -- same generator shape task 2 installed on `LibraryScreen`
# (deleted at cleanup, task 4, once this copy below made the screen's
# copy dead) and `LibraryConversationsController`/`LibraryCollectionsController`
# carry, attached programmatically so the class body gains no `FunctionDef`s
# (the size ratchet counts those). `SEARCH_PREFIXED_STATE_FIELDS` is
# imported from `library_rag_search_state` -- the dataclass's own module --
# so this is not a third independent literal copy of the one-field prefix
# exception; see that module's own docstring for the drift-risk note this
# avoids from the start.
for _rsc_field in dataclasses.fields(LibraryRagSearchState):
    _rsc_prefix = (
        "_library_search_"
        if _rsc_field.name in SEARCH_PREFIXED_STATE_FIELDS
        else "_library_rag_"
    )
    setattr(
        LibraryRagSearchController,
        _rsc_prefix + _rsc_field.name,
        property(
            lambda self, _n=_rsc_field.name: getattr(
                self._rag_search_state_accessor(), _n
            ),
            lambda self, value, _n=_rsc_field.name: setattr(
                self._rag_search_state_accessor(), _n, value
            ),
        ),
    )
del _rsc_field, _rsc_prefix
# --- END generated search+rag-state shims ---
