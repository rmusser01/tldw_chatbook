"""A size ratchet for `Library_Modules` controller files — self-defending.

**Why this test exists.** task-31203 AC#4 (Library decomposition wave 3,
the combined search+RAG series) requires governance for the controller
files landing under `tldw_chatbook/UI/Library_Modules/` as each
subsystem's extraction series completes — the same problem
`test_screen_size_ratchet.py` solved for `chat_screen.py`/
`library_screen.py`, but for the destination files a decomposition wave
writes INTO rather than the source it extracts FROM. As of this writing
five controllers exist (conversations reader/browse, export, collections
capture/main) at 300–2,000+ lines each, with wave 3 (search+RAG) and six
more subsystems still to land — nothing has governed their size until now,
even though the wave-2 final review flagged exactly this gap
(`library_collections_controller.py` at 1,689 lines, `library_
conversations_controller.py` at 1,738, called out by name).

**The design tension this test resolves.** The byte-for-byte canon
(`backlog/docs/library-decomposition-recipe.md` §1) moves method bodies
verbatim into their subsystem's controller — every sanctioned move commit
therefore INFLATES the receiving controller by design (`library_
collections_controller.py` grew by 64 method bodies in one PR; `library_
conversations_controller.py` by 40). A ratchet that only ever allows a
number to go DOWN, read literally, would make every wave's own
controller-PR fail its own governance the instant it lands — the exact
opposite of what `test_screen_size_ratchet.py` exists to catch (silent
creep between waves, not the wave's own sanctioned work). Governance here
must distinguish two things that both show up as "the file got bigger": a
sanctioned move (the number goes up because a cluster of real methods just
arrived, verified by the same PR that adds a wiring test for them) versus
ordinary feature-code creep landing in a controller between moves, because
— like `library_screen.py` before Task 1 of the Library decomposition plan
existed — the controller was the path of least resistance.

**The two automated checks, and what they do NOT do.** Exactly like
`test_screen_size_ratchet.py`, no test here can read intent, so this file
cannot mechanically tell "a sanctioned move" apart from "creep." What it
CAN do is what the screen ratchet already does in practice — see that
file's own wave-2 final-review precedent, where `_BUDGETS` rows were
RAISED twice, each time with a dated comment explaining why: a ceiling
that can only move in a diff a reviewer sees, with a reason attached, is a
fence a silent regression cannot climb even though a reviewed, justified
move can. The enforcement is therefore:

1. `test_controller_does_not_grow_past_its_budget` — a file may never
   exceed its pinned ceiling without that pin being edited in the same
   diff.
2. `test_budget_is_not_left_slack_after_a_move` — the pin may not sit far
   above the real measurement either, so a wave that raises the ceiling
   generously "to be safe" and then never lands, or overshoots its own
   landing, is caught too.

**Re-pin flow at a sanctioned move**: re-measure after the move lands
(`len(path.read_text(encoding="utf-8").splitlines())`, the same expression
`_measure` below uses) and set the row to the exact new value, in the SAME
commit — identical to the screen ratchet's own §6 rule
(`backlog/docs/library-decomposition-recipe.md` §6), same file, same
commit, never deferred to a follow-up.

**Why line count only, with no method-count column** (unlike the screen
ratchet, which tracks both). The screen ratchet's method count exists to
catch a class made shorter by *compressing* bodies rather than by
extracting responsibility — line count alone could not tell those apart on
`ChatScreen`/`LibraryScreen`, which are each exactly one class filling
their whole file, always named after the screen. Controller files under
`Library_Modules/` do not have that one-class shape: alongside the primary
controller/coordinator class, the byte-for-byte canon's
constructor-dependency-binding pattern (recipe §1) deliberately produces
small immutable helper classes in the SAME file — Protocol ports, request
"fences," result "receipts," and outcome snapshots (see
`CaptureRequestFence`/`CaptureArchiveReceipt` in `library_collections_
capture_controller.py`, or the `*Port` protocols in `library_notes_sync_
controller.py`). There is also no reliable filename convention for picking
"the" dominant class the way the screen ratchet does (`ChatScreen` in
`chat_screen.py`): `library_skill_import_controller.py`'s primary class is
`LibrarySkillImportCoordinator`, not `...Controller` — a naive
filename-derived class-name lookup would silently miss it entirely. Given
that, either (a) a per-file class-name override table would be needed
(reintroducing exactly the kind of hand-maintained list this test's
glob-based discovery was chosen to avoid), or (b) summing methods across
every class in the file would count the very helper-class proliferation
the canon encourages as if it were controller-responsibility growth,
punishing a pattern the recipe recommends. File line count has neither
problem, and it is the exact axis the wave's own design tension (moves
inflate lines) is stated in. A future row for a controller file that
happens to be genuinely one dominant class with no helper types could add
a method-count column for that row specifically without disturbing this
reasoning for the rest — none currently qualify.

**The self-defending property the screen ratchet does not have.**
`_BUDGETS` in `test_screen_size_ratchet.py` is a hand-maintained dict with
nothing that notices when a NEW screen file should have a row and does
not — that gap is exactly how `library_screen.py` went ungoverned for a
month while it tripled in size. This file instead globs
`tldw_chatbook/UI/Library_Modules/*_controller.py` at collection time and
asserts every match has a `_BUDGETS` row:
`test_every_controller_file_has_a_budget_row` fails, by name, the moment a
new wave-3+ controller module lands without one, with guidance on the row
to add. New controllers are therefore born governed: nothing needs to
remember to edit this test file when wave 3's search/RAG controller(s)
are created — only to add their row once the failure names them.

**What to do when this test fails.**
- Growth past the ceiling with no move in flight: this is the creep this
  test exists to catch. Reconsider whether the new code belongs in this
  controller at all — do NOT raise the number just to make the test pass.
- A sanctioned move just landed: re-measure and set the row to the exact
  new value, in the SAME commit, with a one-line dated comment (mirror the
  screen ratchet's comment trail immediately above its own `_BUDGETS`).
- An unlisted controller file: add its row at its current exact
  measurement — do not pick a round number "for headroom."
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LIBRARY_MODULES_DIR = _REPO_ROOT / "tldw_chatbook/UI/Library_Modules"
_CONTROLLER_GLOB = "*_controller.py"

#: path -> max lines. LOWER when a cleanup PR shrinks a controller; RAISE
#: (with a dated comment naming the landing PR) when a sanctioned move PR
#: adds a cluster of methods. Never raise to silence ordinary creep.
#:
#: First recorded 2026-09-03 by task-31203 AC#4 (Library decomposition
#: wave 3, Task 1 — controller-file size governance), at each file's exact
#: measured line count as of the wave-2 close (conversations, export, and
#: collections series all landed; wave 3's own search+RAG controller(s)
#: not yet created, so not yet rows here — they are born governed by the
#: glob in `test_every_controller_file_has_a_budget_row` the moment they
#: exist, and get their own row at that point).
# 2026-10-31 PR3166: exact final integration measurements under the user
# backlog size-limit waiver; no spare budget and no behavioral guard changes.
_BUDGETS: dict[str, int] = {
    # Re-pinned 2026-09-19 (core-review TASK-32809.1). The ratchet had
    # gone red on dev: 15 controller rows had been overrun by feature
    # work landing in the controllers between moves (the core-tests job
    # collects this file, so it was failing). Per the recipe's
    # pin==measurement rule (backlog/docs/library-decomposition-recipe.md
    # §6) each red row below is re-set to its exact current line count so
    # the ceiling tracks reality again and the file can only shrink from
    # here; nothing is raised above measured. This is a baseline reset,
    # not a sanctioned decomposition move -- decomposition candidates are
    # recorded separately (TASK-32809.3), none opened here.
    # 2026-09-05, wave-6 final review (`origin/dev` reconciliation merge):
    # BOTH rows below are dev-side controllers, not this wave's work. Dev
    # created `library_character_repair_controller.py` and `library_
    # navigation_controller.py` without adding either to this table, so
    # `test_every_controller_file_has_a_budget_row` -- the self-defending
    # property this file exists for -- named them the moment the merge
    # landed them here. That is the glob doing its job on someone else's
    # miss; they are governed at this merge rather than left to whichever
    # branch next trips the check. Pinned at their exact measured line
    # counts (`len(path.read_text(encoding="utf-8").splitlines())`, this
    # file's own `_measure` expression), no headroom.
    # owner decision 2026-10-04 (expand limits), 2026-12-15: TASK-34100.16.1.5
    # review r2 +12: the repair dialog's refresh and repair run through
    # run_finite_local_worker (518 -> 530, measured).
    "tldw_chatbook/UI/Library_Modules/library_character_repair_controller.py": 530,
    "tldw_chatbook/UI/Library_Modules/library_collections_capture_controller.py": 699,
    # 2026-11-13, TASK-40328: the entry load repaints the capture panes in
    # place (``_sync_library_collections_capture_panes``): 1689 -> 1698
    # (measured). Review r14ls-rev1: the same repaint re-syncs the rail's
    # count and Details in place: 1698 -> 1702 (measured). Review r14ls-rev2:
    # the first layout sync retries the restore's focus id: 1702 -> 1714
    # (measured). Review r14ls-rev3: only while focus is still on the exact
    # grip the restore parked it on: 1714 -> 1720 (measured). 2026-11-15,
    # TASK-41126: every Collections action repaints the panes in place through
    # one serialized sync (the whole-screen recompose kept as its fallback):
    # 1720 -> 1733 (measured). 2026-11-15, TASK-41130: a first visit's layout is
    # resolved from the screen's width (one resolver shared with the layout
    # sync) and the r14ls-rev2/rev3 focus retry is gone: 1733 -> 1740 (measured).
    # 2026-11-16, TASK-41126 review r15lc-rev1: the saved-search page repaint
    # takes the same pane-sync lock: 1740 -> 1741 (measured). The pane sync
    # reads an open Quick Capture form's mounted fields: 1741 -> 1747 (measured).
    # Review r15lc-rev2: Clear and a landed link empty the free-text fields a
    # repaint now keeps: 1747 -> 1756 (measured). 2026-11-18, TASK-41503: a
    # toggle before the first measure keeps its priority, and a hard delete
    # refused as stale reloads the capture: 1756 -> 1771 (measured). Review
    # r16mo-rev1: the early toggle reaches the measured resolve as an explicit
    # priority, bound to its shell: 1771 -> 1782 (measured).
    # repaint now keeps: 1747 -> 1756 (measured). 2026-11-18, TASK-41504
    # review r16fo-rev1: an empty page's entry lands on Quick Capture unless
    # a scope or filter narrowed it: 1756 -> 1776 (measured).
    # 2026-11-18, TASK-41504 fix round 1 on the round-16 stack (TASK-41503's row plus this branch's growth): measured 1802.
    "tldw_chatbook/UI/Library_Modules/library_collections_controller.py": 1802,
    # TASK-32659: bounded saved-search loading, including authority/request fencing.
    "tldw_chatbook/UI/Library_Modules/library_collections_saved_search_controller.py": 49,
    # TASK-33628.10: 976 -> 964. The ensure-selection decision moved to
    # library_conversation_reader_freshness.py with its new transcript re-check.
    # 964 -> 967 (2026-10-03, Qodo #2989): a completed load calls that module's
    # recheck_settled_load, so a load a list read found in flight is re-checked.
    # 967 -> 983 (2026-11-06, TASK-38981 review; owner size waiver): a
    # conversation picked from the list holding the narrow stage takes it back.
    # 2026-12-13, TASK-34000.35 L-09 (owner decision 2026-10-04: expand limits,
    # don't contort code): a filter that drops the loaded conversation loads its
    # first match or fences its actions; the first match loads behind the list
    # (``hand_stage=False``): 983 -> 991 (measured). Re-review: the PF5 rule
    # is one shared pure helper, called from the version-None path: 991 -> 993
    # (measured).
    # 2026-12-15, TASK-34000.35 L-31 fix round 1 (owner decision 2026-10-04:
    # expand limits, don't contort code): closing Find ends its search (the
    # sync's guard) and Find is per conversation (a different pick drops the
    # query and closes the bar): 993 -> 1038 (measured).
    "tldw_chatbook/UI/Library_Modules/library_conversation_reader_controller.py": 1038,
    # 2026-12-13, TASK-34000.35 L-09 (owner decision 2026-10-04: expand limits,
    # don't contort code): a filter that drops the loaded conversation loads its
    # first match or fences its actions: 1800 -> 1830 (measured). Review fix
    # round 1 (I-1): the filter settles on the reader's target, a pick still
    # loading, else the loaded one: 1830 -> 1838 (measured). Re-review R-1: a
    # row press the current page no longer lists is refused: 1838 -> 1859
    # (measured). AC#2: Use as source runs every refusal that needs no link
    # first, then links, and takes back the link a refused stage leaves:
    # 1859 -> 1900 (measured). Fix round 0: an opener that raises takes the
    # link back too and says so: 1900 -> 1917 (measured). 2026-12-15, L-31
    # fix round 1: the Escape label reads "close" while an open Find bar owns
    # Escape: 1917 -> 1920 (measured).
    "tldw_chatbook/UI/Library_Modules/library_conversations_controller.py": 1920,
    # 2026-10-21, TASK-34000.22 fix round 1 (owner decision 2026-10-04: raise
    # the row to the measured value): 1453 -> 1492. Dev itself was already
    # over this row at 1484 (one of dev's own pre-existing ratchet reds);
    # this task adds 8 lines -- the Media authoring forms' dirty refusal
    # beside the Export… opener's note flush (C-1).
    # 2026-11-06, TASK-38989 (owner size waiver): 1492 -> 1501. The export
    # body gains the local-content lifetime span that only the screen's
    # stale duplicate carried; library_screen.py drops 79 lines with it.
    # 2026-11-13, TASK-40297: the quality strip's open/close and pick repaint
    # the ‹ Library bar's guard: 1501 -> 1504.
    "tldw_chatbook/UI/Library_Modules/library_export_controller.py": 1504,
    # 2026-09-05, wave-5 task 2 (ingest controller PR, series 2/3): born
    # governed the moment this file existed (task-31203 AC#4's glob-based
    # discovery, recipe §17) -- 57 moved methods (byte-for-byte) + a
    # 37-parameter constructor (self + screen + 35 named dependencies; see
    # the module's own docstring for the full 78-candidate/21-exclusion
    # derivation, including 6 instance-attribute-monkeypatch exclusions
    # found only by running the battery) pinned at its exact measured line
    # count.
    # Task 2 fix round 1 (post-review): `_resolve_ingest_source` excluded
    # (module-globals coupling on `validate_path_simple`/`validate_url`,
    # found by the mechanical module-globals census, not the battery --
    # see the screen ratchet's own comment above for the full incident);
    # 56 moved methods, one named dependency added for its mover caller.
    # Constructor arity verified with `inspect.signature(LibraryIngest
    # Controller.__init__)` rather than hand-counted: 37 -> 38 params excl.
    # `self` (1 positional `screen` + 36 -> 37 keyword-only named
    # dependencies), a clean +1 matching the one new dependency. Dead
    # imports removed (`logger`, `validate_path_simple`, `validate_url` --
    # all now unused in this file). 2510 -> 2536 lines.
    #
    # 2026-09-05, wave-5 task 3 (ingest cleanup, series 3/3): comment-only
    # growth, no method body touched (56 movers unchanged -- cleanup prunes
    # the SCREEN's delegators, not the controller's own methods, per the
    # collections/search+RAG/skills precedent). Four moved-docstring-
    # adjacent module/constructor docstring corrections: two stray "63"
    # counts (should be 56 -- an arithmetic slip inherited from an earlier
    # draft, never 78-22 or any other real derivation), the "LibraryScreen
    # keeps one-line delegators under every one of these 56 original names"
    # claim (now false for 6 of the 56, this task's own screen-side prune),
    # and the `_apply_library_ingest_backend_save`/`_sync_library_canvas`
    # module-globals census evidence (corrected from 7 files/~20 sites to
    # the true 10 files/38 sites -- 3 files missed by task 2's own grep
    # because their patch sites used a variable name other than
    # `library_screen`/`library_screen_module`; see the recipe's §3 for the
    # full correction) -- all fixed in this task, +22 lines. 2536 -> 2558.
    #
    # 2026-09-05, wave-5 task 3 fix round 1 (post-review, counts only):
    # comment-only growth, no method body touched. The `_sync_library_
    # canvas` census's own "site" definition (one match/line of the
    # 3-shape pattern set, deduplicated per file) and its reproducible
    # 10-file breakdown summing to 38 were added to this module's own
    # docstring so a reviewer can re-derive the number without re-running
    # the census script. 2558 -> 2569.
    #
    # 2026-09-05, wave-5 final review: `origin/dev` merge (89 commits since
    # this branch's merge-base 68f9d865f). Dev edited one ALREADY-MOVED body
    # after the move landed -- `handle_library_ingest_clear_finished` gained
    # a 13-line stale-outcome prune (task-28007's Qodo review round) -- so
    # the edit follows the body here rather than resurrecting the screen's
    # copy: +13 ported lines, +5 for the `library_ingest_analyze_outcomes_
    # accessor` constructor parameter and its 4-line comment, +3 for storing
    # it, +12 for the same-named property that lets the ported lines stay
    # byte-for-byte with dev's, and +21 of module docstring recording the
    # divergence, the new group-(b) binding, and the follow-up task
    # (task-31651) that folds the field into `LibraryIngestState` proper.
    # No other body touched; 56 movers unchanged. 2569 -> 2623.
    #
    # 2026-09-05, wave-5 ROUND-2 `origin/dev` merge (72 commits since the
    # previous reconciliation's merge-base 93388ba69). Dev edited TWO more
    # already-moved bodies, both with TASK-31521 suspend gates (the Library
    # route became reusable, so navigation suspends the screen instead of
    # unmounting it): `_handle_library_ingest_registry_changed` defers its
    # dynamic-region rebuild, footer re-registration, source-snapshot
    # re-read and landing-attention sync while hidden, and `_handle_library_
    # ingest_progress_changed` skips pure DOM patching. Same rule as last
    # round -- the edit follows the body, the screen keeps its one-line
    # delegators: +20 ported lines (exactly dev's own delta on those two
    # bodies, so both port byte-for-byte), +15 for three new constructor
    # parameters and their comments (`library_screen_suspended_accessor`,
    # `library_ingest_suspended_activity_accessor`, `set_library_ingest_
    # suspended_activity`), +7 for storing them, +32 for the two same-named
    # properties (one getter-only, one getter/setter) that keep the ported
    # lines byte-for-byte, and +24 of module docstring (group (b) 8 -> 10,
    # and the divergence paragraph rewritten from one body to three).
    # Keyword-only constructor arity measured, not assumed: 38 -> 41 (43
    # total including `self` and `screen`). No other body touched; 56 movers
    # unchanged. 2623 -> 2721.
    # 2026-10-23, TASK-34000.20 (owner decision 2026-10-04: a fix over a size
    # ratchet raises the row to the measured value). dev `d0d926e11b` was
    # ALREADY over this row before the P1-C batch (measured 3087 vs 3080).
    # This task adds `_library_ingest_preflight_is_current`, the wait-gate at
    # the top of `_submit_library_ingest_form` (Enter and Start now import
    # only on a pre-check for the current text), the armed-submit fire in
    # `_apply_library_ingest_preflight_result`, the debounce stop + arm
    # re-point in `_trigger_library_ingest_preflight`, and two disarm sites:
    # 3080 -> 3164 (measured).
    # 2026-10-23, TASK-34000.20 fix round 1 (same owner decision): the armed
    # submit is bound to its exact text and fires only while the ingest row
    # is selected, the Library screen is active and the field still shows
    # that text (`_arm_/_disarm_library_ingest_submit`,
    # `_library_ingest_submit_may_fire`, `_library_ingest_preflight_worker_
    # is_live`), a press on a current not-found verdict re-checks, and the
    # trigger normalises whitespace: 3164 -> 3242 (measured).
    # 2026-10-23, TASK-34000.20 fix round 2 (same owner decision): the fire-time
    # text check reads the live path Input instead of the form echo
    # (`_library_ingest_submit_may_fire`): 3242 -> 3247 (measured).
    # 2026-10-24, TASK-34000.20 P1-C final fix round (same owner decision): a
    # press on a CURRENT verdict that shut the gate for what the check found
    # (empty folder, nothing importable, nothing the server takes) re-checks
    # like the path problem does (`_library_ingest_gate_is_shut_by_the_
    # precheck`, I-B): 3247 -> 3281 (measured).
    # 2026-12-03, TASK-34000.33 L-30a (owner decision: expand limits, don't
    # contort code; owner ruling that day: folders two-step): the Enter chip
    # follows each path keystroke and names what this press does from the
    # submit's own predicates (now delegating to `library_ingest_state`),
    # and a folder's armed press never fires: 3281 -> 3285 (measured; the
    # file was 3276 before this change, so +9).
    # 2026-12-03, TASK-34000.33 L-30a fix round 1 (same owner decision): a
    # click from the path field re-checks on blur, and its press imports when
    # that re-check finds the same folder whose count was on the button
    # (`_apply_library_ingest_preflight_result`, I1); fix round 2: the chip
    # hedges a capped duplicate probe's count as "up to N" (N2) and states a
    # capped scan's count exactly (N1): 3285 -> 3297 (measured).
    # 2026-12-03, TASK-34000.33 L-30b (same owner decision): a local batch's
    # header "Cancel remaining (N)" is routed to the registry
    # (`_cancel_library_ingest_batch_remaining`, which leaves a transcription
    # whose executor hand-off is in flight to start) and the settle receipt
    # counts cancelled files: 3297 -> 3332 (measured). Fix round 1 (review
    # Minor 4): a receipt with cancellations also states "0 imported" (AC#5):
    # 3332 -> 3334 (measured).
    # 2026-12-03, TASK-34000.33 L-33c (same owner decision): a preparation-line
    # change does not disarm "Clear finished": 3334 -> 3336 (measured).
    # 2026-12-03, TASK-34000.33 L-30b live fix (same owner decision): the
    # Import footer's resync goes through the screen's own footer pipeline
    # (`_library_footer_shortcuts`), so a focused path field never advertises
    # "/ search" or "r retry", which it types: 3336 -> 3360 (measured).
    # 2026-12-10, TASK-34000.33 L-30b live fix r3 (same owner decision): a
    # whole-canvas rebuild hands the path field's focus back without
    # scrolling to it, its restore waits for the rebuilt canvas, and a tick
    # during the rebuild -- including the moment between the old canvas's
    # removal and the new one's mount -- no longer starts a second one:
    # 3360 -> 3415 (measured).
    # 2026-12-10, TASK-34000.33 review round 4 N-1 (same owner decision): a
    # repaint skipped during a rebuild is owed and paid once, in place, after
    # the rebuilt canvas lands: 3415 -> 3452 (measured).
    # 2026-12-10, TASK-34000.33 structural tick fix (owner ruling 2026-12-10:
    # a progress tick updates only the queue rows in place): a tick has its
    # own in-place paint; the r3 rebuild guard, the owed repaint and the
    # restore's wait are gone: 3452 -> 3426 (measured).
    # 2026-12-11, TASK-34000.33 review round 5 M3 (same owner decision): the
    # held-back rail re-read is paid by one method, also on leaving Import:
    # 3426 -> 3436 (measured).
    # 2026-12-11, TASK-34000.33 PR #4085 CI (same owner decision): a busy
    # Import form holds focus's place for the recompose that ends the busy
    # state, instead of the rail taking it: 3436 -> 3488 (measured).
    "tldw_chatbook/UI/Library_Modules/library_ingest_controller.py": 3488,
    # Re-pinned to the measured value 2026-09-19 by the core-review ratchet
    # re-baseline (TASK-32809.1), which SUPERSEDES the prior Library-wave
    # stance of holding this row at 371. That stance was correct FOR A
    # LIBRARY EXTRACTION PR (raising a dev-owned creep pin there would
    # launder dev-side debt behind a Library merge). This is not that: the
    # core review's explicit, reviewed job was to make every red ratchet
    # green again at its true current size so the ceiling is meaningful and
    # the file can only shrink from here. The creep is still dev's and still
    # needs a decomposition owner (recorded in
    # backlog/docs/size-decomposition-candidates-2026-09-18.md); this pin
    # just stops the ratchet lying about where the file is.
    "tldw_chatbook/UI/Library_Modules/library_media_browse_controller.py": 720,
    # 2026-09-06, wave-7 task 2 (media controller PR, media series 2/3): born
    # governed the moment this file existed (task-31203 AC#4's glob-based
    # discovery, recipe §17) -- 140 moved methods (byte-for-byte; every one
    # verified TEXT-identical AND AST-identical to its pre-move screen body,
    # in both directions) plus the constructor/property scaffolding the canon
    # requires, pinned at its exact measured line count. Constructor arity
    # MEASURED with `inspect.signature(LibraryMediaController.__init__)`,
    # never hand-counted: 85 parameters including `self` -- 1 positional
    # (`screen`) + 83 keyword-only named dependencies (1 state accessor + 11
    # read-only shared-shell-state accessors + 5 read/write pairs = 10 + 2
    # media-wiring-controller accessors + 24 shell helpers + 35 late-binding
    # callables for the exclusions). 174 class-level `property` objects: 92
    # hand-written bindings + the 82 generated flat-name state shims. See the
    # module's own docstring for the full 251-candidate / 111-exclusion
    # derivation and the single-controller decision (one connected component
    # of 213 by call graph, 238 once shared-state edges are added, out of
    # 251 -- no second component of any size, and the plan's own candidate
    # browse-vs-trash seam measured at 16 cross-call edges and 6 shared state
    # fields).
    #
    # 2026-09-06, wave-7 task 2 fix round 2 (post-review, docstring only):
    # comment growth, no method body touched (140 movers unchanged, all still
    # byte-for-byte, re-verified TEXT- and AST-identical after the edit).
    # Three census claims in this module's own docstring were corrected in
    # place: exclusion class 2 asserted that all 16 instance-monkeypatch names
    # have a MOVER calling them, which a re-derived caller map shows is true
    # of 9 and false of 7 (those 7 are held by recipe §3's OPENING rule --
    # a patched name keeps its whole call graph screen-routed until cleanup --
    # not by a demonstrated bypass, so the exclusions stand and only the
    # stated reason changes); the generalized bare-`self` census returns 7
    # over the FINAL 140 movers, not the 10 it returned at the moment of the
    # finding when the three `ancestors` methods were still movers (both
    # figures now stated, because only the pair shows the census working);
    # and the `self in <widget>.ancestors` shape has FOUR sites in the
    # 251-candidate cluster, not three -- `_library_media_settlement_tree` is
    # the fourth and is already excluded under class 2, which is exactly how
    # a census that stops at newly-excluded methods undercounts the shape.
    # 4461 -> 4496.
    #
    # 2026-09-07, wave-7 final review: `origin/dev` reconciliation merge (306
    # commits, merge-base 761416317). Re-measured on the MERGED tree with this
    # file's own `_measure`: 4496 -> 4612 (+116), itemised so the number is
    # not an estimate:
    #   +63  the ELEVEN mover bodies dev edited on its side of the range. The
    #        screen keeps its delegator and dev's edit follows the body here
    #        (the wave-5 precedent). Each port is AST- AND text-IDENTICAL to
    #        dev's own `LibraryScreen` version, which is possible only because
    #        all 11 controller bodies were still byte-identical to the
    #        merge-base screen bodies (verified before porting) and because
    #        the shims below expose the same names.
    #   +8   eight new group-(e) keyword-only parameters,
    #   +8   their constructor assignments,
    #   +37  their late-binding properties plus the block's new comment.
    #        The eight are dev's NEW screen methods that the ported bodies
    #        call (`_after_library_media_viewer_sync`,
    #        `_decorate_library_media_reviewed`,
    #        `_library_media_can_rename_speakers`,
    #        `_library_media_list_unselectable`,
    #        `_library_media_selected_backing_id`,
    #        `_library_media_trash_action_disabled_reason`,
    #        `_queue_after_library_media_viewer_recompose`,
    #        `_sync_library_media_surfaces_or_recompose`). They stay
    #        screen-resident; keyword-only arity 83 -> 91.
    # No other body was touched: the 140 movers are otherwise unchanged.
    #
    # 2026-09-07, wave-7 ROUND 2 (dev's 75-commit `fix/media-riders` race):
    # 4612 -> 4630 (+18), itemised:
    #   +7   the TWO mover bodies dev edited
    #        (`_select_library_media_reader_row` +5,
    #        `handle_library_media_review_selected` +2). Both ports verified
    #        TEXT- and AST-identical to dev's own screen version, on the same
    #        precondition as round 1 (both controller bodies were still
    #        byte-identical to dev's pre-edit version before porting).
    #   +6   a NINTH group-(e) binding
    #        (`_restore_library_media_reader_width_on_open`, dev's new screen
    #        method that the ported selection body now calls): 1 signature
    #        parameter, 1 assignment, 4 property lines. Keyword-only arity
    #        91 -> 92.
    #   +5   an IMPORT, not a binding: the ported
    #        `handle_library_media_review_selected` reads
    #        `library_media_int_backing_id` as a BARE MODULE GLOBAL (dev
    #        promoted it out of a method), so it resolves against THIS
    #        module's `__globals__` -- recipe SS3's module-globals-coupling
    #        shape, which no `self.<attr>` census can see. Imported here with
    #        a 4-line comment saying so.
    #
    # 2026-09-08, wave-8 close (BEHAVIOUR FIX, the wave's one deliberate
    # behaviour change): 4630 -> 4669 (+39), and every one of those lines is
    # ONE new binding property plus its docstring -- `_media_state`, this
    # cluster's own state object under the screen's own name, the exact shape
    # `library_notes_controller.py` already carries. No moved body was touched
    # (all 140 movers unchanged, still byte-for-byte) and no moved body spells
    # `self._media_state`: they read the flat `_library_media_<field>`
    # properties from the generated shim loop. The accessor exists for the
    # SHARED `canvas_sync.py` dispatchers, whose media leg assigns through
    # `screen._media_state.selected_media_id` while
    # `handle_library_media_select_all`/`_select_clear` hand them a bare
    # controller `self` -- so before this, every media "Select all"/"Clear"
    # press raised `AttributeError` into the dispatcher's own
    # `except Exception` and silently took the whole-screen recompose.
    # Mutation-verified BOTH ways: removing this property reds
    # `test_media_row_toggle_resolves_the_dotted_state_path[controller]` and
    # only that leg; reverting `canvas_sync.py`'s media branch reds only the
    # `[screen]` leg.
    # 2026-09-09, Library phase C task 3 (region ownership, media): 4669 ->
    # 4670. Exactly one line, and it is the wiring the migration exists to
    # make possible -- `actions=self` at this module's single
    # `LibraryMediaCanvas(...)` construction site, which is what lets the
    # canvas own its sixteen canvas-origin `@on` rows without reaching back
    # through the screen. The screen shrank 63 lines in the same commit.
    # 2026-10-06, perf wave 5 task 12 (media filter debounce): 4768 -> 4769.
    # Exactly one line: the `MEDIA_FILTER_DEBOUNCE_SECONDS` import that the
    # filter handler now arms its timer with (it previously reused
    # SELECTION_SETTLE_SECONDS, a row-selection paint-settle value, as its
    # search debounce). No moved body was touched.
    # 2026-10-19, TASK-34000.24 (owner decision 2026-10-04: a fix over a size
    # ratchet raises the row to the measured value): 4769 -> 4874. origin/dev
    # 4de437a5c5 was ALREADY at 4812 against this row (one of dev's own
    # pre-existing ratchet reds, 43 over); this task added 62 lines: the
    # "Use in Console" link receipt threaded through the Reader build and
    # the unchanged-compare (+10), the receipt's visibility rule
    # `_library_media_visible_link_receipt` (+41), and the per-item clear at
    # the selection entry (+6, with its comment). No code was moved or
    # reflowed to fit. Re-measured after fix round 1: still 4874.
    # 2026-10-20, fix round 2 (item 4): 4874 -> 4898 (+24),
    # `library_media_link_receipt_block` -- why a standing receipt is
    # withheld (other item / registry unavailable / workspace inactive), so
    # the Undo handler can tell an unreadable registry from a moved
    # workspace; the visibility rule now reads it.
    # 2026-10-20, TASK-34000.18 (owner decision 2026-10-04: a fix over a size
    # ratchet raises the row to the measured value): 4898 -> 4933 (+35).
    # origin/dev 4de437a5c5 was ALREADY at 4812 against the old 4769 row
    # (one of dev's own pre-existing ratchet reds); the clarify batch
    # measured 4898 on 32caa91c1a. This task added `_library_media_reader_
    # target_id` -- the one identity every Reader-scoped action reads
    # (+14, docstring included), the trash confirm's `delete_target_title`
    # threaded through the Reader build and the unchanged-compare (+5) and
    # its resolver `_library_media_delete_target_title` (+13), plus the
    # import and three one-line reads. No code was moved or reflowed to fit.
    # 2026-10-20, TASK-34000.18 fix round 1 (same owner decision): 4933 ->
    # 4989 (+56). `_adopt_library_media_highlight` moved onto the controller
    # (+32 with its docstring; the screen keeps a one-line delegator) so
    # `_build_library_media_active_child` routes through it too, and the
    # one predicate `_library_media_reader_holds_highlight` (+22) decides
    # whether the Reader holds the highlight (viewer view AND unfiltered
    # scope), read by the builder input (+2) and the adopter.
    # 2026-10-20, TASK-34000.18 fix round 2 (same owner decision): 4989 ->
    # 5006 (+17). The hold is ORDER-based now: the predicate reads the
    # `highlight_held_by_reader` state field instead of the scope (docstring
    # +4), the row-select seam sets it (+3), and the list canvas's own
    # presentation resolves the list selection itself (+10) rather than the
    # Reader's target.
    # 2026-10-20, TASK-34000.22 (same owner decision; dev was already at
    # 4812 before this batch, Task 1 took it to 5006): 5006 -> 5185 (+179).
    # The two authoring forms' draft seams: the baseline reader, the one
    # dirty predicate every exit reads, the veto toast, the transition-only
    # resync helper and the five ``Changed`` recorders (+~150 with their
    # docstrings), the draft seeding/clearing beside every flag write, and
    # the per-item drop at the reader-row select seam.
    # 2026-10-21, TASK-34000.22 fix round 1 (same owner decision): 5185 ->
    # 5227 (+42): the central guard at the reader-row select seam, the
    # refusal's tab reveal, and the three review-set openers' refusals.
    # 2026-10-21, TASK-34000.22 fix round 2 (same owner decision): 5227 ->
    # 5254 (+27): the viewer opener's refusal, the central guard moved ahead
    # of the select preamble, and ``_reveal_library_media_dirty_form``.
    # 2026-10-21, TASK-34000.22 fix round 3 (same owner decision): 5254 ->
    # 5265 (+11): the reveal flips only from "list" (comment) and the
    # external-detail opener's one-line refusal.
    # 2026-10-22, P1-A final review C-1 (same owner decision): 5265 -> 5281
    # (+16): ``reader_action_target`` takes no view (the Reader's controls
    # act on the loaded item in the list view too), the highlight hold also
    # holds while a form is dirty in any view, and the trash confirm's title
    # derives from the same target id as the Delete press. Exact measurement.
    # 2026-11-06, TASK-38981 review (owner size waiver): 5246 -> 5255 (+9): an
    # item opened from the list holding the narrow stage takes it back.
    # 2026-11-06, TASK-38981 re-review (same waiver): 5255 -> 5260 (+5): every
    # immediate select (``]``/``[`` and the review-set walk too) hands it back.
    # 2026-11-06, TASK-38981 re-review 4 (same waiver): 5260 -> 5275 (+15):
    # the viewer sync lands a pending stage pick once its item has loaded.
    # 2026-11-13, TASK-40293 review r14lf-rev1: the emptied-page landing that
    # replaces the Reader reset's list-entry arm (the file grows 5267 ->
    # 5308): 5275 -> 5308.
    # 2026-11-13, TASK-40293 review r14lf-rev2: the landing drops its retry
    # and checks the route: 5308 -> 5307.
    # 2026-11-13 restack: TASK-40327's in-place Find bar (+6 on its own base)
    # stacked on TASK-40293's landing: 5307 -> 5313 (measured).
    # 2026-11-15, TASK-36952.3.1 (architecture review F2, media body move
    # slice 1 of 8; a sanctioned move, recipe SS1): 5275 -> 6015, the file
    # 5267 -> 6015 (+748): 19 bodies byte-for-byte with their separators and
    # a section comment (+729), 7 callbacks out (-42), 5 shell-helper
    # bindings and the `notify` service in (+34), imports (+15), prose (+12).
    # 2026-11-15, TASK-36952.3.1 rebased onto dev cc6006fcf5 (dev's row 5313,
    # the file 5313): the same +748, measured 6061.
    # 2026-11-15, TASK-36952.3.1 fix round 1: 6015 -> 6021 (+6). The module
    # docstring's binding counts are re-measured (93 pinned names; 16
    # framework services; 29 group-(a) helpers; 37 group-(e) callables).
    # 2026-11-15, rebased onto dev cc6006fcf5: 6061 -> 6067 (the same +6),
    # measured; the binding counts above re-measured unchanged.
    # 2026-11-15, TASK-36952.3.2 (media body move slice 2 of 8, the same
    # sanctioned move): 6021 -> 7138 (+1117): 24 bodies byte-for-byte with
    # their separators and a section comment (+1106), 2 callbacks out (-12),
    # the `_local_source_counts` getter in (+6), imports (+2), prose (+15).
    # 2026-11-15, TASK-36952.3.2 rebased onto 3.1's rebase onto dev
    # cc6006fcf5: 6067 -> 7184 (the same +1117), measured.
    # 2026-11-15, TASK-36952.3.2 fix round 1: 7138 -> 7150 (+12), prose only:
    # module docstring item 3 now describes the widened one-claim-site guard.
    # 2026-11-15, rebased onto 3.1's rebase onto dev cc6006fcf5: 7184 -> 7196
    # (the same +12), measured.
    # 2026-11-15, TASK-36952.3.2 rebase onto 3.1's fix round: 7150 -> 7151 (+1),
    # prose only: the docstring's binding counts re-measured after this slice.
    # 2026-11-15, rebased onto 3.1's rebase onto dev cc6006fcf5: 7196 -> 7197
    # (the same +1), measured; the binding counts re-measured unchanged.
    # 2026-11-15, TASK-36952.3.3 (media body move slice 3 of 8, the same
    # sanctioned move): 7151 -> 7864 (+713): 23 bodies byte-for-byte with
    # their separators and a section comment (+692), 7 callbacks out (-42),
    # the `check_action` service, 2 getters and 4 shell helpers in (+40),
    # imports (+5), prose (+18).
    # 2026-11-16, TASK-36952.3.3 rebased onto 3.2's rebase onto dev
    # cc6006fcf5: 7197 -> 7912 (+715), the same +713 plus dev's 2-line
    # TASK-40293 branch ported into the moved browse sync, measured.
    # 2026-11-15, TASK-36952.3.4 (media body move slice 4 of 8, the same
    # sanctioned move): 7864 -> 8455 (+591): 19 bodies byte-for-byte with
    # their separators and a section comment (+603), 6 callbacks out (-36),
    # imports (+6), prose (+18).
    # 2026-11-16, TASK-36952.3.4 rebased onto 3.3's rebase onto dev
    # cc6006fcf5: 7912 -> 8503 (the same +591), measured.
    # 2026-11-15, TASK-36952.3.5 (media body move slice 5 of 8, the same
    # sanctioned move): 8455 -> 9137 (+682): 17 bodies byte-for-byte with
    # their separators and a section comment (+662), 2 callbacks out (-12),
    # 1 shell helper in (+6), imports (+8), prose (+18).
    # 2026-11-16, TASK-36952.3.5 rebased onto 3.4's rebase onto dev
    # cc6006fcf5: 8503 -> 9185 (the same +682), measured.
    # 2026-11-15, TASK-36952.3.6 (media body move slice 6 of 8, the same
    # sanctioned move): 9137 -> 9971 (+834): 16 bodies byte-for-byte with
    # their separators and a section comment (+814), 8 callbacks out (-48),
    # the `is_attached` service, 2 getters, 1 setter and 2 shell helpers in
    # (+34), imports (+10), prose (+24).
    # 2026-11-17, TASK-36952.3.6 rebased onto 3.5's rebase onto dev
    # 5e3c8b2bd4: 9185 -> 10019 (the same +834), measured.
    # 2026-11-17, TASK-36952.3.7 (media body move slice 7 of 8, the same
    # sanctioned move): 10019 -> 10969 (+950): 23 bodies byte-for-byte but for
    # ruling R2(a)'s four tokens, with their separators and a section comment
    # (+932), 11 callbacks out (-66), 5 shell helpers, 1 getter and 1 setter
    # in (+44), imports (+4), prose (+36).
    # 2026-11-17, TASK-36952.3.8 (media series cleanup slice, ruling R3, the
    # same sanctioned move): 10969 -> 10997 (+28): `_sanitize_media_field`
    # byte-for-byte as a staticmethod with its separator and a section comment
    # (+30), its group-(e) callback out (-15), its two imports (+1), prose
    # (+12).
    # 2026-11-17, TASK-36952.3.8 commit 2 (ruling R4, the typed host): 10997
    # -> 11084 (+87): the `LibraryMediaHost` Protocol in place of the
    # type-checking `LibraryScreen` import (+65); the three named
    # dependencies that replace the direct screen reaches (+18) and the
    # unfiltered total's body reduced to one call (-11); the three Notes
    # getters read off `_notes_state` instead of their own accessors (-6);
    # prose (+21).
    # 2026-11-18, TASK-36952.3.8 fix round 2: 11084 -> 11085 (+1), the module
    # docstring's prune count rewrapped (40 delegators, by commit).
    # 2026-11-22, TASK-41757 (owner ruling 2026-11-22, "the screen implements
    # protocols"): 11085 -> 11136 (+51): the four shell-service protocols
    # `LibraryMediaHost` now extends, with their type-only imports (+125),
    # the host's bases (+1); the 43 callback parameters with their group
    # comment (-44) and their stored callables (-45) out; prose (+14).
    # TASK-41757 fix round 1 (review M4): 11136 -> 11140 (+4), the R4
    # paragraph's present-tense host claim corrected and the forwarding noted.
    # TASK-41757 fix round 2 (review N1): 11140 -> 11141 (+1), the forwarding
    # sentence says "on each access" and names the captured-callback case.
    # 2026-10-27, TASK-34000.40 polish-1b Task 9 (N-33; owner decision --
    # expand limits, don't contort code): the analysis form's Save body moved
    # into ``_save_library_media_analysis_from_form`` so the press and Ctrl+S
    # share it: 5281 -> 5286 (measured with ``_measure``).
    # 2026-10-27, Task 9 fix round 1 (review I-3; same owner decision): the
    # analysis save's in-flight guard -- a second press says "Already
    # saving." and writes nothing; the worker clears the flag in a
    # ``finally`` (``_run_library_media_analysis_form_save``): 5286 -> 5313
    # (measured with ``_measure``).
    # 2026-10-27, Task 9 fix round 2 (review R1 N-6; same owner decision):
    # opening a row, an external detail and Discard each reset the analysis
    # save guard with the form: 5313 -> 5316 (measured with ``_measure``).
    # 2026-10-27, Task 9 fix round 3 (review R2 N2-2; same owner decision):
    # the analysis save guard is the token of the save that holds it, and a
    # worker clears it only while it still holds its own: 5316 -> 5321
    # (measured with ``_measure``).
    # 2026-11-05, rebased onto dev 29592ecc9b: 5246 -> 5286 (polish-1b's
    # own +40; same owner decision: expand limits, don't contort code).
    # 2026-11-06, rebased onto dev 2684e5453f: 5275 -> 5315 (polish-1b's
    # own +40; same owner decision: expand limits, don't contort code).
    # 2026-11-12, rebased onto dev 4b90eb860b: 5315 -> 5307 (dev measures
    # 5267; polish-1b's own +40; same owner decision: expand limits,
    # don't contort code).
    # 2026-11-19, rebased onto dev a6df4d8d48: 11085 -> 11145 (polish-1b's
    # own +40, plus its +20 Task 9 lines in the Media bodies dev's
    # TASK-36952.3 moved here from library_screen.py; same owner decision:
    # expand limits, don't contort code).
    # 2026-11-24, rebased onto dev cf30a398f0: 11141 -> 11201 (dev's
    # TASK-41757 row plus polish-1b's own +60; same owner decision: expand
    # limits, don't contort code).
    # 2026-12-04, TASK-43527 review rounds (the 2026-10-04 ruling: a fix
    # raises the row to the measured value; measured on dev bacc7da38f): a
    # first page that settles with no row, while the list entry is not
    # armed and nothing holds focus, arms the entry again, in the
    # page-result seam that already lives here: 11201 -> 11224 (+23,
    # measured with ``_measure``).
    # 2026-12-04, TASK-43528 on TASK-43527's branch (same ruling): a page's
    # first-row request yields to the user's own input, in that same
    # follow-up (+23 lines), with one host member and its property (+5):
    # 11224 -> 11252 (measured).
    # 2026-12-04, TASK-45086 on TASK-43528's branch (same ruling): the armed
    # list entry's re-request joins a follow-up already queued for the
    # repaint instead of replacing it. The browse sync's one canvas call
    # says so (+5 lines) under a three-line comment: 11252 -> 11260
    # (+8, measured).
    # 2026-12-11, TASK-34000.32 L-07 (owner decision: expand limits, don't
    # contort code): forms name their focus target -- the four form
    # handlers, both Saves and the focus capture/restore name where focus
    # lands, through six new methods beside ``_restore_library_media_focus``
    # (+179 lines, most of them docstrings): 11260 -> 11436 (measured).
    # 2026-12-11, same task and owner decision (coordinator ruling: AC#2
    # amended to name Escape): a clean Escape out of either form lands its
    # opener like Cancel; two docstring lines say so: 11436 -> 11438
    # (measured).
    # 2026-12-11, same task and owner decision, review fix round 1: the
    # post-save focus check is scoped to the saved form's own container
    # (and stands down while a Reader rebuild is in flight), a stale
    # captured target is dropped, both Saves pass the item they wrote, and
    # Escape closes the visible analysis form first: 11438 -> 11477
    # (measured). Re-review: the predicate's docstring says what its
    # container test covers after a tab switch: 11477 -> 11478 (measured).
    # 2026-12-11, TASK-34000.32 L-16 (owner decision: expand limits, don't
    # contort code): the loaded marker reads the Reader's detail -- one new
    # method beside ``_build_library_media_state`` (most of it docstring)
    # and its one keyword there: 11478 -> 11501 (measured).
    # 2026-12-11, TASK-34000.32 L-22 (owner decision: expand limits, don't
    # contort code): the Reader reveals a local original -- the Open
    # original press follows the action the viewer state names and says
    # why when it cannot act, a worker re-checks the file before the
    # reveal, and the detail loader attaches the reveal fact off the event
    # loop (+102); "Open manager" and its navigation import are gone (-24):
    # 11501 -> 11579 (measured).
    # 2026-12-11, same task and owner decision, review fix round 1: the
    # load-time probe is bounded and fails closed, reads the stored source,
    # a web address with control characters is refused with copy, a browser
    # that does not open says so, and a folder-only reveal says so (+57/-10):
    # 11579 -> 11626 (measured).
    # 2026-12-11, same task and owner decision, fix round 2 (N-1): the
    # original-file probe runs on its own daemon thread, and a reopen joins
    # a probe that still hangs (+55/-7): 11626 -> 11674 (measured).
    # 2026-12-11, same task and owner decision, fix round 3 (R2-1): a probe
    # thread that cannot start drops its entry and fails its waiters (+10/-1):
    # 11674 -> 11683 (measured).
    # 2026-12-12, TASK-34000.32 L-19 (ADR-067 amendment 2026-12-11): the
    # cross-page basket retires the per-render reconcile and the "Selection
    # cleared." scope-change body, and Analyze reads the basket instead of
    # the rendered rows (+45/-57): 11683 -> 11671 (measured, lowered).
    # 2026-12-12, same task, review fix round 1 (owner rule: raise by the
    # change's own lines): Delete's warning says refused items left the
    # selection, through a formatter, and three stale docstrings are fixed
    # (+12/-11): 11671 -> 11672 (measured).
    # 2026-12-12, TASK-34000.32 L-19 (owner decision: expand limits, don't
    # contort code): Review, Export and Delete resolve the basket before
    # they act (ADR-067 amendment point 4). One allowlist read, a report-
    # and-drop helper and Review's worker are shared; Delete resolves when
    # it arms and again under the confirm's interlock, so an item trashed
    # elsewhere is never counted, restored by Undo, or taken off the rail
    # twice (+214/-25, most of it docstrings): 11672 -> 11861 (measured).
    # 2026-12-12, same task and owner decision (coordinator ruling: point 4
    # covers every bulk action): the Select-mode Analyze run resolves the
    # basket before its first item, so an item trashed elsewhere is named,
    # not counted as a failure "Retry failed" can never fix (+38/-2):
    # 11861 -> 11897 (measured).
    # 2026-12-12, same task and owner decision, review fix round 1: Analyze
    # leaves select mode only once its read succeeds, the bulk-delete loop
    # drops an item another writer trashed mid-run (``already_trashed``), a
    # read with no item list fails instead of dropping the basket, and
    # Review's failure copy matches the others (+46/-17): 11897 -> 11926
    # (measured).
    # 2026-12-12, same task and owner decision, fix round 2 (owner: ADR-067
    # point 4's "reported per item" binds): every bulk report names its
    # items -- a title lookup (page rows, then one read through Trash), an
    # async drop helper with literal toasts, and the refusal's names
    # (+74/-11): 11926 -> 11989 (measured).
    # 2026-12-12, same task and owner decision, re-review N-1/N-2: Analyze
    # runs only the ids still selected after its reads (a Done retires it),
    # and Delete's arm re-checks after its title read (+15/-1): 11989 ->
    # 12003 (measured).
    # 2026-12-12, TASK-34000.32 L-19 (owner decision: expand limits, don't
    # contort code): Keywords… -- its opener and chooser handlers, the
    # one-keyword dialog, the validation, and the per-item worker that
    # resolves the basket first, names refused items and hands focus back
    # (+282): 12003 -> 12285 (measured).
    # 2026-12-12, TASK-34000.32 L-19 review fix round 1 (same owner
    # decision): the receipt counts only items the keyword changed, the
    # write parks focus on nothing and lands it after, arming Delete closes
    # the chooser (+46/-9): 12285 -> 12322 (measured).
    # 2026-12-13, same task, re-review nit (same owner decision): the
    # focus-parking comment names exactly which keys are safe (+2):
    # 12322 -> 12324 (measured).
    # 2026-12-13, same task, final whole-branch review fix round (same owner
    # decision): a bulk write carries the Reader's open, untouched forms
    # onto the new saved values (I-1), the write's end leaves focus a user
    # moved (M-4), the reveal runs on its own daemon thread (M-1), and the
    # analysis Save reprojects its row after returning the form's focus
    # (+81/-10): 12324 -> 12395 (measured).
    # 2026-12-13, same task, final re-review fix round 2 (same owner
    # decision): a failed re-read carries nothing and closes a wholly
    # untouched form (NI-1), a field is untouched only while its mounted
    # widget is too (N-1), and the reveal thread's notice is guarded (NI-2)
    # (+57/-18): 12395 -> 12434 (measured).
    # 2026-12-13, same task, final re-review 2 fix round 3 (same owner
    # decision; coordinator ruling, option A): the Reader's open metadata
    # form on a basket item is read-only while a Keywords… write runs
    # (+18): 12434 -> 12452 (measured).
    # 2026-12-14, PR #4187 review fixes (same owner decision): direct app
    # lookups (UI census), recompose-safe Keywords… edit lock with on_failure
    # rollback, stale select-mode checks, reveal thread dedup, Cancel sync
    # order (+30): 12452 -> 12482 (measured).
    # 2026-12-14, TASK-34000.35 L-31 (owner decision 2026-10-04: expand
    # limits, don't contort code): ctrl+f opens the Conversations Find bar
    # (PR #4026's LIB-08 routing): its five-line branch plus one docstring
    # line (+6): 12482 -> 12488 on dev 5de0c86294 (measured).
    # 2026-12-13, TASK-34000.36 L-34 (owner decision: expand limits, don't
    # contort code): Read later names where the item went; the one
    # read-later counter (``_library_read_later_count``) the confirmation
    # and the Sets picker both read: 11260 -> 11301 (+41, measured).
    # 2026-12-20, rebased onto dev 25b29cdea8 (owner rule: raise by the
    # change's own lines, exact): the file grows 11257 -> 11301 on its old
    # base and 12488 -> 12532 on dev (+44 both times; the row above was 3
    # over its old file): 12532 (measured).
    # 2026-12-31, TASK-50412 (owner rule: raise by the change's own lines): +30, the
    # user's focus move wins over Media Trash's own: 12532 -> 12562 (measured).
    "tldw_chatbook/UI/Library_Modules/library_media_controller.py": 12562,
    # 2026-09-08, wave-8 task 2 (notes controller PR, notes series 2/N):
    # born governed. 185 moved methods carrying 3,934 source lines of body,
    # plus the module docstring, imports, the constructor's 93 keyword-only
    # parameters (the state accessor plus 92 named dependencies), the 102
    # binding properties and the generated state-shim loop.
    # (Erratum, review round: this comment shipped as "the 93-dependency
    # constructor, the 103 binding properties". 92 is the dependency count
    # and 102 the property count -- both measured off the class body; the
    # fix round that removed one dependency and one property corrected the
    # wiring-test pin and this row's number, but not this sentence.)
    #
    # 2026-09-08, wave-8 task 3 (notes cleanup, notes series 3/3): 5254 ->
    # 5276 (+22), and every one of those lines is ONE new binding property
    # plus its docstring -- `_notes_state`, this cluster's own state object
    # under the screen's own name. No moved body was touched (a cleanup PR
    # prunes the SCREEN's delegators, never the controller's methods), and no
    # moved body spells `self._notes_state` either: they all read the flat
    # `_library_notes_<field>` properties from the generated shim loop, which
    # is what keeps them byte-for-byte. The accessor exists for the SHARED
    # `canvas_sync.py` dispatchers, which 26 of this cluster's methods hand a
    # bare `self`, so their dotted spellings have to resolve on EITHER
    # receiver. Mutation-verified: removing it reds
    # `test_notes_row_toggle_resolves_the_dotted_state_path[controller]` and
    # leaves the `[screen]` leg green.
    #
    # 2026-09-08, task-32052 AC#1 (critique-8 keyboard branch, PR #2533):
    # 5276 -> 5283 (+7), a BEHAVIOUR FIX, not a move. The surface-mismatch
    # guard at the top of `_restore_library_notes_after_targeted_sync` (5
    # lines of comment + 2 of code) landed on the SCREEN's copy of that
    # method before wave-8 moved the body here; the merge re-applied it at
    # the body's new home, which is the only place it can run. Pinned by
    # `Tests/UI/test_library_crit8_keyboard.py::
    # test_ctrl_n_into_new_note_also_focuses_blank_note` -- reverting the
    # guard reds it (focus lands on a notes-tree row, not Blank note).
    #
    # 2026-09-09, task-32129 (Obsidian mode for Import once): 5284 -> 5300
    # (+16), a BEHAVIOUR ADD, not a move -- one new `@on` handler
    # (`handle_library_note_import_obsidian_mode`) that re-runs the read-only
    # check when the review's Obsidian-vault toggle changes. The row was
    # already 1 line under the file when this branch started (5284 measured
    # against a 5283 pin), so this re-pin also corrects that drift. Pinned by
    # `Tests/UI/test_library_note_import_flow.py::
    # test_obsidian_review_defaults_on_shows_skips_and_never_touches_the_vault`
    # -- without the handler the toggle press never re-checks and the test reds
    # on "Turning Obsidian vault off never re-ran the check."
    #
    # 2026-10-03, TASK-34000.2: 6366 -> 6311 (-55), a MOVE. The note
    # location loader's body and its file-written label moved into
    # `library_notes_sync_attention.py` (which now also answers whether the
    # note's sync folder is held for attention); the controller keeps a
    # three-line delegator and one scheduling call.
    #
    # 2026-10-08, TASK-34000.13: 6311 -> 6337 (+26), owner decision
    # (2026-10-04 ruling: a fix over a size ratchet raises the row to the
    # measured value; never move or reflow code to make it fit). The
    # delete prompt is now revealed after the refresh:
    # `handle_library_note_delete` schedules
    # `_reveal_library_note_delete_prompt` (scroll the whole prompt into
    # Info, focus Cancel in place) via `call_after_refresh`.
    #
    # 2026-10-09, TASK-34000.8: 6337 -> 6338 (+1), owner decision (same
    # ruling). Not this task's code: the TASK-34000.13 review commit
    # (8a8970dd2e, "blank line before _reveal_library_note_delete_prompt")
    # added one line after the 6337 pin was measured, so the row was red on
    # the base. Re-set to the exact measurement.
    #
    # 2026-10-09, TASK-34000.25: 6338 -> 6383 (+45), owner decision (same
    # 2026-10-04 ruling: a fix over a size ratchet raises the row to the
    # measured value; never move or reflow code to make it fit). This task's
    # code: the Media Reader's Note action creates its note through the one
    # create seam (`_start_library_note_from_media_source`, beside
    # `_start_library_blank_note`) and the caret lands where the latest
    # create asked (`_focus_library_note_caret_for_create`, read by both the
    # create projection and the editor-ready hook). Re-set to the exact
    # measurement.
    #
    # 2026-10-09, PR #3055 review (Minor 4): 6383 -> 6386 (+3), owner
    # decision (same 2026-10-04 ruling). Three blank lines between
    # consecutive method definitions (`_focus_library_note_caret_for_create`,
    # `_start_library_note_from_media_source`, `_focus_library_note_control`)
    # that the adapt batch left out. Re-set to the exact measurement.
    #
    # 2026-10-21, TASK-34000.9: 6386 -> 6389 (+3), owner decision (same
    # 2026-10-04 ruling). ``_library_note_presentation_state`` carries the
    # new ``autosave_scheduled`` flag (one kwarg line) read through a lazy
    # import of the autosave policy module (one line plus its blank); the
    # predicate itself is in ``library_note_autosave.py``. Re-set to the
    # exact measurement.
    #
    # 2026-10-21, TASK-34000.10: 6389 -> 6397 (+8), owner decision (same
    # 2026-10-04 ruling). ``_library_note_presentation_state`` carries the
    # vetoed field and its reason (``validation_field`` /
    # ``validation_message``: one ``vetoed`` line, two kwargs, a three-line
    # comment), and the two explicit veto presenters (Save, conflict
    # Overwrite) each record the field in one line; the focus-independent
    # guard itself is in ``library_note_autosave.py``, the tidy in
    # ``Library/library_note_field_tidy.py``. Re-set to the exact measurement.
    # Fix round 1 (2026-10-22): 6397 -> 6425 (+28), same ruling; fix round 2:
    # 6425 -> 6428 (+3), the mark checked before "Saving…" (three comment
    # lines; the check itself moved). The mark
    # clears only when the vetoed field itself changes (M-5): one
    # ``clear_vetoed_field`` line in each of the four field handlers, one in
    # ``_begin_library_note_load`` and one in ``_reset_library_note_editor_
    # state`` (M-6); the two explicit veto presenters pass the veto's message
    # (two lines each); ``safe_next_action`` is suppressed while a veto
    # stands (M-4: one kwarg, three comment lines); the presentation comment
    # on the ungated mark grew by two lines; the status line keeps the veto
    # reason while a mark stands and a conflict or a landed save clears it
    # (nine lines). Exact measurement.
    # 2026-10-22, P1-A final review I-1 (same owner decision): 6428 -> 6473
    # (+45): ``_library_notes_defer_focus_to_app_focus`` -- while the
    # terminal is blurred a focus-identity restore focuses nothing and
    # re-points Textual's ``_last_focused_on_app_blur`` at the live instance
    # of the user's field, so AppFocus lands there (docstring included), plus
    # the two-line call at the restore's ``set_focus``. Exact measurement.
    # 2026-10-22, TASK-34000.10 final-review re-review (owner decision, same
    # rule): 6473 -> 6484 -- the blurred-terminal restore leaves another
    # screen's or a modal's own focus slot alone.
    # 2026-10-24, TASK-34000 P1-B rebased onto dev with P1-C (owner decision,
    # "expand the limits, don't modify other code to make it fit"): the batch's
    # .17/.14/.12/.11/.71 controller work (Add-from-files reset, root-load
    # belt, link picker insert/follow, lazy-start settle) measured on the
    # rebased tree: 6484 -> 7200.
    # 2026-10-24, TASK-34000.28 (polish-1a task 2; same owner decision): the
    # folder-row Right/Left helper ``_library_notes_folder_row_arrow`` (one
    # method, docstring included), the Sort chooser's two focus hand-offs
    # (``then=`` pair, Skills shape), its strip-focus forwarding property and
    # the ``sort``/``sort-choice:`` role targets (a vanished choice resolves
    # to its opener): 7200 -> 7298 (measured).
    # 2026-10-25, TASK-34000.28 fix round 1 (same owner decision): the
    # expand/collapse step split out of the folder-row press handler
    # (``_toggle_library_notes_folder``) so Right/Left toggle without
    # selecting the folder: 7298 -> 7312 (measured).
    # 2026-10-25, TASK-34000.28 (polish-1a task 3; same owner decision): the
    # shared slice helper ``_ensure_library_notes_folder_slices`` (the toggle's
    # loop, now also the locator's) and the folder pickers' all-folders loader
    # ``_page_library_notes_folder_targets`` replacing the loaded-branches
    # ``_library_notes_folder_target_options``: 7312 -> 7339 (measured).
    # 2026-10-26, TASK-34000.28 (polish-1a task 4 and its fix round 1; same
    # owner decision): the folder-conflict notice's Refresh handler
    # (``handle_library_notes_notice_refresh``) and its focus role's
    # selector, and a successful delete Undo withdrawing that notice and its
    # Refresh offer, which used to outlive it until restart: 7339 -> 7362
    # (measured).
    # 2026-10-26, TASK-34000.28 (polish-1a task 5; same owner decision): the
    # one-hop way back after a followed link -- ``link_origin`` set by the
    # backlink and note-link opens and cleared by every other open in
    # ``_begin_library_note_load``, their shared flush-then-open tail
    # ``_open_library_note_from_link``, the ``‹ <title>`` handler
    # ``handle_library_note_link_back`` and its focus role's selector:
    # 7362 -> 7393 (measured). Fix round 1 (same decision): an editor exit
    # clears ``link_origin`` too (I-1): 7393 -> 7394 (measured).
    # 2026-10-31 PR3259: exact integration size under the user backlog size-limit waiver.
    # 2026-11-10, TASK-39130: the Select all and Clear focus roles' selectors
    # (the pair in ``_library_notes_semantic_role``): 7423 -> 7425.
    # 2026-11-13, TASK-40295: a resolved conflict hands focus to the note
    # body: 7425 -> 7427.
    # 2026-11-13, TASK-40299: a scroll restore that clamped on an unlaid-out
    # owner reruns on its layout (``_retry_library_notes_scroll_on_layout``):
    # 7425 -> 7440 (measured).
    # 2026-11-13 restack: both changes stacked, measured.
    # 2026-11-15, TASK-41128 (owner decision): leaving Create and Add from
    # files lands on the Notes page's entry focus: 7442 -> 7454 (measured).
    # 2026-11-16, same task (coordinator rulings): one landing helper for
    # every exit, New with no notes, Manage sync folders too: 7454 -> 7457.
    # 2026-11-17, TASK-41129 review r15lf-rev1: the targeted-sync focus
    # restore stands down while the list entry channel is armed: -> 7463.
    # 2026-11-17, TASK-41129 follow-up: the landing helper only arms the
    # entry with New as its empty target: 7463 -> 7459.
    # 2026-11-17, TASK-41129 review r15lf-rev3: the targeted-sync restore
    # names its landing for the entry's descendant rule: 7459 -> 7462.
    # 2026-11-18, TASK-41600/41601/41504: the targeted-sync restore keeps the
    # control the user last clicked or Tabbed to, and stands down in Folder
    # files; Folder files lands its search box or Change…/Choose folder…,
    # after its first layout sync reads the workspace's real width; View
    # imported notes lands like Import once's exits: 7462 -> 7492 (measured).
    # owner decision 2026-10-04 (expand limits): TASK-34100.16.1 +9 -- the
    # note:// link-follow read retires its worker connection. Rebased onto
    # dev 2026-11-19: 7492 -> 7501 (measured, wc -l).
    # 2026-10-26, TASK-34000.29 (polish-1b Task 6; owner decision "expand
    # limits, don't contort code"): ``_cancel_library_notes_operation``, the
    # operation's ``origin_control`` and the synchronous focus return after a
    # finish or cancel, the ``use-in-console`` focus role, and the one
    # per-note fact reset (``_reset_library_note_facts`` /
    # ``_start_library_note_fact_loads``) the open and create paths share:
    # 7394 -> 7470 (measured). Fix round 1 (same decision; review R0 M-3): the
    # deferred focus return is one programmatic, region-checked retry, and
    # the presentation state names the transfer's origin control:
    # 7470 -> 7478 (measured).
    # 2026-10-26, TASK-34000.29 (polish-1b Task 7, N-14; same owner
    # decision): select mode's Space action, the Actions… chooser and its
    # Escape, the bulk Move and bulk keyword seams with their receipts and
    # the one shared finish (``_finish_library_notes_bulk``), the open note's
    # reload after a keyword change, the chooser's focus roles, the
    # synchronous focus hand-offs and the in-place tree refresh
    # (``_refresh_library_notes_tree_in_place``): 7478 -> 8008 (measured).
    # 2026-10-27, Task 7 fix round 1 (review R0 M-1, M-8; same decision): the
    # owed visit reload (``_tree_reload_owed``, ``_release_library_notes_
    # mutation``, ``_run_owed_library_notes_tree_reload``) and the empty
    # keyword toast: 8008 -> 8044 (measured).
    # 2026-10-27, TASK-34000.29 (polish-1b Task 8, part 8a, N-29; same owner
    # decision): Recently deleted pages -- the page read with its read-side
    # clamp (``_load_library_notes_trash(page=)``, ``_read_library_notes_
    # trash_page``), the Previous/Next handlers queued behind a running
    # Restore (``_trash_reload_owed``), the Trash focus roles and their
    # resolution (``_library_notes_trash_focus_target``) and the owed landing
    # (``_trash_focus_role``): 8044 -> 8271 (measured).
    # 2026-10-27, Task 8 fix round 1 (review R0 m-1, m-3, m-6, m-7; same
    # decision): the Trash list as a scroll owner, a failed page read keeping
    # the painted page, page 1's loading state on a reopen, the owed landing's
    # lifetime comment: 8271 -> 8305 (measured).
    # 2026-10-27, Task 8 fix round 2 (review R1 N-1, N-2; same decision): a
    # page change replays no old offset (the Trash scroll owner matches the
    # page it shows), a failed read marks the snapshot and the Retry handler
    # re-runs it: 8305 -> 8358 (measured).
    # 2026-10-27, Task 8 fix round 3 (review R2-1..R2-3; same decision): a
    # failed read lands focus on Retry, a landed control is scrolled in after
    # the deferred offset re-applies (``_keep_landed_trash_control_in_view``),
    # a reopen clears the old failure: 8358 -> 8393 (measured).
    # 2026-10-27, Task 8 fix round 4 (review R3-1, ruling T8-j; same
    # decision): while a page change's landing settles, the Trash scroll
    # owner records no offset (``_trash_landing_settling``), so a sync on
    # either side of the keep-in-view cannot hide the landed control:
    # 8393 -> 8421 (measured).
    # 2026-10-27, TASK-34000.40 polish-1b Task 9 (N-33; same owner decision
    # -- expand limits, don't contort code): the Save press's body as
    # ``_begin_library_note_explicit_save``, which Ctrl+S runs too:
    # 8421 -> 8425 (measured).
    # 2026-10-27, Task 9 fix round 1 (ruling T9-g; same owner decision): a
    # clean note's commit answers "Saved — no changes." on the status line
    # for the key and the button alike: 8425 -> 8432 (measured).
    # 2026-10-27, Task 9 fix round 2 (review R1 N-3; same decision): only an
    # explicit Save is answered "Saved — no changes." -- the outcome learns
    # who asked: 8432 -> 8441 (measured).
    # 2026-10-29, TASK-34000.40 Task 10 (N-34; owner decision "expand limits,
    # don't contort code"): Escape leaves a running import instead of
    # cancelling it (a running check still cancels, ruling T10-c), and the
    # lasting-sync snapshot is handed to the canvas with its back control
    # named for the route in ("‹ Sync folders"): 8441 -> 8462 (measured).
    # Same day, same decision: that hand-off is class-forwarded, because the
    # canvas-kwargs tests run the method on a fake: 8462 -> 8467 (measured).
    # 2026-10-29, Task 10 fix round 1 (review R0 I-1/M-7; same decision):
    # one "back to Sync folders" decision read by Escape, the back control,
    # the label and the footer, a shared roots return that lands focus, and a
    # running-import re-entry focused on its progress: 8467 -> 8505 (measured).
    # 2026-10-29, TASK-34000.29 Task 8b (N-29, Delete forever; owner ruling
    # "yes with confimration", owner decision "expand limits, don't contort
    # code"): the Delete forever handler and its ConfirmationDialog, the
    # confirm and cancel answers (focus owed back to the row), the purge
    # worker through ``NotesScopeService.purge_note`` with its refusals, its
    # notice and its page re-read after the interlock's release, and the
    # parked R4-1/R4-2 settling rules (every list landing raises the marker,
    # a landing for another role drops it, keep-in-view waits out a pruning
    # sync's framework focus): 8505 -> 8739 (measured).
    # 2026-10-29, TASK-34000.29 Task 8b fix round 1 (review R0; same owner
    # decision): Delete forever's busy reason painted on the Trash and
    # cleared at the interlock's release (m-5), one confirm at a time with a
    # stale-confirm recovery (m-8), the destructive confirm's class (m-4),
    # the page read's "what stays elsewhere" facts for the confirm (m-9), and
    # a roleless read dropping a replaced landing's marker (R4 residual):
    # 8739 -> 8845 (measured).
    # 2026-10-29, TASK-34000.29 polish-1b final review I-2/I-3/m-3 (same owner
    # decision): the Trash's reads (opener, Previous/Next, Retry) wait behind
    # the writer interlock alone (``_library_notes_writer_held``), never an
    # import's fence; the ONE release body (every site, the bulk workers'
    # ``finally`` and the import's settle path through it) runs the owed
    # Trash read and clears the busy reason; leaving the Trash drops a queued
    # read: 8845 -> 8893 (measured).
    # 2026-10-29, final review T6 m2 (same owner decision): the origin focus
    # return's docstring names it a backstop while the origin stays enabled:
    # 8893 -> 8896 (measured).
    # 2026-10-29, polish-1b finishing pass (same owner decision): the live I-2
    # check found ``x`` under an import losing its row to the first one when
    # the release cleared the busy reason (a sync captured the pane grip);
    # the fenced ``x`` owes its row, as the confirm's Cancel does:
    # 8896 -> 8905 (measured).
    # 2026-10-30, polish-1b re-review NB-1, residual R-2 (same owner decision):
    # a Restore under an import paints the busy reason ``x`` paints and owes
    # its row, through the one busy helper both now share (it takes the
    # pressed button): 8905 -> 8917 (measured).
    # 2026-10-30, residual R-3 (same owner decision): that helper names the
    # action pressed last -- "Restore waits…" for a Restore, "Delete forever
    # waits…" otherwise: 8917 -> 8923 (measured).
    # 2026-11-05, rebased onto dev 29592ecc9b: 7423 -> 8952 (polish-1b's
    # own +1529; same owner decision: expand limits, don't contort code).
    # 2026-11-05, PR #3423 review fixes (same owner decision: expand limits,
    # don't contort code): the purge and its kept-file read resolve lasting
    # sync with _prepare_runtime (I-1), the bulk keyword worker goes through
    # the scope service (I-2), the transfer focus return yields to the
    # user's move (m-3), and twelve app lookups become attribute reads
    # (m-1): 8952 -> 9037 (measured).
    # 2026-11-06, rebased onto dev 2684e5453f: 7423 -> 9037 (polish-1b's
    # own +1614; same owner decision: expand limits, don't contort code).
    # 2026-11-06, PR #3423 re-review N-1/N-2/N-3 (same owner decision:
    # expand limits, don't contort code): the bulk keyword worker commits
    # each note in its own transaction and its receipt names a refusal's
    # reason (``_bulk_keyword_refusal_reason`` and its copy):
    # 9037 -> 9093 (measured).
    # 2026-11-06, TASK-34000.116 (the rest of N-1; same owner decision:
    # expand limits, don't contort code): the bulk keyword worker resolves
    # the Sync v2 profile once, before its per-note transactions:
    # 9093 -> 9115 (measured).
    # 2026-11-12, rebased onto dev 4b90eb860b: 7425 -> 9117 (polish-1b's
    # own +1692; same owner decision: expand limits, don't contort code).
    # 2026-11-19, rebased onto dev a6df4d8d48: 7492 -> 9183 (polish-1b's
    # own +1691; same owner decision: expand limits, don't contort code).
    # 2026-11-22, UI Fast Lane 30 red (same owner decision: expand limits,
    # don't contort code): the import publish re-derives the footer, so a
    # running check says "esc cancel" wherever focus is: 9183 -> 9186
    # (measured).
    # 2026-11-24, rebased onto dev 9fa2bf1b1d: 9186 -> 9195 (dev measures
    # 7501 after TASK-34100.16.1's +9; polish-1b's own +1694; same owner
    # decision: expand limits, don't contort code).
    # 2026-11-24, PR #3423 rebase 21 load flake (same owner decision: expand
    # limits, don't contort code): a Trash landing's keep-in-view waits for
    # the screen's next layout pass (``_recheck_landed_trash_control_after_
    # layout``) while a Notes sync is queued, its control has no layout yet
    # or focus is parked, instead of settling before any layout:
    # 9195 -> 9258 (measured).
    # 2026-11-24, that fix's review round 1 (same owner decision: expand
    # limits, don't contort code): a check with no control to resolve waits
    # on the canvas in Trash mode (``_library_notes_trash_canvas``, M-1), and
    # the wait on a queued sync has its own cap, ``_TRASH_LANDING_RESYNC_
    # WAITS`` (M-2): 9258 -> 9316 (measured).
    # 2026-12-03, TASK-34000.30 follow-up (a) (owner decision: expand limits,
    # don't contort code): no Notes status region while Folder files owns the
    # canvas: 9316 -> 9321 (measured).
    # 2026-12-03, TASK-34000.30 follow-up (b) (owner decision: expand limits,
    # don't contort code): an owed tree reload is kept across a Folder files
    # visit and paid on the return, which also re-applies a running
    # transfer's state (``_settle_library_database_notes_return``):
    # 9321 -> 9354 (measured).
    # 2026-12-03, TASK-34000.30 follow-up (b) review Minor 1 (same owner
    # decision): the return re-applies only a transfer whose region is back
    # on screen: 9354 -> 9360 (measured).
    # 2026-12-03, TASK-34000.30 N-19 (owner decision: expand limits, don't
    # contort code): the Receipts Retry handler and its focus role:
    # 9360 -> 9368 (measured).
    # 2026-12-03, TASK-34000.30 N-19 fix round 1 (same owner decision): the
    # list re-reads Receipts after ‹ Sync folders from a review:
    # 9368 -> 9372 (measured).
    # 2026-12-03, TASK-34000.30 N-27 (owner decision: expand limits, don't
    # contort code): "View N imported notes" reveals the receipt's first
    # imported note (``_reveal_imported_note``): 9372 -> 9440 (measured).
    # 2026-12-03, TASK-34000.30 N-27 fix round 1 (same owner decision): the
    # reveal's focus hand-off only real input withdraws (review I-1), landed
    # through the locator's own fenced tail (M-1): 9440 -> 9467 (measured).
    # 2026-12-03, TASK-34000.30 N-37 (owner approval 2026-12-03, scope A;
    # owner decision: expand limits, don't contort code): the unlinked Folder
    # files empty state and rail budget -- the Files arrival focus, the
    # unlinked resolve and ``_library_file_notes_layout_previous``:
    # 9467 -> 9500 (measured).
    # 2026-12-10, TASK-34000.30 final review I-1 (same owner decision): the
    # first linked Folder files resolve lands the arrival focus again
    # (``_reland_library_file_notes_arrival_focus``): 9500 -> 9546 (measured).
    # 2026-12-10, TASK-34000.30 rebase onto dev 9fc2b5ae5b: dev's own +1 line
    # here (#3849, 9315 -> 9316 under dev's row) plus this branch's growth:
    # 9546 -> 9547 (measured).
    # 2026-12-13, PR #4140 rebase onto dev 823e885c35 (owner rule: expand limits,
    # exact measurement): 9,547 -> 9,831 (post-sync Notes receipt refresh and
    # enrolled Trash purge flow + typed app lookups).
    "tldw_chatbook/UI/Library_Modules/library_notes_controller.py": 9831,
    # See the dev-side-controller note above the character-repair row. Dev
    # landed this file at 195 lines; the +3 is this merge's own port -- the
    # `apply_navigation_context` gate read the flat `_library_prompts_
    # mutation_in_flight` attribute the wave-6 prompts cleanup deleted, and
    # was retargeted to `_prompts_state.mutation_in_flight` with a one-line
    # comment naming the retarget (3 comment lines, the gate line itself
    # replaced in place).
    # 2026-11-19, TASK-41715 (review r17ls-rev1): `present_pending_repair`
    # reads `is_attached` on its own line before `app.screen`: 202 -> 203.
    # 2026-11-22, review r11s Probe B (owner decision: expand limits, don't
    # contort code): `land_entry_focus_after_resume` lands a Library that
    # resumed with nothing focused on its route's own entry, never the nav
    # bar: 203 -> 256 (measured).
    # 2026-11-22, review r11n (same owner decision: expand limits, don't
    # contort code): Folder files' own landing, a re-check after the
    # list-entry window, and each route's entry control in the last resort:
    # 256 -> 323 (measured).
    # 2026-11-22, review r11n2 (same owner decision: expand limits, don't
    # contort code): the last resort lands the route's own rail row (an open
    # prompt's or note's name field instead), Collections' and Artifacts'
    # entries, the marked Folder files landing, the named re-check margin:
    # 323 -> 370 (measured).
    # 2026-11-22, r11n4 load flake (same owner decision: expand limits, don't
    # contort code): the last resort takes focus back from a pane grip that
    # Textual's reset parked it on: 370 -> 379 (measured).
    # 2026-11-22, review r11n4 N4-1 (same owner decision: expand limits, don't
    # contort code): the re-check carries the row it was armed for: 379 -> 382
    # (measured).
    "tldw_chatbook/UI/Library_Modules/library_navigation_controller.py": 382,
    "tldw_chatbook/UI/Library_Modules/library_media_trash_browse_controller.py": 319,
    # 2026-09-09, task-32129 (Obsidian mode for Import once): 587 -> 602
    # (+15), a BEHAVIOUR ADD -- `set_obsidian_mode` (6 lines) plus the
    # vault-detection flag and the two `obsidian_mode` arguments threaded
    # through `_plan_selection`/`check`.
    # 2026-12-11, TASK-21533: app-scoped attempt/visit coordination, retained
    # review and interruption transitions; native work is in the recovery
    # helper and old replacement-diff controls were removed. 793 -> 1057.
    "tldw_chatbook/UI/Library_Modules/library_note_import_controller.py": 1057,
    # 2026-09-11, task-32243 (refused Check names its reason): 2023 -> 2024
    # (+1), and that one line is the `check_failure_line` import. The refusal
    # copy table and its two helpers live in
    # `Library/library_notes_lasting_sync_state.py` with the rest of this
    # screen's presentation state; both fallback strings moved into the helper
    # (keyed on `root_id == ""` => setup), so each of the two Check paths
    # spends exactly one line on it. This row was briefly pinned at 2128 with
    # the table in the controller; that was rejected in review and reverted.
    #
    # 2026-10-03, TASK-32633 slice (N-03): 2380 -> 2366 (-14), a MOVE. The
    # root-status copy table moved to `Library/library_notes_lasting_sync_
    # state.py` as `ROOT_STATUS_LABELS`, next to the refusal table above, and
    # the healthy label is now dated there (`root_status_label`); the
    # controller spends one line on the call it used to spend three on.
    #
    # 2026-10-08, TASK-34000.50, owner decision ("expand the limits, don't
    # modify other code to make it fit", 2026-10-04): 2366 -> 2375 (+9). The
    # third per-root label overlay (a healthy root nothing watches reads
    # "Sync stopped") sits inline beside the other two in `_project_root`.
    #
    # 2026-10-09, TASK-32451, owner decision ("expand the limits, don't
    # modify other code to make it fit", 2026-10-04): 2375 -> 2378 (+3). The
    # row title is the runtime's `display_name` (the folder's name) instead
    # of a placeholder literal; three comment lines name the source.
    # 2026-10-20, TASK-32451 rebase onto dev 250159834c, same owner decision:
    # 2378 -> 2397. Dev itself already measures 2394 against its own 2375
    # row (a pre-existing dev red); this branch adds the same +3 above.
    #
    # 2026-10-24, TASK-34000.16 fix round 1 (I-2), owner decision ("expand
    # the limits, don't modify other code to make it fit", 2026-10-04):
    # 2397 -> 2415 (+18). A migrated candidate whose file the walk could not
    # read holds Activate: `_review_projection` hands the review's `source`
    # to the builder (+1), the migration check's status line names the
    # skipped files (+4), and `activate_root` refuses before asking the
    # runtime (+10 with its comment); the import is one line.
    # 2026-10-24, TASK-34000 P1-B rebased onto dev with P1-C (same owner
    # decision): P1-B's .17 begin_add_from_files / release-on-exit and .71
    # availability re-derive on top of P1-C's .16 activation hold, measured
    # on the rebased tree: 2415 -> 2461.
    # 2026-10-29, TASK-34000.40 Task 10 (N-34, AC#6; owner decision "expand
    # limits, don't contort code"): staged review choices survive leaving the
    # review -- forgotten per root by an apply, a stale review or a root
    # control, bounded to three observations -- and the status line is
    # derived from the staged count: 2461 -> 2524 (measured).
    # 2026-10-29, Task 10 fix round 1 (review R0 M-2/M-3; same decision): the
    # inert root action keeps staged choices, and one status-line derivation
    # puts a held Activate's reason ahead of them: 2524 -> 2548 (measured).
    # 2026-11-05, rebased onto dev 29592ecc9b: 2468 -> 2555 (polish-1b's
    # own +87; same owner decision: expand limits, don't contort code).
    # 2026-11-06, rebased onto dev 2684e5453f: 2468 -> 2555 (polish-1b's
    # own +87; same owner decision: expand limits, don't contort code).
    # 2026-11-12, rebased onto dev 4b90eb860b: 2555 -> 2554 (dev measures
    # 2467; polish-1b's own +87; same owner decision: expand limits,
    # don't contort code).
    # 2026-12-03, TASK-34000.30 N-19 (owner decision: expand limits, don't
    # contort code): Receipts read every root and count the histories that
    # could not be read; the chooser keeps both facts: 2554 -> 2563 (measured).
    # 2026-12-03, TASK-34000.30 N-19 fix round 1 (same owner decision): a
    # receipt is projected inside its folder's guard with its path shortened
    # to fit, only the newest read publishes, and every arrival at the list
    # marks Receipts unread: 2563 -> 2597 (measured).
    # 2026-12-03, TASK-34000.30 N-35 (owner decision: expand limits, don't
    # contort code): a setup activation marks its review activated so the
    # receipt reaches Resolution history: 2597 -> 2604 (measured).
    # 2026-12-03, TASK-34000.30 N-35 fix round 1 (same owner decision): a
    # failed Apply names the stale review's own Check again, and a
    # re-projected review keeps its activated flag: 2604 -> 2627 (measured).
    # 2026-12-07, TASK-41605 (PR #3610 rebased onto dev): 2627 -> 2641 (+14 for lazy runtime imports).
    # 2026-12-31, wave 7 review: a step that raises leaves its page and reads the
    # history again, and a setup whose review could not be shown lets go of its
    # folder (PR #4669 took 7 lines out): 2641 -> 2653 (measured).
    "tldw_chatbook/UI/Library_Modules/library_notes_sync_controller.py": 2653,
    "tldw_chatbook/UI/Library_Modules/library_prompt_browse_controller.py": 281,
    # 2026-09-05, wave-6 task 2 (prompts controller PR, series 2/3): born
    # governed the moment this file existed (task-31203 AC#4's glob-based
    # discovery, recipe §17) -- 139 moved methods (byte-for-byte; the
    # largest single move of this program, past skills' own 86) plus the
    # constructor/property scaffolding the canon requires, pinned at its
    # exact measured line count. Constructor arity MEASURED with
    # `inspect.signature(LibraryPromptsController.__init__)`, never
    # hand-counted: 33 parameters including `self` -- 1 positional
    # (`screen`) + 31 keyword-only named dependencies (1 state accessor +
    # 12 shell helpers + 4 shared-shell-state accessors + 3 prompt-wiring-
    # controller accessors + 1 merely-delegate-property accessor + 10
    # late-binding callables for the exclusions). 85 class-level
    # `property` objects: 42 hand-written bindings + the 43 generated
    # flat-name state shims. See the module's own docstring for the full
    # 161-candidate / 22-exclusion derivation and the single-controller
    # decision (one connected component of 145 names, no seam to split on).
    #
    # 2026-09-05, wave-6 task 2 fix round 2 (post-review, counts only):
    # comment-only growth, no method body touched (139 movers unchanged, all
    # still byte-for-byte). Three census figures in this module's own
    # docstring were wrong and were corrected in place: "Three MORE names"
    # reach the unbound-fake-self shape by indirection -> FIVE (the sentence
    # was counting the three SHAPES as if they were names; the bullets always
    # listed 1 + 2 + 2, and 10 direct + 5 indirect = the 15 rows the same
    # paragraph enumerates); "11 movers" forward bare `self` into `_sync_
    # library_canvas` -> 7 movers + 4 exclusions (AST re-scan: 11 methods
    # total, `set & movers` = 7); and the `_sync_library_canvas` LATENT
    # verdict's supporting evidence, which claimed only one test function
    # mentions a mover -- false, `test_library_entry_compose_once.py` INVOKES
    # `_sync_library_prompts_browse_result` at :1014/:1044. The VERDICT is
    # unchanged and now rests on the correct argument (monkeypatch is
    # function-scoped; that file's four patch pairs live in four OTHER test
    # functions, zero overlap, verified by mapping every census line and both
    # invocation lines to their enclosing FunctionDef). The "site" definition
    # and the alternative un-deduplicated count (42) are now stated inline so
    # a reviewer can re-derive 33 without re-running the census.
    # 4956 -> 4991.
    # 2026-09-05, wave-6 task 3 (prompts cleanup PR, prompts series 3/3):
    # comment-only growth, 4991 -> 4998. Two now-false present-tense claims
    # about the screen's delegators ("keeps one-line delegators under every
    # one of these 139 original names", module docstring, and the same claim
    # again in `LibraryPromptsController`'s own class docstring) were
    # corrected to the post-prune 100-of-139 count and pointed at
    # `_PROMPTS_CLUSTER_SCREEN_DELEGATOR_PRUNED` -- the identical shape the
    # skills and ingest cleanups each had to fix in their own controllers.
    # No moved body was touched (byte-for-byte canon intact); this is the
    # §17 re-pin-at-move flow applied to a docstring-only delta. 4991 ->
    # 4998.
    # TASK-36454..36458: narrow save/install completion helpers reduce this owner.
    # PR3346: submission joins its existing save/ack owner; no ceiling increase.
    # 2026-11-06, TASK-38981 re-review 4 (owner size waiver): 5065 -> 5068
    # (+3): the detail sync's ``arm_editor`` lands a pending stage pick.
    # 2026-11-19, TASK-41715 (review r17ls-rev1): the action-result reveal
    # reads `is_attached` on its own line before `app.screen`: 5068 -> 5069.
    # 2026-10-27, TASK-34000.40 polish-1b Task 9 (N-33; owner decision --
    # expand limits, don't contort code): the Save handler's body as
    # ``_save_library_prompt_from_editor`` (shared with Ctrl+S, which also
    # reveals the receipt below the fold), Ctrl+S's own seam
    # (``_save_library_prompt_from_key``: a held Save says why, a conflict
    # shows its banner, a clean editor says nothing was pending) and the
    # canvas-backed refusal reading: 5100 -> 5161 (measured with ``_measure``).
    # 2026-10-27, Task 9 fix round 1 (ruling T9-j; same owner decision): the
    # footer re-registers when a write starts and ends, so the Ctrl+S chip
    # never shows while Save is held: 5161 -> 5164 (measured with
    # ``_measure``).
    # 2026-11-05, rebased onto dev 29592ecc9b: 5065 -> 5129 (polish-1b's
    # own +64; same owner decision: expand limits, don't contort code).
    # 2026-11-06, rebased onto dev 2684e5453f: 5068 -> 5132 (polish-1b's
    # own +64; same owner decision: expand limits, don't contort code).
    # 2026-11-20, rebased onto dev d85e90bc9e: 5069 -> 5133 (polish-1b's
    # own +64; same owner decision: expand limits, don't contort code).
    "tldw_chatbook/UI/Library_Modules/library_prompts_controller.py": 5133,
    # 2026-09-03, wave-3 task 3 (combined search+RAG controller PR, series
    # 2/3): born-governed by the glob above -- new file, pinned at its
    # exact measured line count on landing (42 moved methods + the
    # constructor/property scaffolding the byte-for-byte canon requires;
    # a 43rd candidate, `_load_library_search_history`, was excluded
    # mid-task -- module-globals coupling on a bare `get_cli_setting`
    # reference broke a real test fixture -- and stays on the screen).
    # 2026-09-03, wave-3 task 3 fix round 1: two false-caller-count claims
    # in this module's own docstring were corrected in place (no methods
    # touched, no bodies re-shaped -- byte-for-byte canon on the 42 moved
    # bodies is unaffected). 1857 -> 1890.
    # 2026-09-03, wave-3 task 4 (search+RAG cleanup, series 3/3): the ruled
    # cleanup item from task 3's own report -- `_sync_library_rag_scope_
    # toggle_and_run_gate_widgets`'s moved-body docstring carried the
    # ORIGINAL false caller claim ("Called synchronously from
    # `_apply_local_source_snapshot`'s in-place branch"), byte-for-byte
    # original text the byte-for-byte canon correctly forbade fixing in
    # task 3 itself -- corrected in place here to name the actual caller
    # (`_reconcile_library_entry_state`, screen-resident), matching the
    # module docstring's own already-corrected paragraph. Comment-only
    # growth; no method body, mover count, or byte-for-byte canon content
    # changed. 1890 -> 1895.
    # 2026-09-03, wave-3 task 5 (wave close, stale-doc sweep): this
    # module's own docstring claimed `LibraryScreen` "carries (task 2)"
    # the two-prefix shim in present tense -- stale since task 4 deleted
    # that shim. Corrected to past tense ("task 2 installed ... deleted
    # at cleanup, task 4"), matching `library_export_controller.py`'s own
    # correct precedent. Comment-only growth (+2 lines); no method body
    # touched. 1895 -> 1897.
    # 2026-09-03, wave-3 final review fix wave: the generated shim block's
    # OWN footer comment (near the bottom of the file, not the module
    # docstring task 5 already fixed above) still said "the shim block
    # `LibraryScreen` carries (task 2)" in present tense -- the same task-4
    # deletion task 5 accounted for at the top of the file, missed at the
    # bottom. Reworded to match the module docstring's corrected past-tense
    # phrasing. Comment-only growth (+1 line); no method body touched.
    # 1897 -> 1898.
    # 2026-10-19, TASK-34000.24 (owner decision 2026-10-04, same rule): 1923 ->
    # 2028 (+105). Search ▸ evidence ▸ `u` now obeys the readers' link-on-use
    # rule: `_link_library_rag_result_on_use` (resolves the row-model id,
    # links through `Workspaces/link_on_use`, refuses a non-linkable block)
    # plus the two injected dependencies it needs (the workspace depth
    # state and its invalidation) with their properties and Args entries.
    # 2026-10-20, TASK-34000.24 fix rounds 1-2 (owner decision 2026-10-04,
    # same rule): 2028 -> 2051. Fix round 1 added +17 (the seam's one
    # decision call, the receipt said after the stage, the press's own
    # write taken back on a refused stage) -- the row raise that round's
    # commit missed; fix round 2 added +6 (one plain sentence whether the
    # opener refused or raised).
    # 2026-10-20, TASK-34000.24 final-review fix (F7; owner decision
    # 2026-10-04, same rule): 2051 -> 2056 (+5). The locked-Console "staged"
    # notice is read before the opener but sent only after it succeeds, so
    # a refused stage no longer shows "staged" beside "could not take it".
    # 2026-11-18, TASK-41500 (owner decision 2026-10-04, same rule): 2056 ->
    # 2061 (+5). The scope recovery block mounts nothing once the app's exit
    # fence has detached its container (the boot-with-search MountError).
    # 2026-12-11, TASK-34000.34 L-17 (owner decision 2026-10-04, same rule):
    # 2061 -> 2134 (+73). Select evidence updates the cards in place
    # (`_apply_library_rag_selection_in_place`) instead of remounting them.
    # 2026-12-11, TASK-34000.34 L-17 review fix (owner decision 2026-10-04,
    # same rule): 2134 -> 2137 (+3). Three docstrings now say a selection
    # reaches the full refresh only on its stale-card fallback.
    # 2026-12-11, TASK-34000.34 L-27 (owner decision 2026-10-04, same rule):
    # 2137 -> 2203 (+66). A RAG-mode Recent searches row fills the query and
    # lands on Run, or on the query box when Run cannot ask
    # (_fill_library_rag_query_from_history, _focus_library_rag_run_or_query);
    # Run moves focus to the query box before it disables (it used to fall to
    # the mode toggle).
    # 2026-12-11, TASK-34000.34 L-27 ruling 4 (owner decision 2026-10-04, same
    # rule): 2203 -> 2204 (+1). The row handler asks the shared
    # library_rag_history_row_fills predicate that the row copy also reads.
    # 2026-12-11, TASK-34000.34 L-27 fix round 1 (owner decision 2026-10-04,
    # same rule): 2204 -> 2233 (+29). A same-text history fill leaves an
    # in-flight run alone (no second bill), and the deferred landing on Run
    # yields to a newer focus.
    # 2026-12-11, TASK-34000.34 L-27 fix round 2 (owner decision 2026-10-04,
    # same rule): 2233 -> 2240 (+7). Typing and the history fill judge a
    # change by the question Run would send (library_rag_query_changes_run).
    # 2026-12-11, TASK-34000.34 L-13 (owner decision 2026-10-04, same rule):
    # 2240 -> 2278 (+38). "Ask as RAG Answer" switches mode and lands on Run
    # (_ask_library_rag_query_as_answer).
    # 2026-12-11, TASK-34000.34 L-13 fix round 1 (owner decision 2026-10-04,
    # same rule): 2278 -> 2294 (+16). The landing on Run keeps the mode toggle
    # through Run in view when that span fits, and the offer's id comparison
    # uses the panel's constant.
    # 2026-12-11, TASK-34000.34 L-13 fix round 2 (owner decision 2026-10-04,
    # same rule): 2294 -> 2332 (+38). A Sources toggle ignores the second
    # click of a double-click (press_is_a_chained_click), so a double-click on
    # "Ask as RAG Answer" can no longer flip the source the landing scrolled
    # under the pointer.
    # 2026-12-11, TASK-34000.34 L-13 fix round 3 (owner decision 2026-10-04,
    # same rule): 2332 -> 2365 (+33). The private click-chain read is gone; a
    # pointer landing stamps itself and the next Sources press within the
    # click interval is absorbed, with focus handed back to the landing
    # target (_absorb_press_after_pointer_landing).
    # 2026-12-11, TASK-34000.34 L-13 rail (owner decision 2026-10-04, same
    # rule): 2365 -> 2415 (+50). The rail box keeps the Search canvas's mode,
    # refreshes the run gate while typing there, and a forced Search carries
    # its route note.
    # 2026-12-12, TASK-34000.34 L-13 rail fix round 1 (owner decision
    # 2026-10-04, same rule): 2415 -> 2469 (+54). A follow-up typed in the
    # rail brings the paid line and Run into view once per edit session
    # (_reveal_library_rag_paid_line); only an admitted start sets the forced
    # Search note; a rail submit from another canvas resets a stale in-flight
    # gate and a vetoed one keeps the remembered mode.
    # 2026-12-12, TASK-34000.34 L-13 rail re-review N1 (owner decision
    # 2026-10-04, same rule): 2469 -> 2470 (+1). The session's first edit
    # that would ask decides it, so a later edit never pulls a reader back.
    # 2026-12-12, TASK-34000.34 L-13 final-review fix round (owner decision
    # 2026-10-04, same rule): 2470 -> 2506 (+36). A rail ask with the paid
    # line off screen shows it and asks for a second Enter (two-step, I1);
    # the stray-press guard moved onto the panel, so the controller only
    # stamps the landing (C1).
    # 2026-12-12, TASK-34000.34 L-13 final-review fix round 2 (owner decision
    # 2026-10-04, same rule): 2506 -> 2519 (+13). A landed Answer brings its
    # heading and first line into view beside the focused query box
    # (_reveal_library_rag_answer; the 80x24 results-in-view flake).
    # 2026-12-12, TASK-34000.34 L-13 final hardening (owner decision
    # 2026-10-04, same rule): 2519 -> 2536 (+17). In Search mode arriving
    # results reveal the Evidence count line beside the focused control
    # (re-review Minor A); the rail's second-Enter prompt follows a provider
    # or model change while it shows.
    # 2026-12-13, TASK-34000.34 L-17 AC#10 live fix (owner decision
    # 2026-10-04, same rule): 2536 -> 2540 (+4). The in-place relabel
    # re-measures the button, so "Selected evidence" is painted whole.
    # 2026-12-14, dev UI app-lookup census fix for PR #4184 (owner decision
    # 2026-10-04, same rule): 2540 -> 2543 (+3). Read self.app_instance.notify
    # by attribute with an AttributeError fallback instead of getattr.
    "tldw_chatbook/UI/Library_Modules/library_rag_search_controller.py": 2543,
    "tldw_chatbook/UI/Library_Modules/library_skill_import_controller.py": 805,
    # 2026-09-25, TASK-32954 (built-in skills): +3 lines threading the
    # Library-only `include_disabled_builtins` flag through the browse read so
    # a disabled built-in stays listed and re-enableable. 413 -> 416.
    "tldw_chatbook/UI/Library_Modules/library_skills_browse_controller.py": 416,
    # 2026-09-04, wave-4 task 2 (skills controller PR, series 2/3): born
    # governed the moment this file existed (task-31203 AC#4's glob-based
    # discovery, recipe §17) -- 86 moved methods (byte-for-byte) + a
    # 40-parameter constructor (self + screen + 38 named dependencies; the
    # largest single move of the effort; see the module's own docstring
    # for the full derivation) pinned at its exact measured line count.
    # 3181 -> 3113 -> 3099 (two fix rounds: 5 methods total reverted to
    # screen-resident after the battery caught bare-self identity-
    # comparison regressions -- `_library_screen_is_current(self)` in
    # four Import-row handlers, and `self.app.screen is self` inline in
    # `_present_library_skills_import_snapshot`; see the module's own
    # docstring, exclusion 5) -> 3131 (post-landing-review fix: a SIXTH
    # bare-self hazard, an unbound-attribute escape via `getattr(self,
    # "focused", None)` with no corresponding property, silently degraded
    # the committed-mutation-refresh focus-restore path; fixed by adding
    # the `focused` framework-service property every sibling controller
    # already carries -- see the module's own docstring, exclusion 5).
    #
    # 2026-09-04, wave-4 task 3 (skills cleanup, series 3/3): comment-only
    # growth, no method body touched (86 movers unchanged -- cleanup prunes
    # the SCREEN's delegators, not the controller's own methods, per the
    # collections/search+RAG precedent). Two moved-docstring-adjacent module
    # docstring corrections: the "6-match gap is three @property/@x.setter
    # pairs" arithmetic error (should be SIX -- 2 raw defs - 1 unique name =
    # 1 gap per name, 6 names = 6 gap; the same error task 2's own report
    # caught and fixed in its own text (§12c) but missed here) and the
    # "LibraryScreen keeps one-line delegators under every one of these
    # original names" claim, now false for 16 of the 86 (this task's own
    # screen-side prune) -- both fixed in this task, +9 lines. 3131 -> 3140.
    #
    # 2026-09-04, wave-4 final review (fix wave): two comment/import-only
    # changes, no method body touched. (1) Removed the dead
    # `LIBRARY_SKILLS_IMPORT_WORKER_GROUP` import from `.screen_constants`
    # (zero in-file uses -- the screen, not this controller, is the one
    # consumer of that name), -1 line. (2) Reworded the `focused`-property
    # fix-round docstring paragraph to align its "SIXTH ... distinct in
    # shape" framing with recipe §3's landed "sixth bypass shape, close
    # cousin" framing (the getattr/focused escape is that shape's own
    # sub-case -- the seventh instance counted under it -- not an eighth/
    # new shape), +3 lines. Net 3140 -> 3142.
    #
    # 2026-11-04, TASK-38699 (owner size waiver, 2026-10-31): re-pinned to the
    # measured size. Three commits of 2026-10-31 grew it with the row left at
    # 3142: a61b917479 (reviewed plugin lifecycle UI, +23), c450b0d351
    # (refresh blocked Skills rows after a trust Retry, +3) and c7b80bbf5a
    # (keep the pending Skills filter when that Retry completes, +3). No lane
    # ran this row, so dev carried the red. 3142 -> 3171.
    "tldw_chatbook/UI/Library_Modules/library_skills_controller.py": 3110,
}

#: Loose on purpose (see `test_screen_size_ratchet.py`'s own 200-line
#: tolerance for the same reasoning at a larger scale): ordinary in-file
#: edits — a strengthened comment, a docstring fix — must not fail this
#: check. It exists only to catch a budget left stale-high after a
#: controller shrinks (a cleanup PR that forgot to lower its row), not to
#: pin every file to its exact byte count at all times.
_SLACK_TOLERANCE_LINES = 50

# TASK-31244: initial exact pin for the focused navigation helper. Existing
# controller ceilings remain unchanged; route hooks stay outside LibraryScreen.
#
# 2026-09-07, wave-7 final review: `origin/dev` reconciliation merge. Dev
# landed this file at 811; the +6 is this merge's own port and nothing else.
# Dev moved `_apply_navigation_context_state`'s whole body out of
# `LibraryScreen` and into this module, carrying two writes to the flat
# `_selected_media_id` / `_library_media_view` attributes the media cleanup
# PR deleted. Left alone those were SILENT stray attributes -- writes, not
# reads -- so every "open in Library" media deep link would have painted the
# wrong surface with no exception anywhere. Retargeted to
# `_media_state.selected_media_id` / `.view` with a six-line comment naming
# the retarget (the two lines themselves are replaced in place). 811 -> 817.
#
# 2026-10-26, TASK-34000.28 (polish-1a task 5 fix round 1; owner decision
# 2026-10-04, expand-the-limits rule): the unmounted note deep link is a plain
# open, so it clears ``link_origin`` like every other (I-1): 840 -> 841
# (measured).
#
# 2026-12-13, TASK-32910 (TASK-34000.36; owner decision: expand limits, don't
# contort code): Home's read-it-later link lands on the Read later set --
# ``_apply_navigation_context_state`` reads ``browse_subview`` into
# ``_pending_library_read_later_review``: 841 -> 848 (measured).
# 2026-12-12, owner decision 2026-10-04 (expand limits): TASK-34100.16.1.5: the character authority read runs through
# run_finite_local_worker: +3 -> 851 (rebased onto dev).
# 2026-12-29, TASK-56601 (same rule): a newer link drops an interrupted character
# link: +2 -> 853 (measured).
_BUDGETS["tldw_chatbook/UI/Library_Modules/library_unavailable_navigation.py"] = 853


# ADR-172 / TASK-32870–32872: initial exact pins for the new artifact owners.
# PR #2754 reviews: initial pin includes finite workers, reader reveal, typed builders and normalized exports.
# 2026-10-09, TASK-34000.23: 806 -> 876 (+70), owner decision ("expand the
# limits, don't contort code", 2026-10-04). The Reports demo CTA now asks
# before seeding: `DemoConsent` (the block's state), `open_demo_consent`
# (resolves the billed provider · model through
# `resolve_persisted_briefing_defaults`, reads `list_briefing_schedules`
# for the reuse wording, no-provider -> disabled run button),
# `close_demo_consent`, and `start_demo` (the old no-confirm press, now the
# only way in). Nothing was moved out to make it fit.
# 2026-10-09, TASK-34000.23 review 1: 876 -> 909 (+33), same owner decision.
# The 876 pin was measured before the round's last two lines landed (878 at
# the head commit, review Important #1); this round adds
# `_reused_schedule_pair` (a reused schedule's default preset bills its own
# provider/model, so the consent names that pair) and the schedule read it
# hangs off. Measured with `len(read_text().splitlines())` after the edits.
# 2026-10-20, TASK-34000.23 rebase onto dev 250159834c, same owner decision:
# 909 -> 1020. Dev itself already measures 904 against its own 806 row (a
# pre-existing dev red); this branch adds the same +116 the rows above
# record (the demo consent block). Measured with `len(read_text().splitlines())`.
# 2026-10-20, TASK-34000.23 final-review fix (F4; owner decision 2026-10-04,
# same rule): 1020 -> 1057 (+37). `empty_actions_visible`, the ONE predicate
# for the Reports empty-state actions (empty page, or a failed newest first
# run), moved out of the items pane's `sync` so the work pane can hide its
# standing "Watchlists" button while the items pane offers the empty-state
# one; plus the reused schedule's name handed to the consent copy (F3).
# Measured with `len(read_text().splitlines())`.
# 2026-11-06, TASK-38981 review (owner size waiver): 1057 -> 1063 (+6): the
# Artifacts profile opts into the list taking the stage beside an open item.
# 2026-11-19, TASK-41715 (review r17ls-rev1): `presentable`, `_scripts_closed`
# and the share controller's `_active` read `is_attached` on its own line
# before `app.screen`: 1063 -> 1065 and 339 -> 340 (measured).
_BUDGETS["tldw_chatbook/UI/Library_Modules/library_artifacts_controller.py"] = 983
_BUDGETS["tldw_chatbook/UI/Library_Modules/library_artifacts_share_controller.py"] = 340

# 2026-09-25, TASK-32954 (ruling R14): initial exact pin for the built-in
# skills cluster (read-only preview, Customize, Enabled switch, review-link
# route), split out so `library_skills_controller.py` stays within its budget.
_BUDGETS["tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py"] = 253
# 2026-09-26, TASK-32954 Qodo review #2 (PR #2842, pre-merge): +3 so Customize
# says a tampered built-in failed its integrity check instead of blaming an
# existing folder.
_BUDGETS["tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py"] = 256
# 2026-12-14, TASK-34000.36 L-11 (owner decision: expand limits, don't contort
# code): the Enabled Switch became a text toggle; its press handler flips the
# shown value at once (so a second quick press flips it back) and repaints
# before the write runs: 256 -> 265 (measured).
_BUDGETS["tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py"] = 265
# 2026-12-15, TASK-34000.36 L-28: Reset to built-in on an overriding copy
# (owner decision: expand limits, don't contort code): the arm / Cancel /
# Reset handler, the delete worker that opens the built-in again, and the
# work-pane lookup: 265 -> 379 (measured).
_BUDGETS["tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py"] = 379
# 2026-12-15, TASK-34000.36 L-28 fix round 1 (owner decision: expand limits, don't
# contort code): Reset holds Save while armed, says when the built-in stays
# off, and tells a copy changed or already deleted elsewhere from a failure
# (``_delete_library_skill_copy``): 379 -> 415 (measured).
_BUDGETS["tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py"] = 415
# 2026-12-15, TASK-34000.36 L-28: Customize warns first and opens the copy
# (owner decision: expand limits, don't contort code): ``builtin_copy_needs_review``
# (the trust rule the preview's warning follows), the preview's
# ``copy_needs_review`` field, and the Customize tail that opens the copy in
# Trust or Edit: 415 -> 455 (measured).
_BUDGETS["tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py"] = 455
# 2026-12-15, TASK-34000.36 L-28 Customize fix round 1 (owner decision: expand
# limits, don't contort code): a copy that was made is never reported as a
# failure -- the read-back has its own ``try`` and notice -- and a dirty
# editor's veto of the open gets its own notice: 455 -> 473 (measured).
_BUDGETS["tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py"] = 473
# 2026-12-20, TASK-34000.36 review r1 I1 (owner rule: raise by the change's
# own lines, exact): Customize opens the copy only while its built-in's
# preview is still current (the generation claimed at the press, and the
# Skills row), else says how to open it: 473 -> 483 (measured).
_BUDGETS["tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py"] = 483
# 2026-12-15, TASK-34000.36 L-28 Customize fix round 1 (owner decision: expand
# limits, don't contort code): ``_open_library_skill_editor_for_review``
# returns whether it opened (``False`` on a dirty veto), so Customize can say
# the copy was made but not opened: 3171 -> 3175 (measured).
# 2026-12-22, #3345: two text-field helpers moved to ``library_skills_state``,
# 3175 -> 3120 (measured).
_BUDGETS["tldw_chatbook/UI/Library_Modules/library_skills_controller.py"] = 3120


@lru_cache(maxsize=None)
def _measure(rel_path: str) -> int:
    """Line count of a `Library_Modules` controller module.

    Cached: the ceiling and anti-slack tests both run over the same
    parametrization, so an uncached version reads every budgeted file
    twice per session for no extra coverage. The cache is per-process, so
    mutation-testing this ratchet (edit the file, re-run pytest as a fresh
    process) still works — just not by editing a file from inside a
    running test, the same caveat `test_screen_size_ratchet.py._measure`
    documents.

    Args:
        rel_path: Repo-relative path to the module.

    Returns:
        int: line count via `str.splitlines()`.

    Raises:
        AssertionError: If the module is missing — the budget entry is
            stale and must be updated deliberately, not silently skipped.
    """
    path = _REPO_ROOT / rel_path
    assert path.exists(), f"{rel_path} not found; the budget entry is stale."
    return len(path.read_text(encoding="utf-8").splitlines())


def _discovered_controller_paths() -> list[str]:
    """Every `*_controller.py` under `Library_Modules/`, repo-relative posix paths."""
    return sorted(
        p.relative_to(_REPO_ROOT).as_posix()
        for p in _LIBRARY_MODULES_DIR.glob(_CONTROLLER_GLOB)
    )


@pytest.mark.unit
def test_every_controller_file_has_a_budget_row() -> None:
    """The self-defending property: an unlisted controller fails loudly.

    Unlike `test_screen_size_ratchet.py`'s hand-maintained `_BUDGETS` (no
    check that every screen file has a row), this test globs the
    directory at collection time, so a NEW `*_controller.py` — wave 3's
    search/RAG controller(s), or any of the six subsystems after it —
    fails here by name instead of landing ungoverned.
    """
    discovered = _discovered_controller_paths()
    missing = [rel_path for rel_path in discovered if rel_path not in _BUDGETS]
    assert not missing, (
        "New Library_Modules controller file(s) with no _BUDGETS row: "
        f"{missing}.\n\n"
        "Add a row to _BUDGETS in "
        "Tests/Architecture/test_library_modules_size_ratchet.py, pinned "
        "at the file's current exact line count "
        "(len(path.read_text(encoding='utf-8').splitlines())) -- do not "
        "pick a round number 'for headroom.' See this module's docstring "
        "for the full governance rationale."
    )


@pytest.mark.unit
@pytest.mark.parametrize("rel_path", sorted(_BUDGETS))
def test_controller_does_not_grow_past_its_budget(rel_path: str) -> None:
    """The ceiling itself: a budgeted controller may not exceed its pin.

    Args:
        rel_path: Repo-relative path of the budgeted module, supplied by
            the parametrization over `_BUDGETS`.

    Raises:
        AssertionError: If the module grew past its line budget without
            the budget being re-pinned in the same diff.
    """
    max_lines = _BUDGETS[rel_path]
    lines = _measure(rel_path)

    guidance = (
        f"\n\n{rel_path} is under a size ratchet "
        f"(Tests/Architecture/test_library_modules_size_ratchet.py).\n"
        f"If this growth is a sanctioned move landing (recipe "
        f"backlog/docs/library-decomposition-recipe.md §1), re-measure "
        f"and raise this row's pin in the SAME commit with a dated "
        f"comment. Otherwise this is the creep this test exists to "
        f"catch -- do not raise the budget just to silence it."
    )

    assert lines <= max_lines, (
        f"{rel_path} grew to {lines} lines (budget {max_lines}, "
        f"+{lines - max_lines}).{guidance}"
    )


@pytest.mark.unit
@pytest.mark.parametrize("rel_path", sorted(_BUDGETS))
def test_budget_is_not_left_slack_after_a_move(rel_path: str) -> None:
    """The recorded budget should track reality, not drift above it.

    A ratchet with slack silently permits regrowth up to the stale number,
    so a move that forgets to lower/tighten its budget after landing (or a
    ceiling raised more generously than the move that justified it) quietly
    buys the next feature headroom it was never meant to have.
    """
    max_lines = _BUDGETS[rel_path]
    lines = _measure(rel_path)

    assert max_lines - lines <= _SLACK_TOLERANCE_LINES, (
        f"{rel_path} is {max_lines - lines} lines under its budget "
        f"({lines} vs {max_lines}). Set it to {lines} so the real "
        f"measurement is what's pinned."
    )
