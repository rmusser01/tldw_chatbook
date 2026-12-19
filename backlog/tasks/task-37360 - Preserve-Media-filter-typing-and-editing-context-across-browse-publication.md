---
id: TASK-37360
title: Preserve Media filter typing and editing context across browse publication
status: Done
created_date: 2026-10-29 04:49
labels:
- textual-patterns
- library
- media
- inputs
priority: medium
references:
- tldw_chatbook/Widgets/Library/library_media_canvas.py
- tldw_chatbook/UI/Library_Modules/library_media_controller.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep ordinary typing and editing in the Library Media filter intact while loading and accepted browse results publish. A user pausing between letters currently loses the previously typed prefix, so the visible results no longer reflect the query they were composing.

**Evidence:** PR3290's unchanged Reader-identity control failed on source3e414ff824 with applied query `t` and two rows after native `roduct` keys. A native observation with the same keys spaced1.2seconds apart reproduced that exact terminal state. Loading/results create fresh filter Inputs; restored focus selects their prefill, and the next printable character replaces it. The trace shows that character reaching the current attached field, so a stale retained widget is not required. The uninstrumented CI interleaving is inferred from this sufficient matching witness; natural frequency and latency are unmeasured. One native Paste prepares the separate Reader-identity test successfully but does not repair typed input. [Investigation and raw-receipt map](../../Docs/superpowers/qa/2026-10-28-textual-followups-implementation/ci-repairs/media-filter-investigation.md).

**Existing owners:** [TASK-32350](<task-32350 - Library-Media-list-the-filter-box-and-the-applied-filter-can-disagree-—-add-a-persistent-scope-line.md>) owns truthful applied-scope presentation, not preservation of this typed draft. [TASK-28013](<task-28013 - Library-media-list-in-canvas-filter-input-and-sort-control.md>) introduced the in-canvas filter/sort. [TASK-15457](<task-15457 - Library---convert-per-click-whole-screen-recomposes-to-canvas-scoped-sync.md>) and [TASK-281](<task-281 - Library-targeted-updates-instead-of-whole-screen-recompose.md>) concern broader screen-to-canvas update costs. [TASK-34230](<task-34230 - Media-focus-guard-is-released-before-the-recompose-it-covers-when-canvas-sync-falls-back-to-a-whole-screen-recompose.md>) concerns an unmounted-canvas whole-screen fallback guard; this witness uses an attached live Items field. [TASK-34000.18](<task-34000.18 - Library-Media-Read-later-trash-and-Edit-metadata-act-on-the-item-opened-by-link-not-row-1.md>) owns Reader action identity and is preserved by the native Paste setup. [TASK-34000.37](<task-34000.37 - Library-keyboard-focus-survives-dialogs-and-filter-submits-F6-reaches-every-canvas-F1.md>) covers other keyboard/dialog/filter-submit journeys. Coordinate those boundaries rather than duplicating their completed or broader scopes. The fresh417-ref/368-tree/55-worktree task screen found no discovered task acceptance scope for this exact ordinary-debounce prefix replacement.

**ADR assessment:** New ADR expected:no; ADR path:N/A. Existing [ADR-033](../decisions/033-application-session-state-ownership.md), [ADR-086](../decisions/086-library-adaptive-reader-shell.md), [ADR-348](../decisions/348-agent-chat-fork-and-spawn.md) and [ADR-161](../decisions/161-component-pattern-library.md) preserve destination ownership, adaptive layout and design patterns. Reassess only if implementation changes those boundaries. No new query engine, storage contract or remote fallback is requested.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Native ordinary and paced typing across loading and accepted Media browse publications retains the complete current filter draft and its caret/selection/focus instead of replacing earlier characters.
- [x] #2 An earlier browse completion cannot overwrite later accepted filter edits or editing context; the scope line continues to describe the actually applied results until newer results are accepted.
- [x] #3 Clear/type/sort/paging behavior and dirty Reader off-page identity/highlight/action contracts retain their established outcomes.
- [x] #4 Mounted native controls expose the original prefix-replacement mechanism and verify the repaired publication boundaries, with all holds drained inside the App lifetime and unchanged test/privacy guards.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Shipped in PR #3569.

- The Media filter Input and its scope row stay mounted. `LibraryMediaResults` owns the replaceable results subtree (toolbar, rows, pager, preview), and `LibraryMediaScopeRow` patches the scope line and its Clear in place. Once the user edits the box, it owns the draft: a loading or accepted publication, including an older completion, never writes the box back. An explicit Clear releases that ownership.
- Post-recompose follow-ups stay queued on the canvas and fire after the results recompose. They used to be forwarded to the results owner, so a whole-canvas recompose dropped them.
- Focus: a results recompose that prunes the focused row or control makes Textual's `_reset_focus` park focus on the retained chrome (the filter box, Clear filter, the scope Clear or Sets). `LibraryScreen._reset_focus` records that landing together with the control it moved focus off. The browse-state sync and task-31567's default restore then move focus back (a row by its `media_id`), as they already did for a pane grip. Without this the filter box kept focus, and the next key, such as `s` for Select, was typed as filter text. A key, click, filter edit or scope change withdraws the carried focus. A filter keystroke withdraws it in the same synchronous value write, before its queued `Input.Changed` (review r1 M3). A user's withdrawal keeps the carry's reset target, while the app's own spends clear both, so a passive restore queued before the user's click or key leaves focus on that chrome (review r1 M2). A focus event on the parked chrome itself, which can arrive late or twice under load, does not clear the carry. A first version of this fix read any missing carry as user input. That broke two TASK-43528 / TASK-45086 pins in `test_library_rail_switch_keeps_reader_and_note.py`, because a facet result's sync also spends the carry; the version that shipped fixes it.
- Media list entry waits out a results-only rebuild. Between the old rows' removal and the new rows' mount the list only looks empty, and an entry attempt that ran there landed the empty-list fallback (the filter, with a query in force). That disarmed the entry for good. `_focus_library_list_entry` now retries while `LibraryMediaResults.recompose_in_flight` is set, beside the TASK-43743 loading retry (review round 3).
- The focus-carry helpers live in `UI/Library_Modules/library_media_focus_preservation.py`. They are imported inside their two callers, so the screen pre-import pass does not load them at startup.
- Files: `Widgets/Library/library_media_canvas.py`, `UI/Library_Modules/library_media_controller.py`, `library_media_state.py`, `library_media_focus_preservation.py`, `canvas_sync.py`, `UI/Screens/library_screen.py`, the Library tcss, and `Tests/UI/test_library_media_filter_typing.py` plus repaired Media suites.

Verification on 2026-12-19, rebased onto dev 64e6b4b137 (review round 3). The commands and counts are in the PR body.
- The light-tier selection was run CI-style with dev's `run_light.py` and its shards (TASK-47841): 144 targets in 29 sessions over 5 shards of up to 7 files. Result: 3,441 passed, 3 skipped, 0 failed. In a first pass, with all five shards and two Architecture runs sharing the machine, one Tests/CI deadline test failed (`test_ui_lane_hybrid.py::test_a_stream_stopped_at_its_deadline_keeps_its_junit_and_failed_ids`). It passed 3 of 3 runs alone, both on this head and on dev, and its shard passed when re-run alone.
- CI on 18f0f01d6a: the panels sheet passed ADR-161's 2,000-active-line ceiling (2,013), so the Library RAG rules moved verbatim to `_library_rag_panels.tcss`. The light smoke job hit its 40-minute timeout. Round 2 ran this PR's four slow suites with four workers. Round 3 dropped that change, because dev's #4292 now splits the smoke job into shards of 7 files, and this PR's largest shard is estimated at about 15 of its 40 minutes.
- `test_library_media_cross_page_selection.py` covers the Keywords chooser, Select done and the dialog return. In round 1 it went red on this branch before the reset fix (4 failed in CI-style; 3 and 4 failed in repeat runs) and passed 4/4 three times after it. Negative controls: dropping the canvas_sync restore change failed the 2 Keywords nodes; dropping the reset recording failed 3/4 and 4/4.
- Review r1 M2/M3 tests in `test_library_media_filter_typing.py`: `test_row_restore_leaves_focus_the_user_put_on_the_filter[click]` and `test_a_filter_key_withdraws_the_carry_before_its_changed_event` failed on the tree before the fixes and pass after; the M3 test also fails with only the M2 fix applied. The `[no-input]` control passes on both. Step 8 of `test_preserved_media_row_focus_carries_across_loading_reset_onto_retained_chrome` forces the late or repeated focus event; it fails without the `handle_library_focus_reset` change.
- Pre-import payload: dev 64e6b4b137 measures 427,829 LOC, as 347ab20d08 did, and this branch 428,089 (+260; library +188, settings +72; modules 557). Round 1 measured 427,999 against dev 6a6c0e2c0a's 427,739, the same +260; an earlier note here said 427,986, measured before the commit that moves focus off retained Media chrome added 13 lines. Owner decision 2026-12-19 ("Approve both deltas (Recommended)"): `MAX_PASS_ADDED_LOC` is re-pinned to 428,089 in a commit of its own, with an ADR-097 ledger row.
- The flake in `test_reset_focus_onto_retained_filter_does_not_disarm_pending_entry_focus[active-filter]` was the entry race above, not a slow wait. The test already waits for its real outcome (the rebuilt row 0 focused, 15 s cap). A trace of a forced order showed the arm's own `call_after_refresh` attempt running in the rebuild's gap and landing the filter, which then disarmed the entry. That is the failure the flake recorded (focus left on `Input#library-media-filter`). `test_entry_attempt_inside_results_rebuild_waits_for_the_new_rows` forces the attempt into the gap: red on the old code with that same message, green with the fix. After the fix, the whole file ran 12 times in parallel: 228 of 228 passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
