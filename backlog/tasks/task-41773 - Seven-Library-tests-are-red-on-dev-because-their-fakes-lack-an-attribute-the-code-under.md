---
id: TASK-41773
title: "Seven Library tests are red on dev because their fakes lack an attribute the code under test started reading later"
status: Done
assignee: ['@claude']
created_date: 2026-11-18 16:14
updated_date: '2026-12-03 21:05'
labels:
- follow-up
- architecture-review-2026-10-25
- library
- tests
priority: low
references:
- Tests/UI/test_library_multiselect_media.py
- Tests/UI/test_review_set_walker.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Each of these tests builds a `SimpleNamespace` fake and calls a real method on it. The method later started reading an attribute the fake does not have. Five of the tests fail on the `AttributeError` before their assertions run; in the other two the code catches the `AttributeError` and fails closed, so they fail on their own assertions. The Phase 4 media lane PR's discovery runs found the first six red on 2026-11-18 at dev 47a05413cb (the multiselect three in 3 of 3 runs, the walker three in 1 of 1) and left them off the lane; they listed the seventh, the walker's toast test, as a non-retarget assertion red. The multiselect three were re-checked at dev 908e9840aa the same day, with the same error.

**Three multiselect tests.** These fail with `AttributeError: 'types.SimpleNamespace' object has no attribute '_library_media_editor_dirty'`:
- `Tests/UI/test_library_multiselect_media.py::test_row_press_normal_mode_opens_viewer` (`:191`);
- `::test_type_filter_change_exits_select_mode_and_notifies_discard` (`:1182`);
- `::test_single_delete_arm_supersedes_stale_receipt` (`:2248`).

The seam came from 05b078e1c2 (2026-10-20, TASK-34000.22). The three were already red at 08b3c9d337, the series' original base, according to the 3.2 review and the 3.3 report. The series retargeted them receiver-only. They are also listed in TASK-34000.100, which only open PR #3423 adds; at filing, #3423 is conflicting and not armed. If TASK-34000.100 lands first, this task's notes cite its commit for the multiselect three, and AC #1 then covers the walker four.

**Four review-set walker tests.** Three use `_walker_fake` (`Tests/UI/test_review_set_walker.py:35`) and one uses `_entry_fake` (`:378`). Both fakes predate 9feec051c1 (2026-09-19, TASK-32804.4), which made the review-set readers go through `_active_review_set_snapshot`, and neither fake has it.
- `::test_review_footer_at_last_follows_the_loaded_item_not_the_cursor` (`:1349`) raises `AttributeError: ... '_active_review_set_snapshot'`.
- `::test_active_review_progress_exposes_the_live_index_and_total` (`:1392`) raises the same error.
- `::test_review_set_active_reflects_the_service` (`:1296`) gets `False`, because `LibraryScreen._review_set_active` catches the same `AttributeError` and fails closed.
- `::test_create_drops_the_reviewing_toast_the_banner_already_carries` (`:1513`, added in 3a5ebe6257 on 2026-09-07) fails `assert not ['Reviewing 2 items.']`: `_active_review_set_banner` catches the missing `_active_review_set_snapshot` and returns `None`, so `_create_and_open_review_set` sends the toast the banner would have replaced. It was red 3 of 3 at dev 908e9840aa on 2026-11-18 (serial, through the scratch wrapper). A throwaway copy that binds the real `_active_review_set_snapshot` onto the same fake passed, so the test has been red since 9feec051c1 (2026-09-19).

**One more broken-fake retarget, owned elsewhere.** The lane PR's fix round 1 (2026-11-18) also found `Tests/UI/test_library_screen_reuse.py::test_on_screen_suspend_stops_every_timer_in_isolation` (a 3.3 retarget) red with `AttributeError: 'LibraryScreen' object has no attribute '_artifacts_navigation'`: its bypassed screen never had the attribute that 40a1b99576 (2026-09-20) made `on_screen_suspend` read. TASK-41713 (open #3621) already owns it, so it is not counted here.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the seven tests passes on dev, its fake given what the method now reads, with its assertions unchanged
- [x] #2 Each is shown red before the fix and green after, by name
- [x] #3 The seven run on the UI PR gate, or the reason they do not is recorded
<!-- AC:END -->

## Implementation Plan

1. Re-measure the seven nodes and both whole files at the base; record the failing ids.
2. Multiselect three: give `_media_fake` and the single-delete arm fake the `_library_media_editor_dirty` predicate in its clean state (`""`, no authoring form open), the stand-in `test_review_set_walker.py` and `test_library_media_reader_flow.py` already use.
3. Walker four: bind the real `LibraryScreen._active_review_set_snapshot` onto `_walker_fake` and `_entry_fake` with `MethodType`, as both fakes already bind the progress, cursor and banner readers. The snapshot reads only `_review_set_service` and `_review_set_live_ids`, which both fakes carry.
4. Show the seven green with assertions unchanged; compare the failing ids of both files, head against base.
5. AC #3: none of the seven is on `scripts/ui_pr_gate_census.txt`; list them for the coordinator's lane batch.

## Implementation Notes

The seven fakes now carry the seam each method reads. No assertion and no product code changed; the diff is fakes only, in the two named files.

- **Multiselect three.** `_media_fake` (row press, type-filter pick) and the inline fake in `test_single_delete_arm_supersedes_stale_receipt` get `_library_media_editor_dirty=lambda: ""`. That is the real predicate's value when no authoring form is open, and the same stand-in `test_review_set_walker.py` and `test_library_media_reader_flow.py` already use. Binding the real controller predicate would also need its baseline chain (`_library_media_detail`, the viewer display state), which these tests do not exercise.
- **Walker four.** A module helper, `_active_review_set_snapshot(fake)`, returns `LibraryScreen._active_review_set_snapshot`'s `(review_set, live_ids)` pair from the fake's own `_review_set_service` and `_review_set_live_ids`, without the revision cache. `_walker_fake` and `_entry_fake` carry it as a lambda. It reads the seams at call time, so per-test overrides (`_Boom` services, `_auto_resume_fake`'s liveness) still apply.
- **Deviation from plan step 3.** Binding the real method with `MethodType` turned all seven green, but it moved `test_unbound_library_screen_calls_in_tests_match_their_pin` from 541 to 543. That ratchet forbids raising `_LIBRARY_UNBOUND_TEST_CALLS`, and its pin is outside the two files this task may touch. The stand-in leaves the count at 541. The snapshot's cache keeps its own pin in `Tests/Library/test_review_set_snapshot_cache.py`.
- **Red/green (AC #2).** At base, serially through the scratch wrapper, all seven failed: the three multiselect tests with `AttributeError ... '_library_media_editor_dirty'`; the footer and progress tests with `AttributeError ... '_active_review_set_snapshot'`; `test_review_set_active_reflects_the_service` fail-closed (`assert False is True`); the toast test with `AssertionError: [('Reviewing 2 items.', 'information')]`. At head, the same seven passed by name (7 passed).
- **No regression.** Both whole files, `-n 4`: base 11 failed / 162 passed, head 4 failed / 169 passed. The 4 left are identical at base and head and are all `RecoveryRequired: raw_source_selection_changed` (the known local trap for real-screen tests without the profile marker). None of them uses `_media_fake`.
- **Overlap with TASK-34000.100 (description, "If TASK-34000.100 lands first").** PR #3423 merged before this base and filed TASK-34000.100, which lists the same three multiselect nodes with the same `_library_media_editor_dirty` cause. Only its task file landed, not a fix: the three were red at this base. So AC #1 here covers all seven, and this change fixes TASK-34000.100's three. That leaves TASK-34000.100 with its two `test_library_media_trash.py` paint tests and its lane criterion. Its file now carries a note saying so.
- **The lane (AC #3).** The seven node ids are appended at the tail of `scripts/ui_pr_gate_census.txt` under one TASK-41773 comment, and `MINIMUM_FILES` is raised to the measured count. `check_ui_pr_gate_census.py` prints OK. The seven together at `-n 4`, the way the lane runs them, passed 7 of 7 in each of two runs.
- **Proposed follow-up (unverified in the app).** Only a review-set write bumps `service.revision`, the key of the real `_active_review_set_snapshot` cache. A liveness-only change, such as trashing or restoring an item in the active set, leaves the cached `live_ids` stale. The banner, progress and at-last chip could then count a trashed item as live until the next review-set write. The review's probe showed the cache keeping `live_ids` `[10, 11]` after such a change on a fake, while the uncached stand-in returned `[10]`. The next step is to trash an item in an active set on a mounted screen and read the banner. If it is stale, key the snapshot on Media liveness too, or clear `_active_review_set_cache` on trash and restore. No code changed here.
- Files: `Tests/UI/test_library_multiselect_media.py`, `Tests/UI/test_review_set_walker.py`, `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py`, and a note in TASK-34000.100's task file.
