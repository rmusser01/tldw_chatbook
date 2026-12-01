---
id: TASK-43741
title: "The tier policy re-read the Tests tree for every plan, taking its tests from 40 s to 5.6 min in the PR Fast Lane"
status: Done
assignee:
- '@claude'
created_date: '2026-11-30 22:00'
updated_date: '2026-11-30 22:00'
labels:
- follow-up
- ci
priority: medium
references:
- scripts/ci/tier_policy.py
- Tests/CI/test_tiered_ci.py
- .github/workflows/derived-artifacts.yml
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 30 (2026-11-30) while reading why the 2026-11-30 nightly (run 46395676822) failed. Three lane jobs did not succeed, and the required aggregate "Derived artifacts reproduce from their sources" then failed in 10 s. It runs no tests; its verdict steps reported "PR Fast Lane result: cancelled", "UI Fast Lane result: failure" and "PR lane (recovered suites) result: cancelled". The 2026-11-28 and 2026-11-29 nightlies failed the same way.

The PR Fast Lane was cancelled at its 35-min cap with 84% of its 5,284 tests run. `Tests/CI/test_tiered_ci.py` took 337.5 s there, against 37.5 s on 2026-11-29. On the files both runs share, the rest ran 1.10x slower than on 2026-11-29. #3837 (TASK-43230, dev sanity tier, merged between the two nightlies) grew the file by 669 lines. About 35 of its tests call `select_changes` on the repository itself, and each call re-read the ~6,000 Python files under `Tests/` and re-indexed their words: 5-10 s a call.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `select_changes` reads and indexes the Tests tree once per root and tree state, and a changed tree is read again
- [x] #2 A test pins both, and fails when the cache ignores a change or is never reused
- [x] #3 The causes of the three failed nightly jobs are recorded with evidence
<!-- AC:END -->

## Implementation Notes

**Fix.** `scripts/ci/tier_policy.py`: `_tree_cache(root)` keeps the corpus per root, keyed by every file's path, mtime_ns and size. The word index and the conftest closure are stored next to it, so a changed, added or removed file means a fresh read. In CI the policy runs once a job, so nothing changes there. Serially at load about 19: `Tests/CI/test_tiered_ci.py` 229 passed in 336.1 s before, 70.7 s after. The CI pin suites that load the policy (tiered, queue pressure, derived artifacts, response rules, P0 gate, UI hybrid, the DOM-id derivations census) gave 897 passed at `-n 2` in 131.8 s; the same set without the policy changes took 273 s.

**Test.** `test_the_tests_tree_is_read_once_per_state_and_an_edit_is_seen` checks three things: the cache is reused, an importer written after the first plan is sampled by the next one, and the cache is replaced after the edit. Mutation A (the stamp ignored): it fails on the second plan's sample. Mutation B (never reused): it fails on the identity check. Restored: passed.

**The three nightly jobs.**
- **PR Fast Lane: lane time, two causes.**
  - #3837's file, fixed here.
  - The lane's own growth: 29.6-34.3 min on the 2026-11-26..29 nightlies before #3837. At the 2026-11-30 runner's speed the whole list needs about 41 min: 1.8 of setup, 33.4 run, and the 319 s left unrun on 2026-11-29 times 1.10. This fix saves about 4.5 of those. The rest is what open PR #3804 (TASK-38716) addresses: it moves the MCP workbench files (about 9-10 min) to their own job. With both, about 27 min at that runner's speed. Not duplicated here: it edits the same block.
- **PR lane (recovered suites): lane time.** Cancelled at its 30-min cap on 2026-11-28, -29 and -30, each time at 97% of its tests and in the same file (`test_console_managed_received_acceptance.py`). Round 27's #3792-#3796 (2026-11-27) added 12 targets, taking it from 2,024 to 2,274-2,275 tests; with 2,024 it took 22.4 and 23.4 min. Open PR #3804 (TASK-42413, owner decision 2026-11-28) raises the cap to 40, so it is not changed here.
- **UI Fast Lane: one test, red two nights running.**
  - `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py::test_a_users_own_move_to_a_grip_disarms_the_list_entry[tab-media]` failed in shard 33 on both 2026-11-29 and 2026-11-30: "AssertionError: media entry never settled: Button(id='library-media-type-filter' ...". The whole function passed 4 of 4, twice, on plain dev a1e85a8fc9 serially (load ~19), so it depends on the shard's earlier files or on CI speed. Not investigated further; proposed as a follow-up.
  - The other red of 2026-11-30, shard 32's teardown error in `Tests/UI/test_console_first_send_preimport.py` (`database_maintenance_in_progress`), was fixed on dev by a226836e5e (TASK-43400) after that nightly.

**Review round 1 (2026-11-30).** The stamp now also holds each file's inode and `st_ctime_ns`.
- A same-size rewrite whose mtime is set back with `os.utime`, as a coarse timestamp tick would leave it, is read again: any write moves ctime, which `os.utime` cannot set back, and a replace changes the inode.
- Still not caught: a same-size rewrite within one ctime tick. No test here writes that fast.
- The test gained that case. With the old stamp (mtime and size only) it fails ("Extra items in the left set": the stale importer); with the new one it passes.

