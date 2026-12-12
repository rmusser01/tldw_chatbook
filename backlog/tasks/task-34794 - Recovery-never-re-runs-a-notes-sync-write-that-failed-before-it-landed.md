---
id: TASK-34794
title: Recovery never re-runs a notes sync write that failed before it landed
status: Done
created_date: 2026-10-11 17:52
labels:
- notes-sync
- data-integrity
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When an automatic notes sync write fails after it was admitted but before its bytes reach the file, the operation is left for Recovery. After Recovery settles it, the folder reads up to date and offers Sync now, but the file never receives that note version and stays stale until the note is edited again. The operation is identified by the state that was observed when it was planned, the settle keeps the reviewed baseline, and the pass that follows plans the same operation again, finds it recorded as completed, and returns without writing. Found while fixing TASK-34789: reproduced by failing one guarded replace before its write and then resolving the cleanup; the result was no open entry, an up-to-date folder, and the old bytes in the file.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After Recovery settles an operation whose write never landed, the file receives the note's current version without another edit to the note
- [x] #2 A folder is never reported up to date while a bound file holds an older note version than the database
- [x] #3 An operation whose write did land is not written a second time by the settle
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm on origin/dev that the defect is still there: the operation id is a hash of the observation token, a settle that cannot prove the write keeps the binding (so the next pass derives the same token and id), and `NotesSyncExecutor._run` returns a completed operation's result without writing.
2. Fix in the executor, where the completed short-circuit lives (the runtime is out of bounds while PR #3610 moves its code): when `execute` finds the request's operation completed but the binding still holds the exact baseline the request was planned from, the completed entry was closed with nothing landed, so the plan runs again as a new attempt under a derived operation id (chained when that attempt is closed the same way). A completed operation whose binding moved on keeps today's answer. Every freshness check before admission still runs, so a file edited since is refused, never overwritten.
3. Tests in a new file: real-stack runtime tests (production owner, real executor, POSIX filesystem, ChaChaNotes DB, real `.md`) for AC1/AC2 in both directions, a second failed attempt, AC3, and the conflict control; executor-level tests on a real store for the same decisions.
4. Run the new file, the existing notes-sync test files, the size ratchet, ruff and preflight; record results.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
**Summary.** A completed entry is no longer taken as proof that its write landed. `NotesSyncExecutor.execute` checks first. If the request's operation is completed but the binding still holds the exact baseline the request was planned from, the plan runs as a new attempt under a derived id, `sha256("retry\0" + id)`. If that attempt is also closed unlanded, the next id chains from it. A completed operation whose binding moved keeps today's answer, so a landed write is never written twice (AC#3).

**Why this is safe.** The binding staying put does not prove that nothing landed: `_settle_attention` also completes an entry with the binding unchanged whenever it cannot prove the post-write state. Two things carry the safety instead:
- **The same id means the same observation.** The id is a hash of the observation token, which carries the content digests, the file identity and the note version. A landed write changes that token, so a fresh plan never repeats a landed write under the same id.
- **An old request is re-checked before any write.** If a request is run again, `_validate_initial` re-observes both sides exactly, and the guarded replace checks the file against the request. Either refuses before anything is written: a side changed since the plan ends as `stale_observation`, or a fresh pass sees a new token and plans `both_sides_changed`.

**Errors while deciding.**
- A validator's refusal (a plain `RuntimeError`) or an absent root or binding (`NotesDeviceStateError`) falls through to `_run`, which answers as before.
- Any other error, such as a failed database read, returns NEEDS_ATTENTION (`executor_failed`, no recovery, nothing admitted). The folder is held for review and never reported up to date on the closed entry's answer.

**Why the executor.** The completed short-circuit lives there. PR #3610 moves code in `notes_sync_runtime.py` and `notes_sync_models.py`, and this change touches neither. The runtime already keys the attention action id, the settle and the receipts off `result.operation_id`, and the derived attempt is a real stored operation. `_validate_initial`'s baseline check moved into `_holds_request_baseline` so both callers share it; behaviour is unchanged.

**Files.**
- `tldw_chatbook/Notes/notes_sync_executor.py`: `_execute`, `_closed_unlanded`, `_holds_request_baseline`.
- `Tests/Notes/test_notes_sync_unlanded_write_recovery.py` (new).
- `Tests/Architecture/test_module_size_ratchet.py`: executor row 6007 -> 6066 (+59), then 6090 (+24) for review r1, with dated comments.

**Tests.**
- Six real-stack tests: production owner, real executor and POSIX filesystem, ChaChaNotes DB, a real `.md` in a temp vault.
  - Fault seams: `PinnedSyncRoot._before_commit`, `NotesScopeService.replace_note_for_sync`, and in the AC#3 test the executor's post-write check `NotesSyncExecutor._require_desired`, failed once after the write landed.
  - They cover:
    - update_file: AC#1, and AC#2 through a status listener that reads the file at every `up_to_date`;
    - update_note;
    - a retry that fails again;
    - a retry left open across an owner restart: Recovery is offered on it, and the note is written exactly once;
    - a landed write (AC#3: one replace, same inode and mtime);
    - the negative control: a file edited after the failed write ends as `both_sides_changed` and is never written.
- Eighteen executor-level tests on a real `NotesDeviceStateStore`, for both update kinds:
  - rerun after an unlanded close, and a chain of two;
  - no second write after a landed close (its own run, or a settle after it landed);
  - a changed target refused before admission;
  - a retry left open across a reopened store;
  - a failed database read (`find_operation` or `get_binding`) held rather than answered completed;
  - an absent binding keeping the completed answer.

**What runs these tests in CI.** Checked with `scripts/ci/tier_policy.py` (`select_changes`), the workflows and `gh run list`:
- A dev PR that edits this test file (Dev smoke and affected contracts).
- Release qualification's whole-suite run (`pytest Tests --ignore=Tests/UI`): PRs into main, release dispatches and PyPI publishes.
- Not a later dev PR that changes the executor. `select_changes` samples no importers for a changed application module: an A/M file under `tldw_chatbook/` only gets the subsystem smoke list (for Notes: `test_notes_library_unit.py`, `test_notes_sync_models.py` and the Ctrl-S contract, from `SUBSYSTEM_TESTS["tldw_chatbook/Notes/"]`) and the UI-gate census files that import it. The laned-only sampling under `IMPORTER_CAP` applies only to changed `Tests/` files and removed modules.
- Running `select_changes([("M", "tldw_chatbook/Notes/notes_sync_executor.py")])` confirms it: six targets, none of them a real-stack notes-sync file.
- Lanes are not the lever. Six real-stack files on the admission lane import the executor directly (`crlf_single_line`, `delete_restore_signal`, `resave_window`, `source_moved_settle`, `tail_edit`, `watcher_after_heal`), and an executor-only dev PR runs none of them.
- `nightly-deep.yml` would run `pytest ./Tests/` daily on dev, but its last run was 2026-09-27 (a failure). It is dormant, not a live safety net.

So nothing re-runs these pins on a later dev PR that changes the executor. Two levers would work, and the owner decides: add the real-stack files to `SUBSYSTEM_TESTS["tldw_chatbook/Notes/"]`, or make the selector sample the test files that import a modified module.

**Verification (2026-12-11).** Lasting sync writes are POSIX-only (`supports_writes()` is False on Windows), so the real-stack tests skip natively here.
- **Linux CI.** Run 48898586053, "Dev smoke and affected contracts", head dfbee47e09: the file ran 15 passed in 6.33 s, no skips, so the first five real-stack tests ran unmodified. The nine tests added in review r1, including the real-stack restart test, have run only on Windows, the restart test only under the local stand-in harness. Done stands on one condition: the push's Linux run must show `test_notes_sync_unlanded_write_recovery.py` at 24 passed, 0 skipped. If it does not, the status goes back to In Progress.
- **Native Windows run of the new file (base 82280a724f).** Dev code: 6 failed, 4 passed, 5 skipped. First fix: 10 passed, 5 skipped. Review r1, on 647f3e6484: 18 passed, 6 skipped. The four failed-read tests fail on the first fix's broad catch and pass now.
- **Local-only harness (not committed).** A pytest plugin swaps in a portable `PinnedSyncRoot` (real files, temp file plus `os.replace`, real `_before_commit` seam), an always-owner coordinator, and euid 0.
  - On dev: 9 failed, 6 passed. The real-stack runs end with no open entry, the folder `up_to_date`/`sync_now`, and the old bytes in the file: the reported defect.
  - With the fix: 15 passed; after review r1, 24 passed.
- **Harness run of `Tests/Notes -k sync` (first fix).** 1376 passed, 270 failed, 120 skipped. The same 270 run with dev's executor: 268 fail there too (POSIX-only paths the harness does not replace, such as the coordinator, FIFOs, symlinks and git). The other two pass alone (3/3) and under `-n 2` (5/5), so they are load flakes.
- **Static checks.** `Tests/Architecture/test_module_size_ratchet.py`: 215 passed. Ruff gate: RATCHET OK. Ruff shows the 9 B023 findings the executor already has on dev. `scripts/preflight.sh`: only the known-local "Canvas Mermaid generated assets" failure.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
