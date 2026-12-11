---
id: TASK-34794
title: Recovery never re-runs a notes sync write that failed before it landed
status: In Progress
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
**Summary.** A completed entry is no longer taken as proof that its write landed. `NotesSyncExecutor.execute` now checks first: if the request's operation is completed but the binding still holds the exact baseline the request was planned from, nothing landed (every landed write moves the binding, and the note version in the observation token only grows). The plan then runs as a new attempt under a derived id, `sha256("retry\0" + id)`. If that attempt is also closed unlanded, the next id chains from it. A completed operation whose binding moved keeps today's answer, so AC#3 holds. The attempt goes through normal admission, which re-checks the binding and re-observes both sides. A side changed since the plan is refused with `stale_observation`, or the planner sees a new token and raises `both_sides_changed`; neither path writes.

**Why the executor.** The completed short-circuit lives there. PR #3610 moves code in `notes_sync_runtime.py` and `notes_sync_models.py`, and this change touches neither. The runtime already keys the attention action id, the settle and the receipts off `result.operation_id`, and the derived attempt is a real stored operation. `_validate_initial`'s baseline check was factored into `_holds_request_baseline` so both callers share it; behaviour is unchanged.

**Files.**
- `tldw_chatbook/Notes/notes_sync_executor.py`: `_execute`, `_closed_unlanded`, `_holds_request_baseline`.
- `Tests/Notes/test_notes_sync_unlanded_write_recovery.py` (new).
- `Tests/Architecture/test_module_size_ratchet.py`: executor row 6007 -> 6066 (+59), with a dated comment.

**Tests.**
- Five real-stack tests: production owner, real executor and POSIX filesystem, ChaChaNotes DB, a real `.md` in a temp vault. Faults go in at `PinnedSyncRoot._before_commit` and `NotesScopeService.replace_note_for_sync`. They cover update_file (AC#1, and AC#2 through a status listener that reads the file at every `up_to_date`), update_note, a retry that fails again, a write that landed (AC#3: one replace, same inode and mtime), and the negative control: a file edited after the failed write ends as `both_sides_changed` and is never written.
- Ten executor-level tests on a real `NotesDeviceStateStore`, both kinds: rerun after an unlanded close, a chain of two, no second write after a landed close (own run, or a settle after it landed), and a changed target refused before admission.

**Verification (Windows, base origin/dev 82280a724f, 2026-12-11).** Lasting sync writes are POSIX-only (`supports_writes()` is False on Windows), so the real-stack tests skip here; Linux CI runs them unmodified.
- `run_private.py ... Tests/Notes/test_notes_sync_unlanded_write_recovery.py`: dev code 6 failed, 4 passed, 5 skipped. Fixed: 10 passed, 5 skipped.
- Local-only harness (not committed). A pytest plugin swaps in a portable `PinnedSyncRoot` (real files, temp file plus `os.replace`, real `_before_commit` seam), an always-owner coordinator, and euid 0. With it, the new file is 9 failed, 6 passed on dev. On dev the real-stack runs end with no open entry, the folder `up_to_date`/`sync_now`, and the old bytes in the file: the reported defect exactly. Fixed: 15 passed.
- Harness run of `Tests/Notes -k sync`: 1376 passed, 270 failed, 120 skipped. Those 270 run again with dev's executor: 268 failed there too (POSIX-only paths the harness does not replace, e.g. the coordinator, FIFOs, symlinks, git). The other two, `test_stage_nonzero_result_claims_no_ownership` (git) and the refused-files `large` case, pass with the fix alone (3/3) and under `-n 2` (5/5): load flakes in the harness, not this change.
- `Tests/Architecture/test_module_size_ratchet.py`: 215 passed. Ruff gate: RATCHET OK. Ruff on the executor shows the 9 B023 findings it already has on dev. `scripts/preflight.sh`: only the known-local "Canvas Mermaid generated assets" failure.

Status stays In Progress until Linux CI has run the five real-stack tests unmodified.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
