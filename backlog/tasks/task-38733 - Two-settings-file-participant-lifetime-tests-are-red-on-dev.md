---
id: TASK-38733
title: "Two settings-file participant lifetime tests are red on dev"
status: Done
assignee:
- '@claude'
created_date: 2026-11-04 02:52
updated_date: '2026-12-11 00:22'
labels:
- follow-up
- tests
- backup-recovery
priority: medium
references:
- Tests/Backup_Recovery/test_settings_file_participant_lifetimes.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev d204ddce70 (2026-11-03), `Tests/Backup_Recovery/test_settings_file_participant_lifetimes.py::test_runtime_serialization_is_inside_admitted_source` and `::test_writeback_failure_does_not_wedge_the_operation_file_list` fail when the file is run alone. The second raises `OSError: writeback failed` outside the `pytest.raises` it expects. Both were also red on dev 66155632ed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both tests pass on dev, with the cause recorded in the task notes
- [x] #2 If the failure exposed a product defect, it is fixed rather than the test loosened
<!-- AC:END -->

## Implementation Plan

1. Re-run both tests on dev 9fc2b5ae5b and capture the tracebacks.
2. `test_runtime_serialization_is_inside_admitted_source`: find the extra `json.dumps`. If it is not the runtime store's own serialization, make the test observe only that module's serializer. Keep the exact `seen == [True]` assertion.
3. `test_writeback_failure_does_not_wedge_the_operation_file_list`: trace why a rejected fsync surfaces as `RecoveryRequired`. If that is a product defect, fix `raw_participants.file` so a rejected flush raises the `OSError` and the operation still retires.
4. Show the product fix red then green, with a negative control for the test-side change. Run the Backup_Recovery files that cover `raw_participants.file`.

## Implementation Notes

There are two separate causes. The second is a product defect, fixed in `raw_participants.file`.

**`test_runtime_serialization_is_inside_admitted_source`: the test observed too much.**
- On dev 9fc2b5ae5b it failed with `[True, True] == [True]`.
- The extra `json.dumps` call is not the runtime store's. 6fdf5ecd8f (2026-10-04) made the first storage admission write its control-record ancestry, and that write serializes through the same shared `json` module the test patched (`source_state.json.dumps`).
- The test now replaces only `source_state`'s own `json` binding with an observer, so it sees exactly the store's serializer. `seen == [True]` is unchanged.
- Negative control: moving `json.dumps` above the admitted scope in `RuntimeSourceStateStore.save` turns it red (`[False] == [True]`). The edit was restored afterwards.

**`test_writeback_failure_does_not_wedge_the_operation_file_list`: a rejected fsync wedged the operation.**
- On dev the `OSError` from the durability barrier was followed by `RecoveryRequired: raw_resources_not_retired` from `close_descriptor`, then `RecoveryRequired: raw_operation_provenance_invalid` from the caller's `remove_temporary`. The operation's pins and `_states` entry were never released.
- Two merges collided:
  - #2804 (2be30c2ca7, merged 9b66dfb8a5, 2026-09-23) moved `flush_file(fd)` inside the `try` that marks the state uncertain on any exception.
  - #2805 (5084abdef9 plus this test, merged as 50f6096db4, 2026-09-25) had moved `state.files.remove(text)` ahead of the barrier, so that a rejected writeback still retires the operation. Its pre-merge sync (e43e0ce7de) kept #2804's uncertain marking.
  - The test has been red since 50f6096db4.
- Fix: `state.files.remove(text)` runs once the wrapper is provably closed, and only then does `flush_file(fd)` run. A failed wrapper close still marks the state uncertain, and an unclosed wrapper still raises `raw_resources_not_retired`.
- A rejected barrier is handled by what was written.
  - **The operation's own unpublished temporary** (`w` on a path in `state.created_files`): the operation retires. Every caller publishes that temporary with `replace` only after the `with` block, and its cleanup removes it on error, so it is not unresolved evidence.
  - **An append, or an in-place `w` of the destination** (prompt history's append, the emoji picker's recents file): the bytes are already in the destination, so the barrier failure still marks the operation uncertain.
  - The first version of this fix dropped that marking for every barrier failure. Review round 1 found that an append was then guarded only by prompt history's own `append_started` marking, and no test pinned it.
  - Two tests in `test_async_file_participant_lifetimes.py` pin the module's own guard, one per mode it holds. Each runs in a child process, because an uncertain operation is held for the life of the process.
    - `test_refused_in_place_rewrite_barrier_holds_the_operation_uncertain` drives the emoji picker's in-place `w` rewrite. The picker swallows the error and has no guard of its own, so only `raw.file` can hold it (review round 2, I1).
    - `test_refused_append_barrier_holds_the_operation_uncertain` drives a prompt-history append. **Kept, and made discriminating.** In round 2 it passed with the module fix reverted, because prompt history's own `append_started` marking held the operation (review round 2, I1). Its child now hands prompt history a throwaway state record, so only `raw.file` can hold the append. It is the only test of the guard's `a` mode; the emoji test covers in-place `w`.
  - Evidence (`run.sh ... -p no:xdist`, the two nodes):
    - head: 2 passed;
    - `raw_participants.py` restored to the first fix (4e0434d465), prompt history unchanged: 2 failed (`append retired`, `in-place rewrite retired`).

**Evidence.**
- Red on dev 9fc2b5ae5b (`run.sh <base> pytest <both nodes> -n 0`): both failed as above.
- Green on head: the file together with `test_raw_file_single_flush.py` (Windows-only, so skipped here), `-n 4`, run twice: 44 passed, 3 skipped both times.
- Covering run: the 72 test files that reference `raw_participants`, `-n 4`, gave 1771 passed, 54 failed.
  - 50 of the 54 also fail on plain dev 9fc2b5ae5b when run by node id. They are pre-existing reds in `test_console_config_sync_lifetime`, `test_console_snapshot_source_contracts`, `test_raw_related_source_preparation` and others.
  - The other 4 pass on head when run alone (`-n 0`: 4 passed) and with their whole files (`-n 4`: 71 passed). They were load-dependent in the large run.

**Lane:** the file runs on no PR lane; this task's criteria do not ask for one.

**Files:** `tldw_chatbook/Backup_Recovery/raw_participants.py`, `Tests/Backup_Recovery/test_settings_file_participant_lifetimes.py`, `Tests/Backup_Recovery/test_async_file_participant_lifetimes.py`.
