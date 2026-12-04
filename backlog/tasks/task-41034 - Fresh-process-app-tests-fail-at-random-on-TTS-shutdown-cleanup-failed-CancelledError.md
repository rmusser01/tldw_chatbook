---
id: TASK-41034
title: "Fresh-process app tests fail at random on 'TTS shutdown cleanup failed (CancelledError)'"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: 2026-11-29 18:49
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- backup-recovery
- tts
- flaky
priority: medium
references:
- tldw_chatbook/TTS/TTS_Generation.py
- Tests/Backup_Recovery/test_runtime_startup_handoff.py
- Tests/Backup_Recovery/test_rag_projection_capture.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Several Backup_Recovery tests start the app in a fresh child process and shut it down. On dev ecad404bd4 (2026-11-15) they fail at random, because the child's TTS shutdown raises `RuntimeError: TTS shutdown cleanup failed (CancelledError)` (`TTS/TTS_Generation.py:3896`, from `_sanitized_shutdown_error`) and the child exits non-zero:
- **`test_runtime_startup_handoff.py::test_actual_app_startup_returns_before_ordinary_admission`.** One of its three params (resume, cancel and audio) failed in each of two runs, a different one each time: `[cancel]` at `-n 4` and `[resume]` serially.
- **`test_rag_projection_capture.py::test_public_native_projection_capture`.** Three params failed this way at `-n 4`, two more timed out, and `test_rag_projection_lifetimes.py::test_native_admission_and_positive_retirement` failed in the same run.

Earlier reports agree:
- TASK-36948.1's implementer saw 1-2 startup-handoff params red in 4 of 4 runs at 5ca7ec6a03. They traced a second cause: `settle_producers` does not settle a console-attention preparation read (`list_console_unseen_marks` on an `asyncio.to_thread` worker), so the drain fails.
- The 2026-11-12 Phase 3 verification saw the rag_projection CancelledError on dev too.

Why it matters: a cancellation during TTS cleanup is reported as a shutdown failure. In the app, that may turn an ordinary exit into an error. In tests, every covering run has to subtract these failures by hand.

Round-17 sighting (2026-11-19, filing review r17fl-rev1): a pairwise scan finds `tts_service.close()` with no `await tts_service.wait_closed()` in these Backup_Recovery child scripts, the cause TASK-41717 fixed for the startup-handoff children: test_console_video_lifetime (~163), test_generated_media_capture (~87), test_recovered_media_relocation (~275), test_temporary_media_capture (~406, ~606), test_inventory_unused_owners (~191), test_runtime_producer_settlement (~349), test_runtime_owner_capture (~90, ~243), test_native_multivolume (~650), test_generated_media_lifetimes (~63, ~190), test_runtime_complete_capture (~157) and test_rag_projection_capture (~99). Not yet run to confirm each prints the traceback.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A CancelledError during TTS cleanup at app shutdown is handled as cancellation, not reported as a cleanup failure; the task notes say whether the real app exit was affected
- [x] #2 test_actual_app_startup_returns_before_ordinary_admission and the two rag_projection files pass 5 of 5 runs at `-n 4`
- [x] #3 The task notes name each cause found, including the attention-preparation read, and whether it was a product or a test defect
<!-- AC:END -->

## Implementation Plan

1. Baseline at the branch base: the AC#2 nodes at `-n 4`, and one run of each of the 11 files whose child scripts close the TTS service without joining it, recording which children print the shutdown traceback.
2. `TTSService._complete_shutdown`: tell its own cancellation (its task's `cancelling()` count, the rule `close()` already uses) from a failure. Every cleanup step still runs; the cancellation is re-raised bare; failures beside it are recorded with `_record_cleanup_failure`, the module's existing way to keep a failure beside a cancellation; a provider that raises `CancelledError` on its own is still a cleanup failure (existing pin). Tests red first in `Tests/TTS/test_tts_registry_service.py`.
3. Show whether the real app exit was affected: run the real app to its end (an ordinary exit and a cancelled run) and read the shutdown task's outcome.
4. rag_projection reds, each with its named cause: the one-shot drain in the capture child (use monitor_app's loop, as TASK-41117 did), the `undeclared_alias` of the shared package assets root, and the paused constructor's refusal type.
5. Add `wait_closed()` to the child scripts whose missing join makes them noisy or red; run each file once after.
6. Five runs of the AC#2 nodes at `-n 4`.

## Implementation Notes

**Causes found (AC#3).**

| Red | Cause | Verdict |
|---|---|---|
| `TTS shutdown cleanup failed (CancelledError)` in the children | `_complete_shutdown` folded its own cancellation into `failures` and raised `RuntimeError`; the children closed the service without joining it, so `asyncio.run`'s teardown cancelled the pending shutdown task and printed it as an unhandled exception | Product defect (the fold) and test defect (no join) |
| `assert runtime.pause.drain(...)` in `test_public_native_projection_capture` | Console attention preparation read: at the pause, `list_console_unseen_marks` was mid-operation on an `asyncio.to_thread` worker, so `retire_local_caches` kept the main thread's ChaChaNotes cache, and the test drained once. `monitor_app` drains in a loop that revisits the caches | Test defect (TASK-41117's, in another child) |
| `undeclared_alias` in `test_shared_roots_declare_aliases...` | ba8e399bd0 (TASK-41125) gave the builtin visual identity owner an `unavailable` root at the package's `assets` folder when a profile's core is unreadable. Every profile has the same folder and `discover` shares no alias group for `unavailable` items, so two profiles reported a false `undeclared_alias` | Product defect |
| `RAGActivationRequired` in `test_native_admission_and_positive_retirement[paused]` | The constructor's activation guard and this test landed together in b5251e9a6e (TASK-32628). The guard reports any refused storage admission as its family error, which its docstring states (6171f1d945) and TASK-32860 kept ("admission semantics unchanged"). The test expected the bare `RecoveryRequired` | Test wrong from its first commit (the decorators were already there); documented behaviour |

**Evidence for the drain cause.** Two temporary dumps in the capture child, 7 app children each at `-n 4`. At the pause, all 7 had a `db.chachanotes.primary` operation running on `asyncio_0` (3 with a pending acquisition too); 4 of the worker stacks name `list_console_unseen_marks`, the other 3 caught only the operation's `acquire_storage` frames. In the second, the old one-shot 2 s drain failed in 6 of 7, each time on one live lease, the main thread's ChaChaNotes handle, with no operation or acquisition left; one revisit drained all six. The child now drains as `monitor_app` does, with the same 30 s budget (TASK-41117's ruling and comment).

**TTS fix (AC#1).** `_complete_shutdown` asks its own task's `cancelling()` count, the rule `close()` and `join_retained_task` already use. Cancelled, it runs every step and ends cancelled; each real failure beside the cancellation is logged by type, message redacted (`_record_cleanup_failure`; the log is the only record, because the note it adds is consumed by the task's own done-callback). A provider that raises `CancelledError` with nobody cancelling is still a cleanup failure (`test_bound_shutdown_sanitizes_adapter_close_failure[CancelledError]`, unchanged).
- **Every step, whatever await the cancellation lands on (review 1).** Two awaits were still unguarded, the terminal `gather`'s re-read and `sleep(0)`; each skipped the clone materializer. The settled tasks are now read without awaiting, and both awaits are guarded. `test_cancelled_shutdown_finishes_cleanup_and_stays_cancelled` drives the coroutine and cancels it at each of its 8 suspensions, once, again at the next, and at every later one; `test_shutdown_suspends_at_every_await_the_cancellation_test_covers` pins the 8, so a new await joins or fails. One limit, unchanged: a task cancelled before its first step runs nothing. That covers the shutdown task and the tasks it creates itself, the registry join and each open response's resource release: a cancellation on the pass that enters the terminal gather cancels those before they start (measured by the review, the same on the base).
- **Joins on the app's path (review 2).** `wait_closed` and `close_tts_resources` handed the shutdown's own `CancelledError` to `_record_cleanup_failure` beside the joiner's, and so did `_close_bound_service` when the teardown landed in `close()`. A retained task that was itself cancelled (`cancelled()` and `cancelling()`) beside its cancelled joiner is no longer recorded; a step that raises `CancelledError` unasked still is.
- **A joiner nobody cancelled (review 3)** gets `CancelledError` from a cancelled shutdown; `wait_closed`'s docstring says so, pinned by `test_uncancelled_joiner_of_a_cancelled_shutdown_gets_the_cancellation`. Nothing in the product cancels that task alone.
- **A response's own failed close (review 2).** With the joins no longer logging a cancellation, a response whose close failed and whose resource release was then cancelled by the loop's end left no trace (the base logged two `CancelledError` lines, with or without a failure). `_ManagedAudioResponse._close` now logs the failure by type; `test_loop_teardown_during_resource_release_logs_the_response_failure`, red first.

Red first. Round 0, base product: 5 failed, 2 passed. Round 1, the round-0 product: 13 of the 54 shutdown nodes failed (every point that reaches `sleep(0)`, and the four joined-teardown cases, `['CancelledError', ...]` where the log should name nothing or `OSError`); 54 passed after. Controls, each failing at least one node: gather unguarded (10), loop pass unguarded (9), a new unguarded await (10), supervisor close unguarded (22), own cancellation recorded again (4), an unasked cancellation dropped (1), the closer's join forgetting its task (2), settled errors dropped (3), the fold restored (39), failures beside it not logged (13).

**The real app exit was affected when an interrupt landed in the exit join.** The first version of this note said otherwise; it had only tried an ordinary `app.exit()` and a SIGINT mid-run, which both complete the shutdown at the base. A probe of the real `TldwCli`, headless, held the registry join open after `app.exit()` and sent SIGINT:
- One SIGINT during the join, base: the run returns, the shutdown task ends in `RuntimeError('TTS shutdown cleanup failed (CancelledError)')`, the log gets `TTS cleanup failed ...: RuntimeError` and `...: CancelledError`, and asyncio reports an unhandled exception during `asyncio.run()` shutdown. The app still exits, but the clone materializer's close never ran, so the private clone-reference files were not reaped (measured by the review with the three closes spied). This branch: the shutdown ends cancelled, every step run, nothing logged.
- A second SIGINT while the loop teardown is still settling the shutdown (a 3 s supervisor close): `KeyboardInterrupt`, the shutdown left pending, at the base and here alike. Not changed.
So any loop torn down while the shutdown is in flight could see the fold, joined or not: the exit path joins it through shielded joins, and a SIGINT ends the main task without them.

**Child scripts (TASK-41717's follow-up list).** One run of each file at the base, with a scratch `sitecustomize` counting asyncio's error log in every child, noisy children per file: console_video_lifetime 2, generated_media_capture 1, generated_media_lifetimes 4, inventory_unused_owners 1, rag_projection_capture 7, recovered_media_relocation 2, runtime_owner_capture 2, runtime_producer_settlement 2, temporary_media_capture 6. Each of those children now joins `wait_closed()` after `close()`. One run of each after: 0 noisy children in all nine. Left alone, because the join is not what makes them noisy or red: `test_native_multivolume.py` (its six app nodes skip here) and `test_runtime_complete_capture.py` (its child fails at line 64, before the service closes).

Reds in those files that are not this task's, left as they are:
- `test_console_video_lifetime.py` x2 is red at the base too: `settle_producers` raises `needs_user_save_discard` (untraced).
- `test_runtime_complete_capture.py` x2 is red at the base (load 17): `storage_scope_not_enrolled`, and the `preview.issues` assertion.
- Under load 35-58 (other sessions; the base run had 10-35) `test_generated_media_capture` x1, `test_generated_media_lifetimes` x2, `test_runtime_owner_capture` x1 and `test_temporary_media_capture` x3 failed in the after run, all before their `finally`: a fixed 20 s or 60 s `call_later(cancel.set)`, or a one-shot `pause.drain(...)`. The same nine nodes run back to back at `-n 2`: 5 failed on this branch (load 36-40) and 5 failed on the base (load 37-96), the same errors at the same lines; the base children also printed the TTS traceback, this branch's did not.

**`undeclared_alias`.** The builtin owner's `unavailable` root now claims no path (it keeps its logical id, so the core's edge still resolves; TASK-41125's test is unchanged and green). Measured with a probe: a data-less profile beside a second data-less one, or beside a populated one, no longer reports `undeclared_alias`; the other issues are the same before and after. Red first: the rag_projection node, and the new `test_inventory.py::test_profiles_without_data_declare_no_shared_package_root` (that file runs in the push-to-dev owner job). Covering run at `-n 4` (inventory, file inventory, data groups, builtin safety and later snapshot, created destinations, detached layout, known profiles, owner inventory): 348 passed, 1 failed, `test_normal_config_and_pure_resolvers_agree`, which that job already deselects as red on dev.

**`[paused]`.** The test expects the guard's `RAGActivationRequired`, that no root was made, and that the same constructor works after the resume. Controls: guard removed, the child fails on `RecoveryRequired: storage_locally_paused`; guard and storage admission removed, it fails on "paused constructor created root".

**AC#2.** `test_actual_app_startup_returns_before_ordinary_admission`, `test_rag_projection_capture.py` and `test_rag_projection_lifetimes.py`, `-n 4`, five runs on the final shutdown code (review round 1): 40 passed in each (120 s, 145 s, 119 s, 107 s, 101 s; load at the end 62, 58, 54, 51, 50). Five on the round-0 code before it: 40 passed in each too. At the base: 37 passed, 3 failed in one run and 5 failed of the 20 capture nodes in another.

**Size ratchet.** `TTS_Generation.py` 4046 -> 4090, this fix's own lines (owner rule). Draft #3767 edits other hunks of the file; its row change would be the one overlap.

Files: `tldw_chatbook/TTS/TTS_Generation.py`, `tldw_chatbook/Persona_Visual/recovery.py`, `Tests/TTS/test_tts_registry_service.py`, `Tests/Backup_Recovery/` (test_inventory, test_rag_projection_capture, test_rag_projection_lifetimes, and the eight other child files above), `Tests/Architecture/test_module_size_ratchet.py`.
