---
id: TASK-43105
title: Five native process tests are red on dev and one hangs three minutes every run
status: In Progress
assignee:
  - '@claude'
created_date: '2026-11-29 12:35'
updated_date: '2026-12-11 12:25'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
  - backup-recovery
dependencies: []
priority: low
references:
  - Tests/Backup_Recovery/test_activation_mcp.py
  - Tests/integration/test_console_terminal_lifetime.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Seen at dev ad5ed69a57 (2026-11-29, macOS); none is on a pull-request lane.
- `test_activation_mcp.py`, four nodes: `test_mcp_real_stdio_admission_and_cleanup[lifecycle]` (`mcp_connection_failed`), `test_mcp_established_request_settles_before_admission_release[timeout]` (`mcp_tool_timeout`: since TASK-38582 a wire deadline keeps the session), `test_mcp_asyncio_run_shutdown_*`, and `test_mcp_failed_termination_*`, which waits for a stop that no longer comes, to its 180 s bound.
- `test_console_terminal_lifetime.py`, one node: it stops at `RecoveryRequired`; under a temporary `bootstrap_profile` marker, `ChatScreen` has no `_submit_console_native_draft`.

The six red nodes of `Tests/Chat/test_workflow_phase_wave_native.py` seen in the same runs belong to TASK-41945.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each red node has a named cause and the task notes say whether the product or the test is wrong
- [x] #2 Every node of the two files passes, and a fixed product defect is shown red first
- [x] #3 No node waits for its time bound on a passing run
- [ ] #4 The nodes run on a pull-request lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

1. Measured at the base (`-n 4`, `--timeout=420`): 5 failed, 41 passed in 240 s. The `failed_termination` node hangs to the 180 s backstop.
2. Name each cause from the child's own log and from a temporary probe of the client state. Decide product or test for each from what the product does now and from which task changed it.
3. Test fixes, each kept small (PR #3534 also edits `test_activation_mcp.py`):
   - `[lifecycle]`: the stub server declares the `tools` capability.
   - `failed_termination` and `asyncio_run_shutdown`: stop the call by cancelling it, since a deadline no longer stops it. Bound the wait for the stop attempt, so a later contract change fails at once and does not hang.
   - `test_console_terminal_lifetime.py`: run it under `@private_profile_test`, since it saves config. Send through the composer, since the screen's private submit coroutine is gone.
4. `[timeout]`: stop and report if the product, not the test, is wrong and the fix is a design choice.
5. Lanes: no PR lane runs either file. List both under "Lane entries needed".
6. Covering runs head against base, failing ids compared: both files plus `test_runtime_producer_settlement.py`, which reuses `_TRANSPORT`.

**Round 2 (2026-12-11, `[timeout]` after #3951 and #3920 merged; dev 2bb0e6277d).**

7. Re-measure `[timeout]` alone and both files on dev. Name the cause of any node red since round 1 (failing commit by a written loop, no `git bisect run`).
8. Fix a red that the test causes in the test. Then make `[timeout]` assert the ruled contract: `mcp_tool_timeout`, server and session kept, admission held while the call runs, released after the late reply. Show it red on the unchanged product.
9. Product fix in `_StdioJSONRPCConnection.request`, where every TASK-38582 deadline is produced. Keep the timed-out call's native hold (one more token on the hold the call already has, no new admission decision) until its late reply arrives or the connection ends and the child exits. Never stop the server.
10. Negative control (fix reverted, node red). Covering runs head against base at 2bb0e6277d: both files, `test_runtime_producer_settlement.py`, and every test file that imports or patches the changed modules. Then Tests/Architecture serially, preflight, `ruff --select F` and `ruff_gate.py`. AC #4 (lanes) stays with the coordinator.

## Implementation Notes

**Base** (`-n 4`, `--timeout=420`): 5 failed, 41 passed in 240 s. `test_mcp_failed_termination_*` alone took 180.7 s, to `_run`'s backstop.

**Causes, and which side is wrong**

| node | cause | wrong |
|---|---|---|
| `test_mcp_real_stdio_admission_and_cleanup[lifecycle]` | (1) The stub's `initialize` declared no capabilities. Since 2026-09-30 (dev 5be8435b35) a qualified local profile lists only what the server declares, as the MCP spec requires, so it found 0 tools and refused the profile with `mcp_connection_failed`. (2) With that fixed, the closing `maintenance` timed out. The hub path's first import of `tldw_chatbook.RAG_Search` runs its import-time `admit_startup()` (ADR-126) and enrolls this process's startup lease again, after the setup had closed it. A probe found exactly one live `StorageLease`, in `storage_admission._startups`. | test |
| `test_mcp_established_request_settles_before_admission_release[timeout]` | Since TASK-38582 a wire deadline on a healthy transport returns `mcp_tool_timeout` and keeps the server. A probe after the deadline: the server was alive, the session kept, the accepted call unfinished, and `authority.maintenance` **entered**. Admission is released while the call that was accepted still runs on the server, which is the invariant this node pins. | **open, see below** |
| `test_mcp_failed_termination_retains_admission_until_natural_exit` | The test used a 0.05 s deadline to trigger the stop, and waited without a bound for a terminate attempt. Since TASK-38582 a deadline never stops the server, so it waited to the 180 s backstop. | test |
| `test_mcp_asyncio_run_shutdown_retains_cancelled_settlement` | The same 0.05 s deadline ended the call (`mcp_tool_timeout`) before `asyncio.run`'s shutdown could cancel it, so `not waiter.done()` failed. | test |
| `test_console_terminal_lifetime.py::test_posix_mounted_real_terminal_focus_input_and_navigation` | (1) It saves config and reloads settings, so without its own profile `load_settings()` refuses with `RecoveryRequired: raw_source_selection_changed` (`Tests/UI/app_factory.py`'s rule). (2) `ChatScreen._submit_console_native_draft` was removed in 2026-09, and `test_chat_screen_worker_groups.py` pins that it is gone. (3) Sends now go through the agent runtime unless `console.agent_runtime` is off, so the capturing gateway saw none. (4) Seen once: the terminal-text check joins rows without their soft wraps, and a row keeps no trailing blank (`screen_model._project_line`). A wrap that fell on the space in `"stdout_tty": true` failed it; where the wrap falls depends on the PIDs' digit counts. | test |

**Fixes (tests only).**
- The stub declares `{'tools': {}}`. The lifecycle route imports `RAG_Search` first and closes the startup lease that import makes, as the setup closed the first.
- `failed_termination` cancels the call, since an interrupted call still stops the server. Its wait for the stop attempt is bounded at 5 s. The cancelled waiter must stay pending, with admission held, until the stub exits naturally.
- `asyncio_run_shutdown` cancels the call too, then waits (bounded, 5 s) until its stop attempts end, so that its settlement is waiting for the child's natural exit when `run()` returns. `asyncio.run` then cancels that running settlement, the case `MCP/client.py`'s "Normal loop shutdown can cancel settlement itself" branch handles. Fix round 1 (review I1): the first retarget only dropped the 0.05 s deadline. That left the shutdown's single cancel starting the settlement after `asyncio.run` had listed its tasks to cancel, so the branch was never reached. It still passed with the branch broken.
- The terminal test runs under `@private_profile_test`. It builds its app with `_build_console_send_test_app()` (agent runtime off, file-backed stores) and sends through the composer and the Send button. Its text checks ignore whitespace.

**Red/green.** All five were red at the base with the command above. Head: the six `real_stdio` / `failed_termination` / `asyncio_run_shutdown` nodes pass (6 passed in 14.7 s; `failed_termination` 4.5 s, down from 180.7 s), and the terminal test passes (1 passed in 30 s). Negative control: with `_settle_failed_request` temporarily returning at once (product edit, reverted), both retargeted nodes are red. `failed_termination` fails at its 5 s bound and does not hang, and `asyncio_run_shutdown` fails with `['maintenance entered with active child']`. Fix round 1, branch-only negative control: with only that branch broken (a temporary `break` at `if settlement.done():`, reverted), `asyncio_run_shutdown` fails with `['maintenance entered with active child']`; reverted, it passes, and passed 3 of 3 runs. The first retarget passed with that same break.

**Covering runs** (`-n 4`, failing ids compared): `test_activation_mcp.py`, `test_console_terminal_lifetime.py`, plus `test_runtime_producer_settlement.py` (it reuses `_TRANSPORT`) and `test_mcp_recovery_review.py` (it imports this module). Head: 5 failed, 89 passed in 122 s. Base: 9 failed, 85 passed in 235 s. No id fails on head only. The four fixed here fail on base only. The other five fail on both:
- `[timeout]` (open, below);
- four `test_mcp_recovery_review.py::test_actual_*` nodes, untouched here.

No node waited for its bound at head; the slowest call in these files was 31 s.

**Open: `[timeout]`, AC#2 not met for this node only.**
- **Cause (product).** After a wire deadline, `call_tool` returns `mcp_tool_timeout` and the session stays up, as TASK-38582 intends. But the call's MCP admission is released while the server is still running it. The probe above saw the server alive, the session kept, the accepted call unfinished, and `authority.maintenance` entered. So a recovery maintenance can start mid-call. Before TASK-38582 the deadline killed the server, and admission was held until it had exited.
- **Coordinator ruling (2026-12-03).** The defect is real. The fix is to hold the timed-out call's admission until its late reply arrives or the connection ends, keeping TASK-38582's no-kill behaviour. It is not done in this batch: two armed PRs change `tldw_chatbook/MCP/client.py` now. #3951 ("Enforce one MCP stdio deadline across writer admission, drain, and response") is on this same deadline-and-admission path. #3920 ("Keep MCP admission and governance I/O off the Console loop") also edits the file. A change now would collide, and #3951 may change what this node sees. No product change was made, and the node was not rewritten to expect the gap. It still fails in about 7 s with no hang.
- **Next step.** After #3951 and #3920 have merged, re-measure the node on dev. If it is still red, fix it as above, red first, with this node as the red test.

**AC#4, open.** No pull-request lane runs either file. These entries belong to the coordinator's lanes PR (the UI census covers only `Tests/UI`):
- `Tests/Backup_Recovery/test_activation_mcp.py`, deselecting `test_mcp_established_request_settles_before_admission_release[timeout]` until it is fixed. About 2 min at `-n 4` now that the hang is gone.
- `Tests/integration/test_console_terminal_lifetime.py`: POSIX PTY, private profile, about 30 s.
- Optional, from TASK-43103: `Tests/TTS/test_audio_cpp_supervisor.py::test_fake_server_ends_when_the_process_that_started_it_is_killed`.

**Proposed follow-ups** (found here, not fixed; the `[wheel]` and `_terminate_fixture_pid` ones are in TASK-43103's notes):
- The shell in `test_console_terminal_lifetime.py` showed the developer's oh-my-zsh prompt under the private-profile HOME. Some zsh setting (likely `ZDOTDIR`) reaches it from the developer's environment, so the PTY tests are not fully isolated.
- `Tests/UI/test_console_archive_cancellation.py:50` calls `ChatScreen._submit_console_native_draft_observed`, which no longer exists (`grep -rn` finds it in no module under `tldw_chatbook/`). It is the same drift that `test_console_terminal_lifetime.py` had.
- Four `Tests/Backup_Recovery/test_mcp_recovery_review.py` nodes are red on dev, with identical ids at the base and head of this batch (covering runs above): `test_actual_rebackup_retains_fresh_and_historical_mcp_files`, `test_actual_unbound_fresh_root_never_selects_foreign_context`, `test_actual_next_restore_reviews_edited_fresh_definitions_and_retains_history` and `test_actual_captured_retained_mcp_destination_rejects_foreign_mapping`. Each fails on its child script's nonzero exit (`_run`'s `assert returncode == 0`).

**Files.** `Tests/Backup_Recovery/test_activation_mcp.py`, `Tests/integration/test_console_terminal_lifetime.py`, `backlog/docs/lessons-testing-evidence.md` (the startup-lease trap).

### Round 2 (2026-12-11): `[timeout]` fixed in the product; two regressions from #3920 fixed in the test

**Re-measured on dev 2bb0e6277d** (#3951 closed, #3920 merged). `[timeout]` alone still fails: `AssertionError: {'error': 'mcp_tool_timeout'}` (its old pre-TASK-38582 assertion). Both files, `-n 4`: 17 failed, 29 passed in 48.6 s. 16 of the 17 are `test_activation_mcp.py` nodes; on 12-03 only `[timeout]` was red there.

**New red 1 (test): the startup lease came back.** 14 nodes, `[cancel]` among them, failed on an `authority.maintenance(...)` that timed out. A probe of the `[success]` script found one live `StorageLease` in `storage_admission._startups`, and `tldw_chatbook.RAG_Search` newly imported during the run. An import hook traced the import: `_StdioJSONRPCConnection._send_message` → `MCP/tool_dispatch.require_tool_dispatch` → `Agents.mcp_tool_provider` → `tool_catalog` → `library_rag_tool_provider` → `library_local_rag_search_service` → `RAG_Search`, whose import-time `admit_startup()` re-enrolled the process. `request` passes a dispatch observation for every method, so this runs on `initialize` too. The import came from 3a6f692a46 (#3920). In the base worktree, `[success]`, `[nested]`, `[cancel]` and `[worker_timeout]` pass at the merge's first parent 417290fe5b; `[success]`, `[nested]` and `[cancel]` fail at the merge 1188295bde with the maintenance timeout, and `[worker_timeout]` fails there too (red 2). Round 1's lifecycle-only import-then-close did not cover these routes.

**New red 2 (test): `[worker_timeout]`** (`RuntimeError: Timed out after 0s`, at `entered.wait`). Deterministic since the same merge (passes at 417290fe5b, fails at 1188295bde). A probe measured 0.315 s from the hub call to the tool body, importing 108 `tldw_chatbook` modules on the first dispatch check, against the node's 0.2 s budget. In the app these modules are already loaded at boot.

**Fix for both (test only).** A shared `_ADMISSION_SETUP` imports `tldw_chatbook.Agents.mcp_tool_provider` and then closes the startup lease again; `_RETENTION` and `_TRANSPORT` use it. The lifecycle route's own import-then-close is removed as redundant. Result on the unchanged product: 1 failed (`[timeout]`), 44 passed in 28 s. `test_runtime_producer_settlement.py` builds its MCP scripts from `_TRANSPORT`. There, `test_local_upper_route_records_native_result_before_child_pause` had its own `import tldw_chatbook.RAG_Search` before its lease close. It asserted that close appears once, so with the shared setup `[approved]` failed (`assert 2 == 1`). That per-test insertion is removed because the shared setup now covers it. The file passes: 19 passed. At base, two of its nodes, `test_idle_established_mcp_child_exits_before_maintenance` and `test_ordinary_idle_mcp_resume_requires_explicit_connect`, fail on the same `AdmissionTimeout` in their maintenance; at head both pass.

**`[timeout]`: cause (product).** Unchanged from round 1. After a TASK-38582 deadline on a healthy transport, `_StdioJSONRPCConnection.request` raises `TimeoutError` at once. The call's guard exits and releases its recovery admission, while the server is still running the accepted call. A recovery maintenance from another process (a restore) can then start mid-call. The app's own runtime maintenance is not affected: it tears connected sessions down first.

**Fix (product), as ruled.**
- `Backup_Recovery/storage_admission.py`: new `retain_storage(lease)` adds one more owner token to the native hold a live lease already has. All of a process's leases share one refcounted hold per (pid, root). It makes no new admission decision. A fresh admission would not be safe: once a restore has called `register_pending`, `startup_permission` refuses new acquisitions, which is exactly when the hold matters.
- `MCP/activation.py`: new `retain_admission()` finds the current execution's leases (in the task or in its tool worker's context) and retains one.
- `MCP/client.py`: the deadline branch of `_StdioJSONRPCConnection.request`, which every TASK-38582 deadline goes through, calls the new `_retain_until_settled(future)`. That leaves the request pending (no pop, no cancel), so the late reply still resolves it. A task held on the connection keeps the token until the reply arrives. If the connection ends instead (`_reader_unavailable`), it waits for the child's actual exit, as the app's own maintenance does, then closes the token. A deadline never stops the server. The token is not a `producer_call` operation, so the app's runtime maintenance drains calls, tears the session down, and so frees it before its local pause drain.

**Test, red first.** `[timeout]` now asserts the ruled contract: `mcp_tool_timeout`; the server and session are kept; `assert_held()` (maintenance refused) while the call runs; after `release`, maintenance enters within its bounded poll (about 6 s), `finished` exists, and the session is still the same. The new `[timeout_closed]` pins the connection-end condition. Its stub ignores SIGTERM, and `_TERMINATE_TIMEOUT_SECONDS=.4`. After the deadline, `disconnect_from_server` fails the request; admission is still held while the child is alive after `terminate`, and released once the child has exited. `[cancel]` is unchanged.
- RED (unchanged product): `run.sh ... pytest -p no:xdist "...::test_mcp_established_request_settles_before_admission_release"` gave 2 failed, 1 passed. `[timeout]` and `[timeout_closed]` both failed at script line 149, the first `assert_held()` after the deadline: `AssertionError: transport lost native admission`.
- GREEN: 3 passed in 9.5 s (`[timeout]` 2.9 s, `[cancel]` 2.8 s, `[timeout_closed]` 3.3 s).
- Negative control 1 (the three product files restored from HEAD): same 2 failed, same line and message. Fix restored: green.
- Negative control 2 (only the wait for exit removed): `[timeout_closed]` failed at line 163, the `assert_held()` after `terminate`; `[timeout]` passed.
- Negative control 3 (a hold that never releases, reachable from the connection): both deadline routes failed at line 169, `admission outlived the timed-out call`. A first attempt that awaited an unreferenced future passed: GC collected the pending holder task and its `finally` released the token. So the holder is also kept in a set on the connection, `_retained_requests`.

**Covering runs.** Set A is 99 files: both AC#2 files, `test_runtime_producer_settlement.py`, every `Tests/MCP/test_*.py`, every test file that imports or patches `MCP.client` or `MCP.activation`, and the source scanners. Each run used `-n 4`, head against base 2bb0e6277d in a separate worktree.
- Base: 108 failed, 2445 passed. Head run 1: 82 failed, 2472 passed. Head run 2, after the settlement test fix: 88 failed, 2466 passed. Neither head run has a failure in `test_activation_mcp.py`; run 2 has none in `test_runtime_producer_settlement.py`.
- 61 ids in 15 files fail at base and in head run 1; 53 of them also fail in head run 2. The 8 that do not are all `test_streamable_http.py` nodes, which depend on test order (see below). Of the 61, six are in `test_mcp_recovery_review.py` (see below), and one is the terminal test.
- Head run 1 had 23 ids that failed only at head. Rerun alone at head, 20 passed. Of the other 3, `[approved]` was caused by my test change and is fixed above. The other two (`test_rag_search_tool.py::...::test_semantic_mode_rows_keep_real_score`, `test_server_media_db_path.py::test_media_db_path_is_not_the_old_cwd_relative_literal`) also fail at base when run alone.
- 17 ids failed in both head runs but not at base: 14 in `test_streamable_http.py` and 3 in `test_owned_mcp_tools.py`. All are HTTP transport tests; this change touches only the stdio deadline branch. A serial run of 8 files in a fixed order, the stdio deadline files first and then these two, gave 81 failed. With the three product files restored to base, the same command gave the same 81 ids. The two HTTP files alone at head: 129 passed. At base, `Tests/MCP/test_stdio_request_timeout.py` run before `test_server_request_and_batch_rules_are_profile_specific` in one process makes all 3 of its nodes fail. So these failures depend on test order, and the order dependency was already there at base; that order-dependent pollution is not addressed here.

**Tests/Architecture** (serial, `-p no:xdist --timeout=2400`): head and base each 1609 passed, 5 skipped, so no failure is head-only.

**Static checks.** `ruff check --select F` on the five touched `.py` files: all passed. `Tests/lint/ruff_gate.py`: rc 0, every rule at or below its baseline. The extended gate rules on `client.py` report only `B018` at line 214, which base reports too. Preflight: all derived-artifact checks passed.

**AC#2, still open.** Every node of `test_activation_mcp.py` passes at head. `Tests/integration/test_console_terminal_lifetime.py::test_posix_mounted_real_terminal_focus_input_and_navigation` still fails on this machine, at base and at head: the shell shows the developer's oh-my-zsh update prompt. The cause is in the product, not in a zsh setting. `Terminal/launch.py::_read_account_values` sets `HOME` from `pwd.getpwuid(os.getuid()).pw_dir`, the real account home rather than `$HOME`. `build_terminal_environment` uses it, because the test injects no `account_reader`. `_shell_choice` then starts zsh with `-l -i`, so the login shell reads the real home's startup files. Fixing that needs a decision about the terminal's HOME, which is outside this task's ruling.

**AC#4 (for the coordinator's lanes).** `[timeout]` is fixed, so it no longer needs to be deselected. The file has one new node, `[timeout_closed]` (about 3 s).

**Found here, not fixed.**
- `Tests/Backup_Recovery/test_mcp_recovery_review.py::test_actual_review_retains_accepted_native_lifetime[nested]` and `[worker_cancel]` fail at base and at head with `AdmissionTimeout`. The test builds its script from `_RETENTION` sliced from `import threading` onward, which skips `_ADMISSION_SETUP`. Its own setup closes the startup lease before the first dispatch check imports `RAG_Search`, so this is likely the same #3920 lease cause. That file belongs to TASK-45911.
- `require_tool_dispatch` runs on every stdio request, `initialize` and `tools/list` included, not only `tools/call`, so a process's first MCP send imports the Agents catalog (about 100 modules, 0.3 s here).
- A server that honours the client's `notifications/cancelled` may never reply. Its timed-out call then keeps the admission until the connection ends, which the ruling accepts. The HTTP transport has no late-reply path, so this change does not cover it.
- If the event loop itself is torn down while a timed-out call is still held (for example, `asyncio.run` cancelling leftover tasks), the holder task is cancelled and releases the token at once. The app's quit path disconnects local MCP sessions first (`app_lifecycle._disconnect_local_mcp_client`), so there the holder waits for the child to exit.
- `Tests/UI/test_console_archive_cancellation.py:50` still calls `ChatScreen._submit_console_native_draft_observed`; `grep -rn` finds no definition under `tldw_chatbook/` at 2bb0e6277d.

**Docs.** `Docs/Architecture/mcp-hub.md`, failure-behaviors table: the tool-timeout row now states the hold. `backlog/docs/lessons-testing-evidence.md`: the startup-lease entry records this recurrence.

**Files (round 2).** `tldw_chatbook/MCP/client.py`, `tldw_chatbook/MCP/activation.py`, `tldw_chatbook/Backup_Recovery/storage_admission.py`, `Tests/Backup_Recovery/test_activation_mcp.py`, `Tests/Backup_Recovery/test_runtime_producer_settlement.py`, `Docs/Architecture/mcp-hub.md`, `backlog/docs/lessons-testing-evidence.md`.

### Round 3 (2026-12-11): the terminal test no longer runs the real home's shell startup

**Ruling (coordinator).** The product is right: `Terminal/launch.py::_read_account_values` is the deliberate trusted current-account reader. The test was wrong to let the real account home reach its shell, so the fix is in the test only.

**Fix.** `test_posix_mounted_real_terminal_focus_input_and_navigation` monkeypatches `launch._read_account_values` (the app path passes no `account_reader`). The patch returns the real reader's values with `HOME` set to the private-profile child's `$HOME`. The POSIX reader returns only `HOME`, `USER`, `LOGNAME` and `SHELL`, and `build_terminal_environment` passes no other home-derived key (no `ZDOTDIR`), so `HOME` is the only override. The real account and the real shell choice (`zsh -l -i` here) are kept.

**Red/green on this machine, under `run.sh`.**
- Without the patch: 1 failed, `assert '"stdin_tty":true' in "[oh-my-zsh]Wouldyouliketoupdate?[Y/n]cd'…"`.
- With the patch: 1 passed in 19.2 s (call 17.3 s).

**AC#2.** Both files together (`-n 4`), run twice: 47 passed in 47.3 s, then 47 passed in 41.8 s. The slowest call was the terminal test (19.7 s, then 15.7 s); no node waits for its bound. AC#2 is ticked. AC#4 (lanes) is the coordinator's, so the status stays In Progress.

**Checks.** `ruff check --select F` on the test file: clean. `Tests/lint/ruff_gate.py`: rc 0.

**Files (round 3).** `Tests/integration/test_console_terminal_lifetime.py`.
