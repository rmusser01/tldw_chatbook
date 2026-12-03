---
id: TASK-43105
title: Five native process tests are red on dev and one hangs three minutes every run
status: In Progress
assignee:
  - '@claude'
created_date: '2026-11-29 12:35'
updated_date: '2026-12-03 21:10'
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
- [ ] #2 Every node of the two files passes, and a fixed product defect is shown red first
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
- `asyncio_run_shutdown` drops the 0.05 s deadline, so `asyncio.run`'s own cancellation starts the settlement it observes.
- The terminal test runs under `@private_profile_test`. It builds its app with `_build_console_send_test_app()` (agent runtime off, file-backed stores) and sends through the composer and the Send button. Its text checks ignore whitespace.

**Red/green.** All five were red at the base with the command above. Head: the six `real_stdio` / `failed_termination` / `asyncio_run_shutdown` nodes pass (6 passed in 14.7 s; `failed_termination` 4.5 s, down from 180.7 s), and the terminal test passes (1 passed in 30 s). Negative control: with `_settle_failed_request` temporarily returning at once (product edit, reverted), both retargeted nodes are red. `failed_termination` fails at its 5 s bound and does not hang, and `asyncio_run_shutdown` fails with `['maintenance entered with active child']`.

**Covering runs** (`-n 4`, failing ids compared): `test_activation_mcp.py`, `test_console_terminal_lifetime.py`, plus `test_runtime_producer_settlement.py` (it reuses `_TRANSPORT`) and `test_mcp_recovery_review.py` (it imports this module). Head: 5 failed, 89 passed in 122 s. Base: 9 failed, 85 passed in 235 s. No id fails on head only. The four fixed here fail on base only. The other five fail on both:
- `[timeout]` (open, below);
- four `test_mcp_recovery_review.py::test_actual_*` nodes, untouched here.

No node waited for its bound at head; the slowest call in these files was 31 s.

**Open: `[timeout]`, AC#2 not met.** The product, not the test, breaks the invariant this node pins. After a wire deadline the accepted call is still running on a live server, yet MCP admission is already released (probe above). Two contracts meet here. TASK-38582 says a deadline keeps the session. This file says an accepted effect keeps admission until the child settles. Choosing between them is a product decision, outside a test task:
- (a) Keep the abandoned request's admission until its late reply or the transport's end. The caller still gets `mcp_tool_timeout` at once. This needs a holder outside the caller's task, because `execution` leases belong to their (pid, thread, task) and cannot be lent to a copied context. It is a design change in `MCP/client.py`.
- (b) Accept that a call past its wire deadline is outside recovery admission. Retarget the node to assert `mcp_tool_timeout`, the kept session and the free admission, and record that gap in a decision.

The node is left as it is, red in about 7 s with no hang, until one is chosen.

**AC#4.** No pull-request lane runs either file. Lane files are not edited here; both files are listed for the coordinator under "Lane entries needed".

**Files.** `Tests/Backup_Recovery/test_activation_mcp.py`, `Tests/integration/test_console_terminal_lifetime.py`, `backlog/docs/lessons-testing-evidence.md` (the startup-lease trap).
