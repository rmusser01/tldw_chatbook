---
id: TASK-47790
title: Repair and split the native Console chat flow suite
status: Done
assignee: []
created_date: '2026-12-18 00:30'
labels:
  - console
  - tests
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/UI/test_console_native_chat_flow.py had drifted to about 289 of its 370 nodes red on dev, because no PR lane ran it, and any PR that touched it ran the whole file in dev smoke. Even repaired, the file needs about 22 minutes in CI, which takes the 40-minute smoke job past its limit. The suite should be green again, find the Console regressions it was hiding, and be split so a change to one area runs only that area's tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The suite's tests that were red on dev pass, apart from intermittents recorded here as follow-ups.
- [x] #2 Console regressions the suite exposed are fixed in the product, each with a test that fails without the fix.
- [x] #3 A Stop pressed with no run or send warns "No active Console run to stop." even when it cancels an in-flight read, and a Stop during a send's preparation stops that send without the warning.
- [x] #4 The suite is split by area with every test node kept unchanged, and a PR that changes one area's tests runs only that file in dev smoke, an estimated 8 minutes or less in CI.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Group the dev reds by cause; for each, find the commit that changed the behaviour and decide stale test or product regression.
2. Fix product regressions at their root with the test as the red; update stale tests to the intended behaviour without loosening them.
3. Replace single pauses and iteration-count waits with waits on the painted result under one wall-clock budget.
4. Make the stale-Stop warning follow run state rather than whether Stop cancelled anything.
5. Split the file into four area files by plain moves; keep the shared harness at the old path for its importers.
6. Run the split files twice at -n 4, Tests/CI, ruff, preflight and the size ratchets; predict each split file's light-tier selection.
ADR required: no
Reason: Test repair, bug fixes inside existing decisions, and a test-file split.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The repair commits were written during PR #4115's burn-down and keep TASK-27017 in their subjects; this task tracks them.

Stale tests (product change intended): the no-mode double's keyword lane; compact rows matched by full title; displayed text after a session switch; Prompts modal steps; Inspector rows with the rail open; modals on the top screen; the More menu's Copy all row; the recovered-media lookup before image specs (b5251e9a6e, 077e5bfa09); saved rows for Continue/Regenerate (ADR-286, 7970fbcada); the priced Queue label; a provider-refused send keeps its draft (ADR-230 PR3050, TASK-34601.1 AC#3); the fingerprint's appended fields (2706e0bcca); the mock DB attached before the runtime store binds it (task-15860); the provider-selection test run inside an event loop (71ddbecdbb); three library-activity tests on the bootstrap profile.

Product fixes, each red without the fix: original-attempt previews, image view changes and fork-source transitions now advance the TASK-34958 transcript gate (c6d91555a4); the live-work card swap re-checks attachment after its removal awaits (MountError when the app exited mid-swap); a Stop warns "No active Console run to stop." unless the controller reports real work (`has_stoppable_work`: everything Stop acts on except session-attributed preparation reads, so an agent chat start before acceptance and a row still streaming on an idle run stay quiet), still cancels those reads and still refreshes after stopping (3e618d7119, 6554fae930); an image row toggled during a recovered-media lookup returns, because the finishing lookup re-requests a sync once it has left the running set, and only when the wanted selection differs from the one that lookup started with (bound with functools.partial), so a failing lookup is not re-requested in a loop; and only the row's Confirm (delete-confirm) deletes a message, so More > Delete on a stale arm re-arms it, with the transcript gate keyed on an arm revision so the re-arm repaints. Tests/Chat/test_console_stop_work_contract.py drives each real-work branch of stop_active_run (rules, Library search, pending continuation, received turn in the slot, hook review, received intents, ACCEPTED preparation, agent chat start, citation repair, native commit, streaming row); deleting each has_stoppable_work predicate in turn turns exactly its cases red. The stream-task predicate turned nothing red (no Stop branch acts on a stream task alone) and was removed: it let a Stop that only cancelled a read skip its warning. Regenerate and edit-and-resend publish the skill trust service before capturing, as a send does (TASK-41507): taken before the Console's skill discovery finished, their capture raised RecoveryRequired('console_capture_source_not_ready') and failed the worker; the capture now lives in console_configuration_preparation.current_mixin_configuration because the controller is at its size ratchet. Continue, Retry and Resend (console_turn_resend's replay, one seam) and the two summaries (summarize_span_as_note, _manual_summary_planning) had the same gap and publish it too. Because only Confirm deletes, the two tests that confirmed with a second plain Delete now send delete-confirm (test_recovered_media_messages ui_warning, test_console_message_controller, which also gets the bootstrap_profile mark so its tests reach the delete at all).

Waits: one 60 s wall-clock budget for the file's waits (a durable commit took 7-19 s at load ~115) and waits on the painted result where an awaited sync returns early while a pass is in flight. Review r2 (about 5% of nodes red at low load) traced each red to a step taken before the previous one landed: messages are selected only once the transcript has ingested them (_select_when_ingested, all 32 direct select_message sites); settings-return tests stage only after attach reconciliation's 0.15 s handoff-consumer timers have fired (_let_console_mount_consumers_run); the workspace tree fallback posts the row activation instead of pressing Enter on an unfocused tree; the rail helpers open the rail through the Console preference after its first rail sync; the delete test waits for its repaint before exiting (an exit mid-repaint mounted a dead empty state and then a second one: DuplicateIds); and the Ctrl+K switcher, tab, keyboard-selection and collapsed-status checks wait on their result. The Ctrl+K setups press the new-chat button instead of clicking it: the tab strip re-lays out as each tab lands, so a click at the old offset can miss.

Split: _send.py (73 tests), _messages.py (88), _workspace.py (61), _sessions.py (86), moved byte-for-byte; the old module keeps the shared harness that 180 other test files import (98 names). Its waits are now 60 s wall-clock and `_visible_text` skips text under hidden ancestors, which 29 external importers also see. All four run with four workers (run_light.PARALLEL_SUITES). Projected CI time at -n 4: about 2-3.5, 1.6-2.8, 1.3-2.4 and 1.6-2.9 minutes (serially 5.1-8.8 each); a PR touching one file selects only that file (about 23-25 minutes of smoke), and a change to the harness also selects all four (tier_policy HARNESS_SUITES), about 28-33 minutes. Projection method: CI per-test times of the 18 native chat flow tests that passed in the smoke job of run 49214598137 (--durations), matched to the same nodes' junit times in three all-green local -n 4 runs on the final head; CI/local ratio = time-weighted (1.02-1.08) to 75th-percentile per-test (1.07-1.19); each file's summed local time x ratio = CI serial; divided by the local -n 4 speedup (3.72-3.87) or a pessimistic 2.5; plus the ~21-minute smoke base (28:31 minus the old file's 435 s). No lane, census or schedule names the four files yet.

Follow-ups, not fixed here: census enrollment of the four files; ConsoleTranscript._reconcile_rows's _mount_pending drops a row's tracking but leaves the widget in the DOM when a post-mount check fails (seen only when a mount lands after shutdown starts), so the next pass mounts a second copy (DuplicateIds); four Canvas tests in test_console_message_controller.py, hidden until now behind the profile trap, fail on dev d0ba78b6bb too (synthetic events without _sender; an auto-open worker the test closes before it opens); the controller's other configuration captures (queue_prompt, retry_dispatch_recovery, provider continuations and others) were not audited for the cold-trust gap.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
