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

Stale tests (product change intended): the no-mode double's keyword lane; compact rows matched by full title; displayed text after a session switch; Prompts modal steps; Inspector rows with the rail open; modals on the top screen; the More menu's Copy all row; the recovered-media lookup before image specs (b5251e9a6e, 077e5bfa09); saved rows for Continue/Regenerate (ADR-286, 7970fbcada); the priced Queue label; a provider-refused send keeps its draft (ADR-230 PR3050, TASK-34601.1 AC#3); the fingerprint's appended fields (2706e0bcca); the mock DB attached before the runtime store binds it (task-15860); the provider-selection test run inside an event loop (71ddbecdbb); three library-activity tests on the bootstrap profile; four Canvas tests in test_console_message_controller.py that the file's new bootstrap_profile mark let run again (they failed on dev too): the card-handler events carry `_sender` and `control` as a Message built outside a pump does, since guard_transcript_action reads them (801a42f5e4), and the auto-open test runs its worker with auto-open allowed instead of closing it, since the open moved into that worker after a policy read (task-33081, 940a2e82b8).

Product fixes, each red without the fix: original-attempt previews, image view changes and fork-source transitions now advance the TASK-34958 transcript gate (c6d91555a4); the live-work card swap re-checks attachment after its removal awaits (MountError when the app exited mid-swap); a Stop warns "No active Console run to stop." unless the controller reports real work (`has_stoppable_work`: everything Stop acts on except session-attributed preparation reads, so an agent chat start before acceptance and a row still streaming on an idle run stay quiet), still cancels those reads and still refreshes after stopping (3e618d7119, 6554fae930); an image row toggled during a recovered-media lookup returns, because the finishing lookup re-requests a sync once it has left the running set, and only when the wanted selection differs from the one that lookup started with (bound with functools.partial), so a failing lookup is not re-requested in a loop; and only the row's Confirm (delete-confirm) deletes a message, so More > Delete on a stale arm re-arms it, with the transcript gate keyed on an arm revision so the re-arm repaints. Tests/Chat/test_console_stop_work_contract.py drives each real-work branch of stop_active_run (rules, Library search, pending continuation, received turn in the slot, hook review, received intents, ACCEPTED preparation, agent chat start, citation repair, native commit, streaming row); deleting each has_stoppable_work predicate in turn turns exactly its cases red. Because only Confirm deletes, the two tests that confirmed with a second plain Delete now send delete-confirm (test_recovered_media_messages ui_warning, test_console_message_controller, which also gets the bootstrap_profile mark so its tests reach the delete at all).

Why a stream task is not stoppable work: the Console warns "No active Console run to stop." whenever `not (stopped and work)`, so leaving a predicate out of has_stoppable_work can only add that warning, never hide one. A Stop whose only live work is a stream task with no streaming row (no STREAMING run, no ACCEPTED preparation, no reply in pre-provider setup) finds no reply to stop: stop_active_run cancels nothing and returns False, and the user is warned, as before. The predicate changed only the case where Stop cancelled just a preparation read: it reported work and skipped the warning while the stream task ran on untouched. test_a_stream_task_with_no_streaming_row_is_not_stoppable_work pins both cases and fails with the predicate restored; no other contract case does.

Cold skill trust: resolve_turn_configuration_snapshot refuses an empty trust slot with RecoveryRequired('console_capture_source_not_ready'), and a mounted Console fills that slot only during skill discovery, so an action taken before discovery finished (or after it failed) failed its worker. The capture cannot build the service itself: it is synchronous (sync readers such as the next-send price and the reasoning-prefill check call it) and the build awaits an off-loop keyring read. So the controller's async captures outside a send go through one method, capture_with_skill_trust, which publishes first, as a send does (TASK-41507): impersonate; a speculative voice attempt (_capture_and_resolve_turn_execution_context when given no configuration); a provider continuation's Resume; queue_prompt without a configuration; and the three sites that published by hand (the two summaries, a dispatch recovery's Retry), which moved onto it. The prompt mix-in preview (console_context_snapshot.build_context_snapshot, which the Inspector already published for) publishes itself before its capture, as the fleet wake and the setup probe already did. Each new site has a cold test in Tests/Chat/test_console_cold_skill_trust_captures.py, red without the fix (`[None] == ['built']`). Regenerate and edit-and-resend (current_mixin_configuration) and Continue, Retry and Resend (console_turn_resend's replay) keep their own publish, which runs before their mix-in capture. Audited with no gap: retry_dispatch_recovery's second capture follows _resolve_dispatch_retry_context's publish; _submit_draft_body's follows the submit's publish under the same condition; capture_turn_configuration_snapshot (the queue's and received dispatch's capture, compaction, plugin tests) succeeds on a cold slot; an agent's created chat, response-rule repair and hook currentness run inside a turn whose capture published; edit_queued_prompt is always given a configuration. The sync readers degrade instead of failing: they show their unavailable copy until discovery or any capture publishes. The controller ends at 29,251 lines (budget 29,253, not raised).

Waits: one 60 s wall-clock budget for the file's waits (a durable commit took 7-19 s at load ~115) and waits on the painted result where an awaited sync returns early while a pass is in flight. Review r2 (about 5% of nodes red at low load) traced each red to a step taken before the previous one landed: messages are selected only once the transcript has ingested them (_select_when_ingested, all 32 direct select_message sites); settings-return tests stage only after attach reconciliation's 0.15 s handoff-consumer timers have fired (_let_console_mount_consumers_run); the workspace tree fallback posts the row activation instead of pressing Enter on an unfocused tree; the rail helpers open the rail through the Console preference after its first rail sync; the delete test waits for its repaint before exiting (an exit mid-repaint mounted a dead empty state and then a second one: DuplicateIds); and the Ctrl+K switcher, tab, keyboard-selection and collapsed-status checks wait on their result. The Ctrl+K setups press the new-chat button instead of clicking it: the tab strip re-lays out as each tab lands, so a click at the old offset can miss.

Split: _send.py (73 tests), _messages.py (88), _workspace.py (61), _sessions.py (86), moved byte-for-byte; the old module keeps the shared harness that 180 other test files import (98 names). Its waits are now 60 s wall-clock and `_visible_text` skips text under hidden ancestors, which 29 external importers also see. All four run with four workers (run_light.PARALLEL_SUITES). Projected CI time at -n 4: about 1.8-3.5, 1.6-3.6, 1.3-2.6 and 1.6-2.9 minutes (serially 5.1-8.9 each); a PR touching one file selects only that file (about 23-25 minutes of smoke), and a change to the harness also selects all four (tier_policy HARNESS_SUITES), about 28-34 minutes. Projection method: CI per-test times of the 18 native chat flow tests that passed in the smoke job of run 49214598137 (--durations), matched to the same nodes' junit times in five all-green local -n 4 runs (three on the review-r2 head, one each on the review-r3 and review-r4 heads; the last at load 29-51); CI/local ratio = time-weighted (1.02-1.21) to 75th-percentile per-test (1.07-1.24); each file's summed local time x ratio = CI serial; divided by the local -n 4 speedup (3.72-3.87) or a pessimistic 2.5; plus the ~21-minute smoke base (28:31 minus the old file's 435 s). No lane, census or schedule names the four files yet.

Follow-ups, not fixed here: census enrollment of the four files; ConsoleTranscript._reconcile_rows's _mount_pending drops a row's tracking but leaves the widget in the DOM when a post-mount check fails (seen only when a mount lands after shutdown starts), so the next pass mounts a second copy (DuplicateIds).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
