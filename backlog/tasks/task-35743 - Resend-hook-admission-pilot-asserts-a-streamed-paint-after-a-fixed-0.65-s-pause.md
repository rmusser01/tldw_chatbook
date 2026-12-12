---
id: TASK-35743
title: >-
  Resend hook-admission pilot asserts a streamed paint after a fixed 0.65 s
  pause
status: Done
assignee: []
created_date: '2026-10-20 05:34'
labels:
  - console
  - tests
  - flaky
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/UI/test_console_turn_resend_ui.py::test_resend_poll_survives_initial_hook_admission_read runs in a required lane: the file is in scripts/ui_pr_gate_census.txt. After its resend starts streaming, the test waits a fixed pilot.pause(0.65) and then asserts that 'probe incremental reply' is visible. On a loaded host the reply reaches the store but is not painted yet.

Found under TASK-35660. On 2026-10-19 the file was run once on the rebased TASK-35660 branch at host load 43-52 (macOS, plain command). This test failed in its private-profile child with "assert 'probe incremental reply' in ...", while the visible text still showed the run as Running / Preparing... / Stop. The store assertion just before it passed. Run alone at load 47-58, it then passed 4 of 4 on the branch and 4 of 4 on dev 8136af6f6f, alternating. Before the rebase it was red on both trees in a whole-file run at load ~100. TASK-35660 changes only what happens before the press, so this wait is not something that branch changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test waits for the streamed reply to be painted with a bounded condition wait, not a fixed pause, and fails naming what was visible if it never is
- [x] #2 With the poll's paint of the streamed reply disabled (scratch mutation), the test still fails
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the fixed `pilot.pause(0.65)` before the paint assertion is still on origin/dev.
2. Replace it with an existing bounded wait on the painted text (`_wait_for_visible_text`, the same `_visible_text` read), bounded by the file's loaded-host constant for poll-pilot waits, and on timeout add the poll's state to the helper's visible-text message; keep the store assertion after it.
3. Evidence: scratch mutations in the transcript's `sync_message` (the streamed reply applied 1.5 s late; never applied), and repeated runs of the old and new test, alone and beside a second pytest process.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The fixed `pilot.pause(0.65)` before the paint assertion is replaced with the existing `_wait_for_visible_text` helper (`Tests/UI/test_product_maturity_gate1_core_loop_screen_adaptation.py`), bounded by this file's `_LOADED_HOST_WAIT_S` (60 s, its documented bound for poll-pilot waits). On timeout the helper's "Timed out waiting for 'probe incremental reply'. Visible text: ..." message is re-raised with the poll state the old assertion printed (run state, poll timer, sync in progress/requested, in-flight runs, custodied turns). The store assertion now runs after the wait. Test-only change: `Tests/UI/test_console_turn_resend_ui.py` (the now-unused `_visible_text` import is dropped).

Verified on origin/dev 647f3e6484 (Windows, private-profile runner, 2026-12-11; other sessions kept the host at 50-77 % CPU):

- Mutations, scratch only, in `ConsoleTranscript.sync_message` (`tldw_chatbook/Widgets/Console/console_transcript.py`). The streamed reply applied 1.5 s after first seen: the old test failed at its paint assertion on all 3 runs that reached it (run state STREAMING); the new test passed all 4 (2 with an earlier attempts-based draft of the wait, 2 with the final helper). The reply never applied (AC#2): the final test failed at the new wait after its 60 s bound with "Timed out waiting for 'probe incremental reply'. Visible text: ... Poll state: (ConsoleRunState(status=STREAMING ...), True, True, False, 1, False)"; the draft failed there too. Other mutation runs stopped earlier, at the unchanged `_wait_for_text(..., "llama.cpp stream failed")` (80 x 0.05 s).
- Repeats, 10 runs of each version per condition, alternating old and new:
  - Real files, beside a second pytest process: new 4 passed, 6 stopped at that first wait; old 5 passed, 5 stopped there.
  - Real files, alone: 20 of 20 stopped at that first wait, so none reached the changed step.
  - With that first wait given 1200 attempts in scratch copies of both versions (evidence harness only, not committed). Alone: new 9 passed, 1 failed at the unchanged `asyncio.wait_for(gateway.streaming.wait(), 5)`; old 10 passed. Two processes at once (5+5 each): new 10 passed; old 9 passed, 1 failed at that same streaming wait.
  - Every run in these repeats that reached the changed step passed: new 23 of 23, old 24 of 24. The unpatched race did not show on this host, so the mutation is the fail-then-pass evidence.
- Whole file once (`-n 2`): 16 passed, 2 failed. `test_transcript_resend_retains_failed_rows_until_connection_is_ready` (unchanged) stopped at its own 80-attempt "llama.cpp stream failed" wait, and did so again run alone. This test failed at the new wait after 60 s: the reply was never painted, with poll state (STREAMING, timer set, sync in progress, no sync requested, 1 in flight, no custodied turns). The old 0.65 s check would have failed that run too. Rerun alone 3 times: 2 passed, 1 stopped at the first wait. A poll sync that stays in progress for 60 s is not explained here; see the follow-up below.
- Pre-existing waits that fail first under load, not changed here: the 80-attempt "llama.cpp stream failed" wait and the 5 s `gateway.streaming` wait.
- Follow-up (not filed): find out what kept a poll sync in progress for 60 s in that whole-file run.

Commands: `python -I -B run_private.py <worktree> <old copy> <new file> ... -k test_resend_poll_survives_initial_hook_admission_read --keep-duplicates -p no:randomly -rA`; ruff gate (0.16.6) passed.
<!-- SECTION:NOTES:END -->
