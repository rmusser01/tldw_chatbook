---
id: TASK-46600
title: >-
  test_a_temporary_chats_send_shows_its_staged_sources_on_its_reply reads the
  staged-sources chip before it clears
status: To Do
assignee: []
created_date: '2026-12-13 02:24'
updated_date: '2026-12-13 19:46'
labels:
  - test-health
  - flaky-test
  - console
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The test is in `Tests/UI/test_console_staged_evidence_sessions.py`, whose waits were last tightened by TASK-45800 (9a46a7c99d). It failed once in CI on PR #4113, which touches no Console staged-evidence code. Priority is medium, not high: the failure has been seen once, it cost one retry, and a re-run on the same head passed.

- **Run:** head b664f25128, run 49020831392 attempt 2, job 150783973825 (UI Fast Lane (14)), 2026-12-12.
- **Assertion:** after the send, `_assert_nothing_staged(console, sent=2)` (`:395`) failed at `:229` with `assert 'Sources: 0' in 'Sources: 2'`. The strip checks just before it (`:226-228`) passed, so the strip had cleared. Only the header chip (`#console-sources-label`, which the Console control bar renders) still showed the two staged sources.
- **Evidence it is a flake:** in attempt 3 of the same run, the same lane (job 150799402092) passed on the same head b664f25128. This is the strongest evidence that the failure is not a defect in #4113.

**What a failure costs.** The merge queue does not re-run only the gate. `scripts/merge_queue.py` retries a failed required run with `rerun-failed-jobs`, so the failed UI lane runs again. One failure costs one retry, about 40 minutes of runner time in a starved queue. It can evict a PR only together with a second red in the retry: another lane, or this test failing again. #4113's eviction was not this test. Its retry gate (job 150810187573) failed at "Require selected dev smoke tests", because "Dev smoke and affected contracts" failed in both attempts (jobs 150783972962 and 150799400550).

**Where the fix points.** 9a46a7c99d fixed the same lag for the pre-send read: it added `await _sync_console_control_bar_now(console)` (`:386`) before `_assert_staged`. The post-send read at `:395` has no such sync, so it can read the chip before the control bar's post-send sync has rendered it.

**Local runs do not separate fixed from unfixed.** The file passed 3 of 3 runs on #4113's rebased head 3feea1bdb1 and 3 of 3 on #4105's rebased head 9852333e6f; each run also ran TASK-34000.30.19's file. Since the failure is rare, passing runs on today's code prove little; AC#4 asks for a forced delay that does.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The test waits for the post-send state it asserts (the chip clears and the reply footer appears) before reading it, with a bounded wait that names what it was waiting for on timeout
- [ ] #2 The file passes 20 consecutive runs on dev while two other pytest processes run alongside it
- [ ] #3 A negative control shows that the wait still fails when the chip never clears after a send
- [ ] #4 A forced delay of the header chip's post-send control-bar sync makes the unfixed test fail at `:229` with CI's message (`'Sources: 0' in 'Sources: 2'`), and the fixed test passes under the same delay
<!-- AC:END -->
