---
id: TASK-49012
title: Readiness read backoff test fails in CI when another thread holds the storage lock
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 08:50'
labels:
  - tests
  - console
  - flake
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_console_projection_reads_off_loop.py::test_a_successful_readiness_read_during_a_backoff_renders_at_once` failed in UI Fast Lane (6) of PR 4148, which does not touch the Console (run 51692560698, job 159817162629): "the published read rendered 3.26 s after it started, after its pending 1.6 s backoff had run out". It guards TASK-38696: a full sync published during a refused warm-up's backoff must not wait for that backoff. A random failure blocks unrelated PRs, and it left open whether the Console itself had stalled.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause is stated with evidence and reproduced by forcing it, failing on the same line as CI
- [x] #2 The test proves without a wall-clock limit that the published read caused the render, not the backoff's replay
- [x] #3 The test passes under each forced condition that broke it
- [x] #4 The test still fails when the TASK-38696 fix is undone, and when the read publishes no full sync
- [x] #5 It is recorded whether the application is at fault, and where that is fixed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Log the event chain after the read: cut, display check, refusal, new timer, render.
2. Force one fault at a time: a lock held during one display check, a 2 s read, a 2 s sync.
3. Pause the pending backoff timer in the test, so only the read's own full sync can render.
4. Run old and new tests under the same faults, then the two negative controls.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Test change only. The Console had a fault here. PR 4402 (TASK-48721) fixed it, and merged into dev on 2026-12-25 while this PR was open. This change removes the test's other weakness: it also failed whenever the read or the sync was slow.

**Cause.** The read's full sync did cut the pending 1.6 s backoff at once, as TASK-38696 requires. The sync that then ran met the storage lock held by another thread for an instant. Before PR 4402 that counted as one more consecutive refusal, so it waited the next backoff step, 3.2 s. The test compared the render time with the end of the first backoff, so it failed.

Event times after the read started, one fault forced at a time on dev b1fa51f79b, before PR 4402 (macOS, load 170-250):

| Forced fault | What happened | Rendered |
|---|---|---|
| none | cut at 0.02 s, no refusal | 0.09 s |
| storage lock held during one display check | cut at 0.007 s, refused at 0.016 s (refusal 5), new 3.2 s timer | 3.25 s |
| read 2 s slower | the backoff ran out first, then the read landed | 2.08 s |
| sync 2 s slower | cut at 0.02 s | 2.05 s |

CI measured 3.26 s. All three faults fail the old test on CI's line 1955. Only the held lock also gives CI's delay, and plain slowness would need a runner about 17 times slower than this loaded Mac. The same pattern failed the neighbouring `test_a_refused_full_sync_backs_off_and_renders_once_the_refusal_clears` on PR 4380 (job 160161846016): 5.36 s with 3.2 s pending, and the next step is 5 s. The CI logs do not record the refusal itself, so for CI this is inferred from the timings.

**Fix.** The test pauses the pending backoff timer. It can then never run out, so only the read's own full sync can render, however slow the machine is. The time limit is gone. The 30 s wait stays as the failure path, with a message that names the cause.

**Evidence** (old and new test under the same scratch-only plugin, not committed; its trace shows each fault fired).
- Lock held, slow read, slow sync: old test fails, new test passes.
- `cut_replay_backoff` made a no-op (TASK-38696 undone): new test fails, also together with the slow read.
- The read's publication dropped: new test fails, so nothing else renders in its place.
- Repeated on dev 4588596edd, which has PR 4402. Lock held: the refusal count restarts at 1 and even the old test passes. That PR's `test_a_busy_lock_never_grows_the_refusal_backoff` pins this, so this test does not. Slow read and slow sync: the old test still fails, at 2.03 s and 2.09 s against its 1.6 s limit. The new test passes all three faults and fails all three negative controls.

**Left alone.** `test_a_refused_full_sync_backs_off_and_renders_once_the_refusal_clears` still has the same time limit. PR 4402 removed its lock failure, but a very slow runner can still break it.

**Files.** `Tests/UI/test_console_projection_reads_off_loop.py`, `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:NOTES:END -->
