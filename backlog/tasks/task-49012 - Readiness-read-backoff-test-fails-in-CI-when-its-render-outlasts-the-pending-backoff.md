---
id: TASK-49012
title: Readiness read backoff test fails in CI when its render outlasts the pending backoff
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
- [x] #2 The test proves, without comparing times, that the pending backoff running out did not cause the render
- [x] #3 The test passes under each forced condition that broke it
- [x] #4 The test still fails when the TASK-38696 fix is undone, and when the read publishes no full sync
- [x] #5 It is recorded whether the application is at fault, and where that is fixed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Log the event chain after the read: cut, display check, refusal, new timer, render.
2. Force one fault at a time: a lock held during one display check, a 2 s read, a 2 s sync.
3. Pause the pending backoff timer in the test, so its running out cannot be what renders.
4. Run old and new tests under the same faults, then the three negative controls.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Test change only. The Console had a fault here. PR 4402 (TASK-48721) fixed it, and merged into dev on 2026-12-25 while this PR was open. This change removes the test's other weakness: it also failed whenever the read or the sync was slow.

**Cause (inferred for CI, reproduced locally).** The read's full sync did cut the pending 1.6 s backoff at once, as TASK-38696 requires. The sync that then ran met a config or storage lock that another thread held for an instant; the storage lock is the one forced here. Before PR 4402 that counted as one more consecutive refusal, so it waited the next backoff step, 3.2 s. The test compared the render time with the end of the first backoff, so it failed.

Event times after the read started, from a scratch probe, one fault forced at a time on dev b1fa51f79b, before PR 4402 (macOS; first runs at load 170-250, three held-lock runs repeated later at about 50):

| Forced fault | What happened | Rendered |
|---|---|---|
| none | cut at 0.02 s, no refusal | 0.09 s |
| storage lock held during one display check | cut at 0.007 s, refused at 0.016 s (refusal 5), new 3.2 s timer | 3.25 s in 3 of 4 runs |
| read 2 s slower | the backoff ran out first, then the read landed | 2.08 s |
| sync 2 s slower | cut at 0.02 s | 2.05 s |

CI measured 3.26 s. All three faults fail the old test on CI's line 1955. Of the three, only the held lock lands on CI's delay without choosing it. In the fourth probe run (8.28 s) a second refusal, not forced, added the next step, 5 s; the old test's own 8.43 s fits the same. Plain slowness would need a runner about 17 times slower than this loaded Mac to fail the old test at all, and about 36 times to reach 3.26 s. The same pattern failed the neighbouring `test_a_refused_full_sync_backs_off_and_renders_once_the_refusal_clears` on PR 4380 (job 160161846016): 5.36 s with 3.2 s pending, and the next step is 5 s. The CI logs record neither the refusal nor which lock was held, so for CI the cause is inferred from the timings.

**Fix.** The test pauses the pending backoff timer, so its running out cannot be what renders. The comparison of the render with the backoff's end is gone. The set-up and failure bounds stay: `_fresh_backoff`'s 0.3 s and 20 s, and the 30 s wait.

Two other routes to a render remain, as in the old test. If the read's sync is refused, a new timer replays it; the held-lock run passes this way. If the read itself fails or meets a busy lock, its 0.2 s retry asks for a sync, so with TASK-38696 undone a lock at that moment could give a false pass.

**Evidence** (old and new test under the same scratch-only plugin, not committed; except in the old test's first runs, its trace shows each fault fired).
- Lock held, slow read, slow sync: old test fails, new test passes.
- `cut_replay_backoff` made a no-op (TASK-38696 undone): new test fails, also together with the slow read.
- The read's publication dropped: new test fails.
- Repeated on dev 4588596edd, which has PR 4402. Lock held: the refusal count restarts at 1 and even the old test passes. That PR's `test_a_busy_lock_never_grows_the_refusal_backoff` pins this, so this test does not. Slow read and slow sync: the old test still fails, at 2.03 s and 2.09 s against its 1.6 s limit. The new test passes all three faults and fails all three negative controls.

**Left alone.** Three neighbours still compare a time with a backoff's end, so a very slow runner can still break them.
- `test_a_refused_full_sync_backs_off_and_renders_once_the_refusal_clears`. PR 4402 removed its lock failure. Keep its deadline: this test no longer notices if the cut swaps the pending wait for another one shorter than 30 s; that one does, if the new wait outlasts the old.
- `test_the_fleet_survivor_tick_does_not_cut_a_warm_up_backoff`
- `test_a_full_sync_asked_for_during_a_pause_runs_once_after_resume`

**Review.** Local review on Opus: nothing critical or important, eight minor findings, then five in the notes on a second pass, all fixed. The largest was a failure message that named a cause it had not established; the wait now fails plainly, as the neighbours' waits do.

**Files.** `Tests/UI/test_console_projection_reads_off_loop.py`, `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:NOTES:END -->
