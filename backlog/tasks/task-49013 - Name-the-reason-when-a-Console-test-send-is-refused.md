---
id: TASK-49013
title: Name the reason when a Console test send is refused
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-25 16:20'
labels:
  - tests
  - console
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_a_blocked_attempt_after_plain_path_turns_stays_on_its_turn_after_relaunch[turn-2-plain]` failed twice in UI Fast Lane (3) with `turn 1 did not reply`, on branches that do not touch it (jobs 160016751281 and 159791149690). The first send was refused within 0.4 s, and the test then waited 30 s for a reply that could not come. Neither log says why the send was refused, so the cause cannot be read from CI. The lane feeds the required check, so the failure blocks unrelated PRs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A send that is refused before admission, the way CI's was, fails in the test's send step and says why, with the traceback when an exception refused it
- [x] #2 A refusal on each send route is forced in a test, which shows the new failure message
- [x] #3 No limit is raised and no assertion is removed
- [ ] #4 The event that refuses the first send in CI is identified and fixed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the send stages in both CI logs, then force each start-up event that could overlap the first send.
2. Fix the cause if one is shown; otherwise make the failure say why the send was refused.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**The cause in CI is not found.** This change makes the next failure show the refusal: the traceback and the notice if preparing the send raised an error, otherwise only the notice. One notice can stand for several checks: `Draft, chat or hooks changed; Send again.` covers five. Whether a user can hit the same refusal is also not known, and neither is what the Console would tell them, because that depends on the refusal.

**What the logs show.** Both runs log `ui_dispatch` entered, then `refused` 360 to 399 ms after the action began, and no `ui_submit`. A send that is accepted on the ordinary route logs `ui_submit`, so the refusal came before admission. "Workspace activity is busy" is raised later and is not the cause. The same test order passes in other runs, and on a re-run of the same commit, so it does not fail every time.

**The change.** `_send` in `test_console_moonshot_reasoning_reply.py` ignored the refusal. It now fails on it, and records:

- every refusal the dispatcher returns on the ordinary route (CI's was one): the traceback and the notice if preparing the send raised an error, otherwise the notice alone;
- a preparation error (`RuntimeError` or `ValueError`) on the received route, before the turn is promoted.

Not recorded, among others: a send turned away before either route starts, a refusal in the received route's own intake (`receive_console_visible_intent`), a send handed to hook review, and on the received route a cancelled turn, any other kind of error, and the attachment refusal. A refusal after promotion is left out on purpose, because the trace pause these tests expect is one.

**One cause was forced, but nothing in the failing test triggers it.** Building the plugin service while a send on the ordinary route captures its configuration refuses that send (`console_snapshot_owner_changed`), and the test then fails with CI's message, `turn 1 did not reply`. The capture treats the first build of a service as a change of owner. On a fresh Console no display refresh builds it, and in an ordinary first send it is first built by the reply run, after acceptance. It is a separate defect and is not fixed here.

**Forced without a refusal** (macOS, load 75 to 170, scratch profile, on dev b1fa51f79b):

| Condition | Result |
|---|---|
| The emergency stop's arrival read not landed (one thing that puts a send on the ordinary route) | accepted |
| Skill trust not built, or built by discovery during the capture | accepted |
| The whole attach reconcile run inside the capture | accepted |
| The 0.2 s draft spend refresh during the capture (it ran during the capture in both sends traced) | accepted |
| 21 first sends with random delays of up to 0.8 or 1.5 s on background work, 14 of them on the ordinary route | accepted |
| The CI test order | passed |

PRs 4402 (merged 2026-12-25) and 4414 (open) do not cover this refusal.

**Checks** (macOS, load 74 to 190).
- New test, both routes: fails with the old `_send` (`DID NOT RAISE`), passes with the new one. It is left out of `scripts/ui_pr_gate_census.txt`, so the UI Fast Lane, which gates PRs to dev, does not run it; the full-directory runs (release qualification, nightly) select it. The tests in that list that use `_send` do run on PRs.
- The three files that use `_send`: 29 passed, 1 expected failure.
- An earlier version of the helper had three failures in these files, none of them a refused send. In two a database helper process had timed out (`HelperTimeoutError`); in the third the screen did not show the failure text in time. All three passed when run again.
- Preflight: one check could not run. The Canvas Mermaid check needs a Python patch version this Mac does not have.
<!-- SECTION:NOTES:END -->
