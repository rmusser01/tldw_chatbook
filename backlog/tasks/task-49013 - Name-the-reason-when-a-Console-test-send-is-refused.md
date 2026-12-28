---
id: TASK-49013
title: Name the reason when a Console test send is refused
status: Done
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
- [x] #4 The event that refuses the first send in CI is identified and fixed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the send stages in both CI logs, then force each start-up event that could overlap the first send.
2. Fix the cause if one is shown; otherwise make the failure say why the send was refused.
3. Once CI names the check that refused (2026-12-28), find what trips it (the MCP permission store was built while the first send was being prepared) and show it in a test. Then build that store at start-up, so it cannot appear during a send. If a permission source does appear late, the send is still refused.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**The cause in CI is found (2026-12-28).** The first CI failure since this task's message was added (job 161589306128, on PR 4544) names the check that refused: `mcp_source_selection_changed`, raised by `_CapturedSources.require_current` in `MCP/console_snapshot.py`.

- A Send pins the MCP stores it will use. The app built the permission store only when something first read it. If another reader came first while a Send was being prepared, the slot went from empty to a store, and the Send was refused.
- The first reader was the Console's access display, which polls every 0.5 s, in all five traced runs of the failing test and in a live run of the app. Any other reader could do the same.
- Forcing that read, and the ordinary route that CI's send took, refuses the first send of the same test with the same ten frames as the CI job. The Console says "Local data could not be checked, so nothing was sent.", the draft stays, and a second press is accepted.
- A user can hardly meet this. In a live run on dev at load 53, the store was there 0.7 s after the Console appeared, and from then on this cannot happen. With both early readers put off (the display's read until the first message was being prepared, the workspace set-up timer for longer), the app on dev refused the message at the same line. The fixed app sent it.
- The same check also refuses after a settings save. In the run traced without forcing anything, settings were saved only after the reply, so that is not the likely cause.
- Not shown: which reader it was on GitHub, and whether the two logs of 2026-12-25 are the same refusal, because they do not say why the send was refused. It is likely.

**The fix.** `app_service_wiring.py` builds the permission store at start-up, right after the service that owns it. The checks that refuse a changed source stay as they are. If a permission store does appear late, the Send is still refused, because late permission sources must not inherit its admission (`Docs/Architecture/agent-runtime.md`). An unusable file, for example a link, does not stop start-up: a warning is logged, the slot stays empty, and the next reader gets the error, as before.

One assertion was turned round: `test_turn_sources_prove_a_bound_store_and_select_an_unbound_ones_permissions` checked that the slot is empty after start-up. It now checks that it is filled, and then empties it by hand to cover a failed build.

The two new tests are skipped where stores stay unbound (Windows). There a Send never compares them, and a link is not refused.

**Checks of the fix.**
- The first-read test fails on unchanged code with `mcp_source_selection_changed`, at the same line as CI. The unusable-file test fails without the `except`.
- The CI test, with the store's first build held until the first send was being prepared, was refused on unchanged code and passes with the fix.
- Four tests in `Tests/Backup_Recovery` are red with and without the fix (three cases of `test_actual_review_retries_interruption_after_fresh_files_before_bindings`, and `test_mounted_restored_mcp_root_review[cancel_accepted]`): their stand-ins for `_flush_private_tree` do not accept `_custody`.

Two related gaps are left alone:
- The MCP call log is also built on first use, and a run's tool catalog pins it. The log would have to be built by something else, such as the MCP hub's Audit view, at that very moment. It would affect a run that has already started, not the refusal of a Send. Not observed.
- Building the plugin service during a send (below) is a separate defect.

**The first change (2026-12-25)** makes a failure show the refusal: the traceback and the notice if preparing the send raised an error, otherwise only the notice. One notice can stand for several checks: `Draft, chat or hooks changed; Send again.` covers five. Everything below is about that change.

**What the logs of 2026-12-25 show.** Both runs log `ui_dispatch` entered, then `refused` 360 to 399 ms after the action began, and no `ui_submit`. A send that is accepted on the ordinary route logs `ui_submit`, so the refusal came before admission. "Workspace activity is busy" is raised later and is not the cause. The same test order passes in other runs, and on a re-run of the same commit, so it does not fail every time.

**What it changed.** `_send` in `test_console_moonshot_reasoning_reply.py` ignored the refusal. It now fails on it, and records:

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
