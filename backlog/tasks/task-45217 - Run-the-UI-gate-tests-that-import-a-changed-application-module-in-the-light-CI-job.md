---
id: TASK-45217
title: >-
  Run the UI-gate tests that import a changed application module in the light CI
  job
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-04T21:04:00Z'
updated_date: '2026-12-05T20:40:00Z'
labels:
  - ci
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR 3878 (merged 2026-12-03) changed `tldw_chatbook/Study_Interop/server_study_service.py`. Its CI skipped the UI Fast Lane, because the change held no UI source, and its light job ran only the smoke set and the pull request's two test files. `Tests/UI/test_study_flashcards_real_service_contract.py` is in the UI pull request gate (`scripts/ui_pr_gate_census.txt`) and imports that module. No job ran it, the change turned it red, and the red sat on dev and failed the UI Fast Lane of later, unrelated pull requests until dev repaired the test's fake (PR 3899, 2026-12-05).

The UI lane protects the gated tests only against changes to UI source. A gated test that imports other application code has no protection on the pull request that changes that code. This task measures how often that happens, costs the ways to close it, and delivers the cheapest one that would have caught PR 3878. The owner is short of CI runner capacity, so any added CI work has to come with its measured cost.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The selector rule that kept PR 3878's CI from running the gated Study contract test is named from the code and from that run's logs
- [x] #2 The gap is measured over the pull requests merged into dev from 2026-11-20 to 2026-12-04: how many changed an application module that a UI-gate test file imports directly while their run executed none of those files, with the counting method and what was not counted
- [x] #3 Each candidate fix is costed in added files and seconds per pull request over the same pull requests (median and worst case), from the UI lane's recorded seconds and real light-job times, with whether it catches PR 3878
- [x] #4 A dev pull request that changes an application module without UI source runs, in the light job, UI-gate test files that import the module, within a fixed budget of recorded seconds, and the plan's reason says how many ran
- [x] #5 The change of PR 3878 selects Tests/UI/test_study_flashcards_real_service_contract.py on the real tree, pinned by a test
- [x] #6 A change with UI source, a tree without a UI gate and a tree whose recording cannot be read select what they selected before
- [x] #7 No required check, time cap or file cap is changed, and no job is added
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the incident: read PR 3878's plan from its CI preflight log, name the selector rule that left the gated test out, and check the nightlies before and after the merge.
2. Measure the gap: for every pull request merged into dev from 2026-11-20 to 2026-12-04, take its own diff, find the gated test files that import each changed module at its merge commit, and compare with what its run executed (the logged plan and the jobs that ran).
3. Cost the candidates from the UI lane's recorded seconds and from per-file wall times in real light jobs: every gated importer, the selector's existing file caps, a seconds budget, the whole UI lane, and no change.
4. Implement the cheapest candidate that catches PR 3878 in scripts/ci/tier_policy.py, with tests in Tests/CI/test_tiered_ci.py and a negative control for each rule.
5. Replay the new selector on every merged tree of the window, validate the replay against the plans CI logged, and read the added files and seconds per pull request.
6. Update scripts/ci/README.md and ADR-366, run Tests/CI and preflight, and open a draft pull request that says what was and was not verified.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The light job now runs, within a 120 s budget, the UI-gate test files that import a changed application module. The measurements behind it are below. No required check, time cap or file cap changed, and no job was added. Criteria 4 to 6 are ticked since the new tests passed on Linux in the pull request's first ready run (below). The owner took the rule at 120 s on 2026-12-05 (their answer, relayed by a sibling session), and asked for the conflict with dev to be resolved by a rebase. A review by a fresh agent on 2026-12-05 (Qodo had not reviewed the rebased head) found that a census file with an entry the recording has not timed was charged the lane's 6 s guess, and so picked first; such a file is now never added this way, and the figures below are from a new replay. The task stays In Progress until the pull request merges. Selector change in `scripts/ci/tier_policy.py`, tests in `Tests/CI/test_tiered_ci.py`, rule recorded in `scripts/ci/README.md` and as an amendment to ADR-366.

**1. The incident, from the code and the logs.**
- PR 3878's "CI preflight" job (run 47012632624, attempt 2, job 143934171919) printed its plan: `"full": false`, `"ui": false`, `"ui_reason": "No UI source change"`, and five targets: the three smoke files and the PR's own `Tests/Study_Interop/test_study_scope_service.py` and `test_typed_quiz_and_deck_contract.py`. "UI Fast Lane" was `skipped`; "Dev smoke and affected contracts" passed.
- The rule: in `select_changes`, a changed path outside `Tests/` got no dependents at all (`elif not path.startswith("Tests/"): continue`, "docs, backlog, census files and other sources: smoke only"). An added or modified `tldw_chatbook/` module ran only its `SUBSYSTEM_TESTS` smoke nodes, and `tldw_chatbook/Study_Interop/` has none. Only a removed module ran its importers (TASK-43230). And `ui_lane` runs the census only for a path under `UI_SOURCE_PREFIXES` (`tldw_chatbook/UI/`, `Widgets/`, `css/`).
- `Tests/UI/test_study_flashcards_real_service_contract.py` is a census entry and imports `tldw_chatbook.Study_Interop.server_study_service` and `study_scope_service`, both changed by the PR. It is the only census file that imports either.
- Nightly on dev, UI lane in hybrid mode: on 2026-12-02 (run 46851863567, dev dd853d98f3, before the merge) the node ran and passed. On 2026-12-03 (run 47078066782, dev 8915d6bede) and 2026-12-04 (run 47332553567, dev 467160a2de) it failed in its stream and again in its serial re-run (`TypeError` from `_FakeServerFlashcardsClient`). In those three nightlies it is the only node that failed a serial re-run. 8 of their 72 streams stopped at their deadline, so the tests those streams had not reached were not observed.
- What it cost: of the 347 pull-request runs of the workflow created from the merge (2026-12-03 02:06 UTC) to 2026-12-04 21:03 UTC, 125 ran the UI lane, and 55 of those (53 heads) have the node as `FAILED` in a UI shard's log. In 21 of the 55 it was the only failed UI node; those 21 runs spent 11,669 UI runner-minutes, re-run attempts included. A re-run attempt carries GitHub's copy of each job that succeeded before, with the same start and end times; each copy is counted once (counted with the copies, the first version of these notes said 13,187). Dev repaired the test's fake in 2562983ef5 (PR 3899, merged 2026-12-05); TASK-45071 (PR 3998) was opened for the same repair.

**2. The size of the gap.** Counted over the 225 pull requests merged into dev from 2026-11-20 02:32 UTC to 2026-12-04 20:10 UTC.
- How: for each PR, its own change is `git diff --no-renames --name-status M^1 M` at its merge commit M. A "product module" is an added or modified `tldw_chatbook/**/*.py`. A "gated test file" is a file named in `scripts/ui_pr_gate_census.txt` at M. "Imports directly" is an AST pass over each gated file at M: `import a.b`, `from a.b import x`, or `from a import b`, at any depth of the file. What the run executed comes from the plan its "CI preflight" job logged (all 225 logs parsed) and from the jobs API: every census file when the UI lane's shards all ran, otherwise the light job's targets. Each PR has one Derived Artifacts run on its final head; every attempt of it was read.
- Three policies were in force in the window, so the count is split by the plan each run logged:

| Plan the run logged | PRs | Changed a product module | ...that a gated file imports directly | Ran none of those files | Ran some | Ran all |
|---|---|---|---|---|---|---|
| Full run (2026-11-20 to 2026-11-29) | 117 | 82 | 67 | 0 | 0 | 66 |
| Light, before TASK-43230 (2026-11-24 to 2026-11-29) | 32 | 20 | 14 | 8 | 4 | 2 |
| Light under TASK-43230, today's policy (2026-11-29 22:35 UTC on) | 76 | 54 | 39 | 24 | 4 | 10 |
| All | 225 | 156 | 120 | 32 | 8 | 78 |

- Under today's policy: 24 of 76 merged PRs (32%), or 24 of the 39 that changed such a module. They missed 276 file runs in all: a median of 2 files a PR, at most 63. The 24 are PRs 3812, 3816, 3842, 3841, 3857, 3868, 3874, 3872, 3878, 3887, 3888, 3886, 3889, 3911, 3871, 3901, 3904, 3891, 3867, 3971, 3833, 3898, 3870 and 3884. The 4 that ran some (3844, 3761, 3859, 3918) ran one or two gated files that the selector's samples of the PR's changed test files happened to include. The 10 that ran all changed UI source too, so the UI lane ran.
- Not counted:
  - Two PRs whose UI lane had a cancelled shard (3785 and 3852): which census files ran is unknown, so they are in no column.
  - Tests that reach a changed module only through another application module. Only what a test file itself imports was read.
  - Changes to non-Python files under `tldw_chatbook/` (14 PRs) and removed modules (1 PR, which the selector already handles).
  - Gated tests outside the UI census. With every PR-lane file counted as gated (my own parse of the workflow, approximate), 47 of the 76 touched a module with a laned direct importer and none ran all of them: a dev PR never runs those lanes.
  - Whether a missed file would have failed. The only evidence is the nightlies in item 1.
  - Runs on earlier heads of a PR.

**3. The candidates, costed.** Seconds are the UI lane's recorded serial seconds (`scripts/ui_lane_durations.json` of 2026-11-30, each entry at its slowest of three nightlies). The budget rows never add a file with an untimed entry; the other rows charge an untimed entry the lane's 6 s, which understates them.
- Calibration against real light jobs: 60 sessions in the window ran a timed gated whole file in its own process and passed (44 distinct files; each copy of a job in a re-run attempt counted once). Their wall time summed to 3,967 s against 3,962 s recorded. For the 9 sessions of files recorded under 15 s, wall time was a median 3.85 s above the record (at most 11.1 s): a process of its own costs about 5 s that the record does not hold.
- The census on dev of 2026-12-04: 608 files. 559 have every entry timed and record 470 minutes; 204 of those cost at most 15 s with their process, 59 between 60 and 120 s, 74 more than 120 s, and the dearest records 669 s. The other 49 have an entry the recording has not timed; the dearest of them, `Tests/UI/test_library_file_notes_workspace.py`, records 1,073 s for 143 of its 153 entries.
- What an untimed file costs: `Tests/UI/test_console_prompt_queue.py` has no row in the recording and the first version charged it 11 s with its process. In the serial UI lane of PR run 47536414700 (2026-12-05, job 145726316462, shard 12 of 17) it ran from 16:07:02 to 16:12:44 UTC, about 340 s.
- The light job under today's policy, one row per job (GitHub's copies in re-run attempts counted once; `lightjobs.py`): the 71 jobs that passed or failed took a median 7.5 min, 26.1 at the 90th percentile and at most 35.4 (PR 3971). Five more were cancelled at their time limit: PRs 3717, 3844, 3853 and 3857 at 30 minutes, before 77e5617681 (2026-12-02) raised the limit to 40, and PR 3859 at 40 minutes (run 47064504110). The rule adds 7 files, 106 s with their processes, to PR 3859's plan.

Over the 76 pull requests merged under today's policy. Seconds are recorded seconds plus 5 s a file. The budget rows are the real selector replayed on each PR's merge tree; the other rows are computed from each PR's gated direct importers.

| Candidate | PRs it adds to | Files, median / most | Seconds, median / most | Runner-minutes over the 76 | Runs PR 3878's test |
|---|---|---|---|---|---|
| No change | 0 | - | - | 0 | no |
| A smoke row for `tldw_chatbook/Study_Interop/` naming that test | 2 | 1 / 1 | 13 / 13 | under 1 | yes, and nothing else |
| Budget of 60 s | 23 | 2 / 6 | 38 / 60 | 14 | yes |
| **Budget of 120 s (implemented)** | 23 | 2 / 10 | 53 / 120 | 24 | yes |
| Budget of 180 s | 23 | 2 / 13 | 101 / 178 | 38 | yes |
| Budget of 300 s | 23 | 2 / 16 | 125 / 289 | 51 | yes |
| The selector's file caps alone (8 a module, 20 a PR) | 25 | 2 / 13 | 125 / 1,812 | 138 | yes |
| Every gated direct importer | 28 | 2 / 63 | 231 / 5,310 | 544 | yes |
| The whole UI lane for such a PR | 28 | the census | a median 543 UI runner-minutes a run (103 runs of 2026-12-03 and 12-04) | about 15,200 | yes |

- At 120 s the 90th percentile is 116 s and the most is 120 s. Every file the replay adds, at every budget and on all 225 trees, has all its entries timed.
- Of the 53 PRs it adds nothing to, 11 held UI source; the other 42 change no module a census file imports, or none whose importer is timed and fits.
- The first version (an untimed entry charged 6 s) replayed to 25 PRs and 26 runner-minutes at 120 s, but that cost was not what it would have run: on `Chat/console_chat_models.py` it picked two untimed whole files, charged 11 s each, one of which takes about 340 s (item 3, above).
- The same replay on all 225 PRs of the window (today's policy applied to every tree) adds files to 56: a median of 5 files and 94 s, at most 120 s, 77 runner-minutes in all.
- The file caps alone do not bound the cost: PR 3874's 7 files record 1,777 s, and PR 3868's one gated importer, `Tests/UI/test_library_file_notes_workspace.py`, records 1,073 s for 143 of its 153 entries. The light job's slowest completed run was already 35.4 minutes of 40, and one was cancelled at 40.
- The first replay was checked against CI; the second uses the same harness and was not compared again. For the 96 light plans whose tested base is the commit the PR merged onto, replaying the tree's own selector gives exactly the targets CI logged, 96 of 96. For 11 more, dev had moved between the run and the merge: 8 are equal, 3 differ (PRs 3833, 3857, 3971). The UI lane decision is equal in 75 of 75.

**4. Recommendation: the seconds budget, at 120 s.** It catches PR 3878, adds no job, and has a bounded cost: 24 runner-minutes over five days of merges (a mean of 19 s a PR), against 21 pull-request runs and 11,669 UI runner-minutes that the one incident failed with no other red UI test.
- Coverage of the measured gap: of the 24 PRs that ran none of their gated direct importers, 20 now run at least one and 8 run all of them. Of the other four, PR 3833's own files fill the 20-file cap, PR 3868's one gated importer has 10 untimed entries (its timed ones record 1,073 s), and PRs 3867 and 3872 changed modules whose only gated importers joined the census after the recording, so they have no time. Of the 4 PRs that ran some (PR 3852, whose UI lane had a cancelled shard, is left out, as in item 2), 3 run at least one more. Across those 28 PRs, 36 of the 54 changed modules that have a gated direct importer get at least one run (`coverage_review2.py`). At 60 s it is 37. On PR 3971 the PR's own files leave two of the 20 file slots. At 120 s the second goes to `Tests/UI/test_console_first_send_preimport.py` (82 s with its process), which does not fit 60 s. At 60 s it goes to `Tests/UI/test_console_provider_apply_defaults_flow.py` (6 s), which imports two of the changed modules. The deal takes each module's cheapest file in turn and does not prefer a file that serves several modules.
- On these 76 PRs a 60 s budget does as well or better: it also catches PR 3878, runs at least one gated importer on the same 20 PRs and reaches one more changed module (37 of 54), for 14 runner-minutes instead of 24. 120 s is my choice all the same, because 59 of the 559 timed census files cost between 60 and 120 s and could never run under 60 s, and the difference is 10 runner-minutes in five days. The budget is one constant (`GATED_BUDGET_SECONDS`). The owner chose 120 s on 2026-12-05.
- The slowest completed light job of the span (PR 3971, 35.4 minutes) gets two entries, 78 s recorded. PR 3859, whose light job was cancelled at its 40-minute limit, gets 7 files, 71 s recorded (106 s with their processes).
- No change was rejected because the nightly that found the red started 7.5 hours after the merge and that did not stop it: the fix was still open 43 hours after the merge, and 55 pull-request runs had failed their UI lane on the node by then.
- The smoke row was rejected because it covers 2 of the 24 PRs, both in `Study_Interop`. The whole UI lane was rejected on cost: about 15,200 runner-minutes over the same 76 PRs.
- It stays a sample. A census file dearer than the budget never runs this way (74 of 608), nor does one with an entry the recording has not timed (49 of 608 on dev of 2026-12-04; the recording is refreshed by hand, last on 2026-11-30, so a file added to the census since waits for the next refresh). A test that reaches the changed module only through another application module is not found, and nothing is added when the PR's own files fill the 20-file cap. The nightly covers those.

**What changed in the code.**
- `select_changes` collects the added or modified `tldw_chatbook/**/*.py` paths. When the change holds no UI source and the tree has a census, it reads the recording and, per module, the census files that import or name it (`_module_readers`, searched in the census only). They are queued cheapest first and dealt in turn; a file is added while it fits the budget and the 20-file cap, after the PR's own files, the samples and a conftest pick. Constants: `GATED_BUDGET_SECONDS = 120`, `GATED_PROCESS_SECONDS = 5.0`. A file with an entry the recording has not timed is priced at infinity (`_gated_seconds`), so it never fits; the first version charged such an entry the lane's 6 s (`GATED_UNTIMED_SECONDS`, now removed). The plan's reason counts the untimed importers it left out that the light job could run, when there are any (`, 3 left out as not yet timed in scripts/ui_lane_durations.json`); an untimed file that runs as the PR's own file is not counted, and none is when the deal ended at the 20-file cap.
- `_module_readers` skips the AST parse of a file that has no `from <package> import` text (spaces around the dots and a backslash line join allowed). Same result, and a changed module with a common last name (`config`) no longer parses every file holding that word.
- One existing test was changed: `test_other_changes_run_sanity_checks_only` asserted that a changed application module selects exactly the smoke set. It now asserts the smoke set plus, at most, census entries. Its three application paths still select exactly the smoke set today.

**Evidence.** Local runs on Windows 10, Python 3.12.10, private test profile, 2026-12-04. Until PR 3802 (TASK-42689) merged at 22:05 UTC, dev's selector under-selected on Windows (backslash keys), so the selector tests were first run on a local-only merge of this branch with PR 3802's branch. That merge had no conflict. The branch was then rebased onto dev d08564259a, which holds PR 3802, and `Tests/CI/test_tiered_ci.py` was run on the branch itself: 253 passed.
- `Tests/CI/test_tiered_ci.py` on that merge: 253 passed, and 253 passed again on the final head after the rebase onto dev 3a8e4024b7. All of `Tests/CI` with `-n 4` on that merge, with the two strengthened tests in: 2,334 passed, 22 skipped, 11 failed, none of them in the selector's file. 8 of the 11 were in the Canvas asset checker, 7 of them from three stale CRLF copies of Canvas files in this worktree; with those restored the file has 1 failure, the symlink test, which needs a Windows privilege. The other 3 are deadline tests of the hybrid lane runner (`test_ui_lane_hybrid.py`), which fail the same way on this branch's unchanged base (9c8342b6c3).
- Negative controls of 2026-12-04, before the review (an untimed entry was then charged 6 s), each applied to `tier_policy.py`, run against the 27 tests that touch the rule, and put back (`mutate.py`, `mutate2.py` in the harness folder). Each one turned tests red:

  | Break | Tests that failed |
  |---|---|
  | The changed modules are never collected (rule off) | 14 |
  | The budget is ignored | 5 |
  | UI source no longer skips the rule | 1 |
  | The 5 s process charge is dropped | 3 |
  | Path order instead of cheapest first | 1 |
  | An unreadable recording is charged as untimed instead of skipped | 3 |
  | A recording whose entries are not a table is read anyway | 1 |
  | A file the light job cannot run is not passed over | 1 |
  | A turn does not stop at the file cap | 1 |
  | The file cap is ignored altogether | 1 |
  | An untimed entry is charged nothing | 1 |
  | One module takes all it can before the next (not in turn) | 1 |
  | The `from <package> import` shortcut rejects every file | 3 |
  | Only whole-file census entries are priced | 1 |

  The first round passed two of these (the cap inside a turn, and "not in turn") with every test green. Both tests were weak: one had a single changed module, the other used numbers on which both orders pick the same files. They were rewritten, and each control then failed its test.
- First replay on the 225 merge trees (an untimed entry charged 6 s): PR 3878's plan gains exactly `Tests/UI/test_study_flashcards_real_service_contract.py`, with the reason `ran 1 of 1 UI-gate files that import the changed application modules (120 s budget)`. With a zero budget the candidate selects exactly what the tree's own selector selects on 68 of the 76 trees under today's policy; the other 8 hold an older selector and differ only by the two architecture guards that today's smoke list has gained since.
- On Windows before PR 3802 merged (base 9c8342b6c3), the selector's test file failed 84 tests on the unchanged base and 94 on this branch: the same 84 plus 10 of the new cases, which need the selector to find a file's importers. No test that passed on the base fails. The other 6 new cases pass there too.
- `ruff check` (0.16.6, the version CI pins) passes on both changed Python files. `ruff format --diff` reports the same number of hunks on each file as on dev (5 and 18): nothing new.
- `git merge-tree --write-tree` of this branch with dev and with each open pull request that edits the selector or its tests (3802, 3815, 3817) and with 3998: no conflict.
- `./scripts/preflight.sh` on the branch with this task file in place: 12 of 13 checks pass. "Canvas Mermaid generated assets" fails on this machine because it needs Python 3.12.11 and 3.12.10 is installed; the change touches no Canvas file.
- Linux, the pull request's first ready run (Derived Artifacts run 47443571444 on head 3fed3b96cf, dev d08564259a): the light job ran all of `Tests/CI` with `-n 4` on Python 3.12.16, 2,364 passed and 3 skipped, none failed. The 3 skips are outside the selector's file (the Canvas rebuild needs Python 3.12.11, and two child processes of the deadline tests). The log's slowest-test list shows the two real-tree tests ran: `test_the_change_of_pr_3878_runs_the_study_contract_test` (8.05 s) and `test_real_gate_importers_stay_within_the_budget_and_the_file_cap` (3.30 s). The three hybrid deadline tests that fail on Windows passed there. The required check and Lint passed too. That run's own plan (`ui: false`, three smoke targets) did not use the new rule: this pull request changes no application module.

- Rebased onto dev 1337f4e2fb on 2026-12-05. One file conflicted, `Tests/CI/test_tiered_ci.py`: dev's TASK-34000.40.1 (commits 5553ef01e7 and 6f35f2e64e) runs the Ctrl+S binding contract on every dev pull request that changes product code, through a catch-all `tldw_chatbook/` key at the end of `SUBSYSTEM_TESTS`, and both sides had edited the same two tests. `test_other_changes_run_sanity_checks_only` keeps both expectations: the contract for a product `.py` or `.tcss` file, and census entries that import the module as the only other additions, now only for a `.py` file (before, any `tldw_chatbook/` path). The modified-module case in the removed-module test keeps dev's `{contract}`. The new tests expect the contract in every product plan through a `_gated` helper. `tier_policy.py` merged without a conflict: the catch-all key only adds targets and leaves the branch that collects changed modules for the rule as it was, so the rule still sees them. On the rebased head, on Windows, the selector's test file: 282 passed. On Linux, that head (eda964b63d, Derived Artifacts run 47550563046): the light job ran all of `Tests/CI`, 2,415 passed and 3 skipped; every job of the run passed.

- Review, 2026-12-05. Qodo had not reviewed the rebased head, so, as the owner asked, a fresh agent reviewed the branch. Its findings, each checked against the code or the logs before it was fixed:
  - Untimed entries (Important). On `Chat/console_chat_models.py` the rule picked two untimed whole files, charged 11 s each; one, `Tests/UI/test_console_prompt_queue.py`, ran about 340 s in a serial UI lane (item 3). A file with an untimed entry is now priced at infinity. Its test holds a census of four files: one timed, one with no row, one with a row but no seconds, and one whose two nodes are one timed and one untimed. Only the timed file runs, at 120 s and at an unbounded budget.
  - The real-tree test priced files through `_gated_seconds`, the function under test, so the 6 s guess passed it. It now reads the recording itself and asserts that every entry of each file the rule adds is timed. It covers four modules (`app.py`, `config.py`, `Chat/console_chat_models.py`, `Chat/console_prompt_queue.py`).
  - The figures counted GitHub's copied jobs in re-run attempts twice: 13,187 runner-minutes and 69 calibration sessions became 11,669 and 60 (item 3).
  - Pinned besides: a deleted UI source file skips the rule like a modified screen or `.tcss` file, and the `from <package> import` shortcut accepts spaces around the dots and a backslash line join.
- Second pass (same reviewer, on 8d82a5cb88): no code bug. It found that the light job's time figures had left out five jobs cancelled at their limit, that the 1,073 s file is not fully timed (and is PR 3868's importer), that "ran some" counted PR 3852, which item 2 leaves out, and that the CI check of the replay belongs to the first replay. All corrected above. Two Nits in code were fixed as well. The real-tree test now reads a bool as untimed, as the selector does. The plan's reason now says how many importers were left out for want of a time (`ran 1 of 4 ... (120 s budget), 3 left out as not yet timed in scripts/ui_lane_durations.json`), so a stale recording reads differently from cost.
- Third pass (same reviewer, on 00011a36f6): no Important or Minor finding. Three Nits, all fixed. The count first held untimed files that ran anyway (the PR's own new census file) and files the light job cannot run; it now holds only the files left out that the light job could run. A new test pins this (2 cases). Controls (`mutate7.py`): never writing the count turns 1 test red, counting the files that ran 2, counting the unrunnable ones 2. Two seconds figures were labelled (recorded, or with processes). "60 s covers as much" became "as well or better", since 60 s reaches one more module. The PR 3971 explanation now names the file cap.
- Fourth pass (same reviewer, on f99f8404c1): no Important or Minor finding. Two Nits, both fixed. When the deal ended at the file cap, the count put the cap's exclusion down to a missing time; it is now written only when the deal ended with room to spare. A new test pins this, and a control (`mutate8.py`) turns it red. The PR body's opening was stale.
- Fifth pass (on 2c41c383c8): no finding in the code. Two text Nits were fixed: the PR body's pass count, and `scripts/ci/README.md`, which did not say the count is skipped at the file cap. Sixth pass (on e1aa3d1e5c, text only): the README matches the code. Four Nits in the review records were fixed: the PR body's pass count, the head a control row ran on, a claim that every finding is pinned by a test, and these notes stopping at the fourth pass.
- On the head with all the review fixes, on Windows: the selector's test file, 287 passed. All of `Tests/CI` with `-n 4`: 2,394 passed, 25 skipped, 4 failed, the four known Windows-only failures (the Canvas symlink test and three hybrid deadline tests). `ruff check` passes, and `ruff format --diff` reports as many hunks on each changed Python file as on dev (4 and 20). `./scripts/preflight.sh`: 12 of 13 checks pass; "Canvas Mermaid generated assets" needs Python 3.12.11, and this machine has 3.12.10.
- Negative controls for the review fixes (`mutate5.py` in the harness folder), each applied to `tier_policy.py`, the selector's whole test file run, and the file put back:

  | Break | Tests that failed |
  |---|---|
  | Untimed entries charged 6 s again | 2: the untimed-entry test and the real-tree test |
  | A strict `from <package> import` shortcut (no spaces, no line join) | 2: the M and A cases of the importer test |
  | UI source read from the changed modules only, so a deleted UI file does not skip the rule | 2: the `.tcss` and deleted-widget cases |

  A first run of the 6 s control passed the real-tree test, which still priced through the function under test; that is how the test's weakness was found.
- The new replay (`replay2.py` with `candidate_untimed_tier_policy.py`): 225 of 225 trees replayed without error; no added target at any budget has an untimed entry; PR 3878 gets exactly the contract test at every budget.

- Rebased onto dev fe4b27c9f7 on 2026-12-05 after the review, with no conflict. Dev had merged TASK-42809 (PR 3815), which plans a dev pull request from its own change range and adds 15 tests to the selector's test file. That change sets which changes reach `select_changes`, not how it treats a changed module, so the rule's branch is untouched. On the rebased head, on Windows: the selector's test file, 302 passed. All of `Tests/CI`: 2,409 passed, 25 skipped, 4 failed (the same Windows-only four). `ruff check` is clean, and the format hunks equal dev's.

**Not verified.**
- The head with the review fixes had not run on Linux when this was written; its CI run follows the push.
- The rule has not yet chosen files for a real pull request in CI: this one changes no application module, so its plan could not exercise it. The first such plan will be the first product pull request after a merge.
- The replay computes plans; it does not run the added test files. That the Study contract test fails on PR 3878's tree rests on the nightlies and on dev's later repair of its fake, not on a run of mine.
- The 120 s is recorded time, not a measured wall time of the added files. The calibration above is from other sessions of gated files.
- How the added files behave beside the light job's extra plugins (`hypothesis`, `pytest-xdist`) beyond the 60 green sessions.

Modified: `scripts/ci/tier_policy.py`, `Tests/CI/test_tiered_ci.py`, `scripts/ci/README.md`, `backlog/decisions/366-tiered-development-and-release-ci.md`, `backlog/docs/lessons-testing-evidence.md`. The measurement scripts and their data are in the session's shared notes folder (`TASK-45217-harness`), outside the repository.
<!-- SECTION:NOTES:END -->
