---
id: TASK-42839
title: Dev pull requests that add tests to a PR lane run the full CI; classify the workflow edits and put options to the owner
status: Done
assignee:
  - '@claude'
created_date: '2026-11-28 16:40'
updated_date: '2026-12-03 18:20'
labels:
  - ci
dependencies:
  - TASK-42521
  - TASK-42626
  - TASK-43230
references:
  - scripts/ci/tier_policy.py
  - .github/workflows/derived-artifacts.yml
  - scripts/ui_pr_gate_census.txt
  - Tests/CI/test_ci_queue_pressure_contract.py
  - backlog/decisions/366-tiered-development-and-release-ci.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-366's tiered CI keeps a dev pull request on a light run unless it changes an input that can break CI itself, and `scripts/ci/tier_policy.py` counts every path under `.github/` as one. The owner runs many agent sessions against one scarce runner pool, so each needless full run (about 59 jobs) delays every other pull request.

While measuring TASK-42809 (draft PR #3815), a session found that 96 of the 209 full runs the selector chose between 2026-11-23 and 2026-11-28 printed `.github/workflows/derived-artifacts.yml` as their reason, across 43 pull requests, and that 19 more printed `.github/workflows/perf-guard.yml`. Nobody had looked at what those workflow edits were, or whether the full run is needed for them.

The selection rules are the owner's decisions, recorded as amendments to ADR-366. This task measures the edits and puts options to the owner. It changes no rule and builds no option.

The owner chose option 1 on 2026-11-28 and it was built (PR #3817). On 2026-11-29 the owner chose TASK-43230 instead (ADR-366's third amendment, PR #3837): a dev PR never selects the full run, and a workflow edit adds only the UI lane, when it is inside that lane's job. The build is withdrawn. One finding of its review applies to TASK-43230's code and is kept: the edit locator must not miss an edit inside the UI lane's job because of how the workflow's lines end.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every pull request whose full run named `.github/workflows/derived-artifacts.yml` has its workflow edit classified, with pull requests and full runs counted per class
- [x] #2 The 19 full runs that named `.github/workflows/perf-guard.yml` are classified
- [x] #3 For each large class, this task says how many of its runs would have been light had the workflow edit not counted, and what kept the others full
- [x] #4 The options that would let such a pull request leave the full run are written down, each with what the pull request would no longer prove, what it costs to build and which ADR-366 text it would change
- [x] #5 The method is written down well enough to re-measure the counts
- [x] #6 The owner has chosen an option to build, or none
- [x] #7 The build of option 1 is withdrawn in favour of TASK-43230, and this task records what was dropped and why
- [x] #8 An edit inside the UI lane's job runs the UI lane even when the workflow holds a line break that GitHub's YAML parser reads and git does not (a lone CR, NEL, U+2028 or U+2029), in either version or both
- [x] #9 Edits to a workflow with CRLF line ends are placed in the same jobs as in one with LF line ends
- [x] #10 An edit inside a UI lane job runs the UI lane when either version names that job as a key the locator does not read as its header, such as a quoted key or jobs indented by four spaces, or holds a column-0 line that is not a workflow top-level key or comes after `jobs:`; a version without the job at all does not fail safe for this
- [x] #11 ADR-366 and `scripts/ci/README.md` describe all three
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read ADR-366 with its amendments, the selector, and the notes of the sessions changing lane time caps in the same workflow (PRs #3803, #3804, #3805).
2. For every run that named a workflow file, rebuild the pull request's own change to it (the tested merge commit against its first parent) and compare the two versions key by key: jobs, job keys, steps, and each step's pytest targets.
3. Replay the selector on each run's tested tree with the workflow file left out of the change list, to learn which runs the edit alone made full.
4. Read the runs' job records: runner time per class, and what the lanes a pull request had edited did in its own run.
5. Write the options with their trade-offs and the ADR-366 text each would change. Ask the owner. Build nothing.
6. (After the owner chose option 1 on 2026-11-28.) Selector: compare the workflow's job blocks and plan `lanes`. Workflow: lane conditions, a `lanes` output, and a required-check step that reads the selected lanes' results. Tests, ADRs and README. Replay the window with the new rule.
7. (After TASK-43230 merged on 2026-11-29 and the owner answered "Rebase what's needed".) Rebuild the branch on dev. Keep the measurement and the review findings that still apply to dev's `edited_jobs`, each shown failing on dev first. Drop the rest.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
### Outcome (2026-11-29): option 1 withdrawn, one fix kept

Option 1 was built on 2026-11-28 ("Option 1, narrow") and reviewed in four passes, but never merged. TASK-43230 (PR #3837, merged 2026-11-29 22:35 UTC) replaced the rule it amended: a dev PR never selects the full run, so there is no full run left to narrow, and a workflow edit adds only the UI lane, when `edited_jobs` places it inside that job. The branch was rebuilt on dev d7bab8ee25 with only what still applies. The old head, 2225b465e6, is kept on the PR's history.

**Dropped.** The `lanes` plan output, the 12 lane conditions, the required-check step "Require the PR lanes a workflow edit selected", `_job_blocks` and `_lane_edit`, the `needs` refusal and the ADR-103 amendment. Running edited lanes other than the UI lane on a dev PR is outside the owner's TASK-43230 decision. The lessons edits were dropped too. The recipe argument they added no longer exists, and since TASK-43230 a plan lists every broad input, so a printed reason no longer hides the others.

**Kept.** The review of option 1 had found that GitHub's YAML parser breaks a line at a lone CR, NEL, U+2028 or U+2029, and git does not. TASK-43230's `edited_jobs` places each diff line by git's numbering:
- With such a break before the `ui-fast-lane:` header in both versions, `_jobs_by_line` gives the whole UI lane to the job above. A PR editing only inside the lane gets "No UI source change" (shown on dev d7bab8ee25 for all four breaks).
- With CRLF line ends, no job header matches, because its `$` stops before the `\r`. Every edit lands outside any job, so an edit inside the UI lane does not run it (shown on dev).
- Fix: `edited_jobs` turns CRLF into LF, which keeps git's line numbers, and raises on any other break in either version. `ui_lane` already catches the error and runs the lane. `YAML_ONLY_BREAKS` lists the four by code point.
- Tests: `test_a_line_break_git_does_not_count_runs_the_ui_lane`, four breaks by three sides: in both versions, added by the PR, or removed by it. Also `test_crlf_line_ends_are_located_like_lf`. Both sides are committed byte for byte, with `core.autocrlf` off. The first draft only added or removed the break, and on dev those cases passed anyway: the commit that adds the break also puts the header line into the diff. Only the `both` cases and CRLF fail on dev with the gap itself. The `head` and `base` cases fail there only on the pinned reason, because dev already runs the lane for them.
- ADR-366's UI lane fail-safe bullet and `scripts/ci/README.md` name the breaks.
- Stand-in review for Qodo (pass 1 on c4d993b74a): nothing Important, two Minor, two nits, all fixed.
  - Minor: the CRLF test now asserts that it committed CRLF. Otherwise a global `* text=auto` attributes file could store LF, and the test would pass without testing CRLF.
  - Minor: CRLF was one case of a wider class, a job header GitHub reads and `_jobs_by_line` does not. A quoted `'ui-fast-lane':` or `"ui-fast-lane":`, or jobs indented by four spaces, still let an edit inside the lane skip it (shown on c4d993b74a and on dev). `ui_lane` now has `edited_jobs` raise when a version lacks the lane's plain header, so the lane runs (narrowed at the rebase below). Every version of the workflow since the lane was added (2026-09-22; on dev 6d60c2b7b1, the newest 445 of the 464 versions) has the header, so the real file never fails safe for this. Test: `test_a_lane_header_the_locator_cannot_read_runs_the_ui_lane`.
  - Nits: the fixture's base commit is named for what it is (`_byte_exact_base`), and the README says CRLF edits are placed in their jobs.
- Stand-in review pass 2 (on d96afb1a79): clean, three nits, all fixed in the wording. The version count above is now exact. "Another job" now reads "another job or to none", because four-space jobs leave no header to read. ADR-366 records one known limit: a multi-line quoted string inside the lane whose continuation line is indented like a job key. The locator reads that as a header and GitHub does not. Nobody writes it by accident, and preflight's selector has no YAML parser to cross-check against.
- Rebased onto dev 6d60c2b7b1 (2026-12-03) after the merge queue evicted the PR for conflicts. Dev had added the hybrid UI lane (TASK-43400: `UI_LANE_JOBS`, `ui-fast-lane-hybrid`), and `ui_lane` now checks each of those jobs. Resolution:
  - The header guard covers both jobs: `edited_jobs(..., watched=UI_LANE_JOBS)`.
  - It is narrowed. It raises only when a version names a watched job as a key anywhere (`(?<![\w.-])['"]?<job>['"]?[ \t]*:`) but `_jobs_by_line` never reads that job's header. The earlier "every version must have the plain header" rule would have fired on a version that predates the hybrid job, for example a lagging base. That would mean a UI lane run for nothing.
  - A removed job still runs the lane, because the removal puts its header line into the diff.
  - The flow-mapping case stays covered, since a key in `{...}` still matches.
  - The header test now runs for both jobs, 6 nodes. On dev's code, those 6, the four `both` line-break cases and CRLF fail with the gap: 11 in all.
- Stand-in review pass 3 (on 611dd840da, the rebased PR): one Important, one Minor, four nits, all fixed.
  - **Important:** dev's `Tests/CI/test_ui_lane_hybrid.py::test_an_edit_inside_the_hybrid_job_runs_the_ui_lane` stubs `edited_jobs` with a two-argument lambda. Once `ui_lane` passed four arguments, the stub raised `TypeError`, `ui_lane` failed safe with the wrong reason, and the test failed on every OS. The rebase check had run only the four tier files, not this one. The stub now takes `*_`, and the whole hybrid file was run. Its three deadline/stream failures fail on dev too (Windows-local).
  - **Minor:** a line at column 0 inside a UI lane job, such as the continuation of a quoted string or flow collection, ends `jobs:` for `_jobs_by_line`, so the rest of the lane belonged to no job. This gap was already on dev. Now a column-0 line that is not one of GitHub's top-level keys or a YAML document marker fails safe (`WORKFLOW_TOP_LEVEL`). None of the 464 dev versions of the workflow has such a line. Test: `test_a_continuation_line_at_column_zero_runs_the_ui_lane`.
  - **Known limits** (deliberate spellings only): a job name spelled with YAML escapes in a double-quoted key, or an explicit `? <job>` key. ADR-366 lists them with the indented-continuation limit from pass 2.
  - **Nits:**
    - The quoted regex and the version count above now match the code and dev.
    - The line-break note now says which cases fail on dev with the gap and which fail only on the reason.
    - The key guard now skips comment lines, as the anchor check does.
    - A flow-mapping variant was added to the header test: 8 nodes, for 4 variants by 2 jobs.
- Stand-in review pass 4 (on 5ccc553ed1): one Minor and one nit, both fixed.
  - **Minor:** a column-0 continuation that starts like a top-level key still escaped. Examples: `name: b"`, `'on': b"`, a bare `env:`, `concurrency: x]`. Each passed `WORKFLOW_TOP_LEVEL`, and `_jobs_by_line` then left `jobs:`.
  - **Fix:** no column-0 line may come after the top-level `jobs:` line. None of the 464 dev versions of the workflow has one. The column-0 test is parametrized over 5 tails. On 5ccc553ed1, the four key-shaped tails give `No UI source change`.
  - **Nit:** the test's key list now includes `concurrency` and `permissions`, as its comment claims.
- Stand-in review pass 5 (on 909719d31b): no Important or Minor findings; three nits, all fixed.
  - The column-0 test's fixtures are now workflows GitHub would accept: each continues a quoted `run:` string or the matrix's flow sequence at column 0, and PyYAML reads every one with the lane's steps or matrix intact. The test also asserts the gap (`_jobs_by_line` gives the lane's next step to no job) before checking that `ui_lane` fails safe.
  - The `edited_jobs` docstring and the `scripts/ci/README.md` paragraph were reflowed.

Measurement record (2026-11-28; unchanged):

**Short answer.** They edit the workflow to put tests in PR lanes. A test file runs in a PR lane only when a step of `.github/workflows/derived-artifacts.yml` names it, and 12 of the 13 lane jobs keep their test lists inline in that file: 756 targets in 19 steps on dev 267318a175. The thirteenth, the UI lane, reads `scripts/ui_pr_gate_census.txt` (2,832 entries), and an edit to that file already runs light. 40 of the 43 pull requests changed the workflow themselves. 37 of them changed a lane's test list, and for 24 that was the whole edit.

The count that started this task overstates what a rule change would save. The selector prints the first full-run path in path order, and `.github/` sorts before every other path that can carry a full-run reason. Replayed without the workflow file, 45 of the 96 runs are light and 51 stay full for another reason. A rule for list-only edits would have made 35 runs light (13 pull requests): 17% of the window's 209 full runs, not 46%.

### Counts

Window: the Derived Artifacts `pull_request` runs created from 2026-11-23 21:04 UTC to 2026-11-28 22:02 UTC that the selector planned. 275 runs on 92 pull requests: 209 full, 66 light. Each run is classed by the pull request's own change to the workflow in that run. Every pull request had one class in all its runs.

| Class | What the pull request changed in `derived-artifacts.yml` | PRs | Full runs | Runner-hours | Light without the edit (runs / PRs) |
| --- | --- | --- | --- | --- | --- |
| 1 | Lane test lists only: targets added (20 PRs, 46 runs), or added and removed (4 PRs, 5 runs: moves, and node ids replaced by their whole file). Comments beside them | 24 | 51 | 555 | 35 / 13 |
| 2 | Class 1 plus a package added to that lane's install line | 3 | 3 | 38 | 0 |
| 3 | Lane lists plus lane structure: a time cap, a step, a matrix profile, a `--deselect` list, a step's `env` | 9 | 31 | 366 | 2 / 2 |
| 4 | A time cap only | 1 | 1 | 14 | 1 / 1 |
| 5 | The light job's own setup (its install line, script and cap) | 2 | 3 | 38 | 0 |
| 6 | A new job in the required check | 1 | 3 | 34 | 3 / 1 |
| X | Nothing of its own: the stale base named an edit dev had made (TASK-42809, PR #3815) | 3 | 4 | 49 | 4 / 3 |
| Total | | 43 | 96 | 1,093 | 45 |

"Light without the edit" is the plan that dev's selector (267318a175) gives on the run's tested tree when the workflow file is taken out of the pull request's own change list.

- Class 1's 16 runs that stay full: 7 change `Tests/UI/test_library_shell.py` (the six runs of #3423, and #3749), 7 change a Backup_Recovery test file that only push or nightly jobs run, 1 holds schema code and 1 guard data. Ten of the 16 belong to stack members, which carry the full-run reasons of every pull request below them as well as their own.
- Class 3 is mostly one pull request. #3345 (23 runs) also changes `eval-recovery-regressions.yml`, `merge-queue.yml` and `perf-guard.yml`, so it stays full whatever is decided about lane lists.
- One more pull request, #3765, changed lane lists in a run whose reason named `.github/scripts/task598_external_parakeet_evidence.py`. So 41 pull requests and 93 runs changed the workflow themselves, and 92 of those runs printed it.

### Per pull request

| Pull request | Runs | Its change to `derived-artifacts.yml` | Class | Light without the edit |
| --- | --- | --- | --- | --- |
| #3345 `codex/shared-console-mobile-pr` | 23 | 15 targets added and 8 removed across eight lane jobs; `pytest-mock` on Console P0's install line; `PYTEST_ADDOPTS` on the PR Fast Lane step; two caps below dev's (the light job 30 to 15, `plugins-recovery-ui` 25 to 15) | 3 | no: three other workflow files |
| #3423 | 6 | 1 file added to the PR Fast Lane | 1 | no: `test_library_shell.py` |
| #3455 | 5 | 1 file and 2 node ids added to admission-sensitive 2 | 1 | yes |
| #3717 | 5 | 1 file added to admission-sensitive 4 | 1 | yes |
| #3733 | 4 | 4 node ids added to the PR Fast Lane | 1 | yes |
| #3737 (TASK-42521) | 2 | The light job: `hypothesis` on its install line, cap 15 to 30, its inline script replaced by `scripts/ci/run_light.py` | 5 | no: `scripts/ci/` |
| #3738 | 5 | 2 node ids of existing tests added to two lanes | 1 | yes |
| `fu/r24-*` #3747 to #3759 | 13 | Cumulative up the stack: 1 target at the bottom, 47 at the top, in up to eight lane steps. From #3757 up, `hypothesis` on the dreams-tracking install line | 1 (ten), 2 (three) | #3747 yes; the rest no (schema code from #3748 up; higher members also change `test_library_shell.py`, push-only Backup_Recovery tests or guard data) |
| #3763 | 7 | 4 files added to three lanes | 1 | yes |
| `fu/r25-*` #3764 | 1 | 8 files added to dreams-tracking, one of them in place of a node id taken out of Console P0 | 1 | yes |
| `fu/r26-*` #3780, #3781 | 2 | #3780: 1 node id. #3781: 16 targets added, 1 removed | 1 | #3780 yes; #3781 no (a push-only Backup_Recovery test) |
| `fu/r26-*` #3782 to #3785 | 4 | The Console P0 `admission-sensitive` profile split in two (TASK-42533): a matrix entry and a new step, with 24 targets moved into it | 3 | no (carried from #3781) |
| #3789 | 1 | 1 existing file added to admission-sensitive 4 | 1 | yes |
| #3791 (TASK-42628) | 1 | `pytest-xdist` on the light job's install line | 5 | no: `scripts/ci/` |
| `fu/r27-*` #3792, #3793 | 2 | 1 and 2 files added to the recovered suites | 1 | yes |
| `fu/r27-*` #3794 to #3797 | 4 | #3794: three `--deselect` entries removed from the architecture-review lane. #3795: `plugins-recovery-ui` cap 15 to 25 and two new steps. #3796: `hypothesis` on the recovered suites' install line. 8 to 15 targets added | 3 | #3794 and #3795 yes; #3796 and #3797 no (a push-only Backup_Recovery test) |
| #3803 | 1 | The dreams-tracking cap 20 to 30 | 4 | yes |
| #3804 | 3 | New job `pr-fast-lane-mcp-workbench` in the required check's `needs`, two caps raised, three targets moved | 6 | yes, but structural under any option |
| #3805 | 2 | 1 file moved from admission-sensitive 4 to Console P0 | 1 | yes |
| `fu/r29-*` #3809 | 1 | Four node ids replaced by their whole file | 1 | yes |
| #3518, #3777 (2 runs), #3790 | 4 | none | X | yes, once PR #3815 merges |

### What the list edits were

Across the 40 pull requests, 145 distinct targets were added to a lane step:

- 48 for a test file the pull request adds;
- 60 for a test file the pull request also changes;
- 31 moved between lanes or steps;
- 6 for an existing file the pull request leaves unchanged.

All 37 pull requests also edited the list's pin in `Tests/CI` (`FAST_LANE_TARGETS` and the other tuples in `test_ci_queue_pressure_contract.py`), which must equal the workflow's list. Each lane list therefore lives in two files today.

### Why so many pull requests carry the edit

1. **The lists are inline.** Only the UI lane takes its list from a data file. A pull request that adds entries there runs light under today's rule: in this window #3746 added 79 census entries on a light run, and #3740, #3798 and #3444 added 4, 1 and 23 (10 light runs over the four). The same registration in any other lane is a `.github/` change.
2. **Stacked rounds multiply it.** 27 of the 40 are members of five rounds of stacked pull requests (`fu/r24-*` 13, `fu/r25-*` 1, `fu/r26-*` 6, `fu/r27-*` 6, `fu/r29-*` 1), one run each. A stack member's diff against dev holds every workflow edit below it. Five members (#3749, #3751, #3752, #3759, #3785) add none of their own.
3. **Registrations will keep coming.** The rounds are laning test files that went red on dev because no lane ran them; their workflow comments say "red on dev unseen, on no lane before". ADR-366 counted 4,707 of 5,872 test files in no lane on 2026-11-26.
4. **The other 13 are pushed several times.** They are feature, fix and CI pull requests outside the rounds: 65 runs, 23 of them #3345's.

### The 19 `perf-guard.yml` runs

All 19 are one pull request, #3771. Its edit rewrites a five-line comment in three lines, and the parsed workflow is identical before and after. All 19 runs stay full without it, because the pull request changes `Tests/Backup_Recovery/test_operational_owners.py`, which only push or nightly jobs run. A Derived Artifacts run does not execute `perf-guard.yml`; that workflow runs itself on the pull request. No rule about other workflow files or about comment-only edits would have changed a run in this window.

### What a full run cost, and what it showed about the edit

- A full run held 59 runners on its first attempt (median), 42 of them UI shards, and used 12.7 runner-hours (median of the 89 runs that held more than 20 runners). The 96 runs used 1,093 runner-hours, 695 of them in UI shards.
- In the 54 runs of classes 1 and 2, the lanes the pull request had edited ran 105 times on a first attempt: 98 passed, 3 failed, 4 were cancelled.
  - #3763: a file it had added to the recovered suites errored there once at teardown (a storage-lease check), and passed in the two later runs in which the lane ran. The light job runs a pull request's changed test files, so it would have run this file as well.
  - #3759: the Console P0 `admission-sensitive` job, which the stack had given one more file, was cancelled at its 35-minute cap.
  - #3733: an MCP workbench test, not one of the four node ids it added, failed in two of its four runs.
  - The other three cancellations were lanes of runs that a newer push superseded.
- Twice a newly listed file needed a package its lane does not install: `hypothesis`, in #3757 for the dreams-tracking job and in #3796 for the recovered suites. Both workflow comments say the round's own Linux check found it before the pull request was opened.

### What the full run protects for a list edit

The lane, run with its new list. The light job cannot show four things:

1. **The lane's install line.** Ten of the 13 lane jobs install no `hypothesis`; the light job does. A file that imports it stops its lane's step at collection, and the step then runs nothing.
2. **The shared process.** A lane step runs its files in one pytest process, in list order. The light job runs each file in a process of its own.
3. **The lane's time cap.** Several lanes run within minutes of theirs (TASK-38716, TASK-42413, TASK-42533).
4. **The step's shell.** A missing `\` at the end of a list line fails the step. It passes the `Tests/CI` pins, which read the script with `shlex`.

Both tiers already check that every target exists, resolves, is listed once and matches its pin (preflight's "PR lane test targets resolve without overlaps", and `Tests/CI`). The other 55 or so jobs of the full run test nothing the list edit can change.

### Options

Options 1 to 3 act on the same 35 runs (13 pull requests, 369 runner-hours), and option 1 on three more. They differ in what the pull request still proves and in what they cost to build.

**Option 1. Narrow run: the light tier plus the lane jobs the pull request edits.**
- Rule: when the pull request's change to `derived-artifacts.yml` lies inside the blocks of lane jobs, plan light and also run those jobs, each with its own install line, flags and cap. The required check then requires them. A change anywhere else keeps the full run: triggers, concurrency, permissions, preflight, the light job, the required job, the UI lane, the push and nightly jobs, a job added or removed.
- Detection is a text comparison of the two versions, job block by job block. The selector already splits the file that way to read the lanes. It reads no shell and guesses nothing: an edit it cannot place inside lane blocks goes full.
- Window: the 35 runs, plus #3794, #3795 and #3803 (38 runs, 410 runner-hours). Each would have run the light job and 1 to 5 lane jobs in place of 59: one job in 21 of the 33 runs whose lanes started, and all four Console P0 profiles when that job's block changed. Those lane jobs took 22.5 of the 410 runner-hours.
- Still proved on the pull request: all four items above, for the lane that changed.
- No longer proved there: the other 55 or so jobs. ADR-366 already accepts that for every pull request that leaves `.github/` alone.
- Cost: a third outcome in the required workflow. The `if:` of 12 lane jobs and of their 12 verdict steps changes, with "Require valid tier decision", a new preflight output, and the `Tests/CI` pins of those conditions. The pull request that builds it runs full. A narrowed pull request still waits for its lane jobs to get runners.
- ADR-366 text: the first bullet of "These keep the broad run" in the 2026-11-23 amendment (`.github/`, `scripts/ci/` and `packages/`), and the same line under "These stay broad, unchanged" in the 2026-11-26 amendment, gain an exception. The decision gains a third selection beside broad and light.

**Option 2. Light only, for list-only edits.**
- Rule: a change to `derived-artifacts.yml` that only adds, removes or moves pytest targets in existing lane steps does not keep the broad run. The targets it adds join the light job's selection, so a registered test runs once before the merge even when the pull request does not change its file.
- Window: the 35 runs become light runs.
- No longer proved on the pull request: the four items above. They would first show in the next full run of any pull request, or in the 09:17 UTC nightly, and a lane broken this way is red for every full-tier pull request until someone fixes it.
- This window shows no loss from it. In the 35 runs the edited lanes ran 43 times on a first attempt and failed 3 times. #3763's error was in a file the light job also runs. #3733's two were in a test its edit did not add, so they say nothing about the edit. The cap hit (#3759) and the two missing packages belong to runs that stay full for other reasons.
- Cost: the selector, its tests, the ADR and the README. The recogniser has to read shell text and refuse whatever it cannot prove is a target (a quote, a glob, a `;`), which puts more parsing into the script that decides whether tests run.
- ADR-366 text: the same two lines as option 1. "Everything else runs light" gains the targets a pull request adds to a lane.
- Precedent: this is what a UI census edit gets today.

**Option 3. Lane lists as data files, as the UI lane has.**
- Change: move the 756 inline targets of the 19 lane steps into list files beside `scripts/ui_pr_gate_census.txt`. Steps read them through a checker as the UI lane does, the selector reads them to learn the lanes, and the `Tests/CI` pins compare against them.
- By today's rule text an edit to such a file runs light with nothing added, as census edits do. On its own this option therefore gives up the same four items as option 2, less the shell one, because a list entry is never a shell word. Combined with option 1 it keeps them: the lane to run is then named by the file that changed.
- Cost: the largest. One pull request rewrites 19 steps and their pins, and every open pull request that edits a list inline has to be ported by hand (at least #3345, #3423, #3717, #3804 and #3805 today).
- ADR-366 text: no line of the broad list changes, since the files are outside `.github/`. The sentence that defines the PR lanes changes ("Census entries are read as whole lines and workflow steps as shell words"), and the owner would be deciding that lane membership is no longer a `.github/` input.

**Option 4. No rule change: land registrations elsewhere.**
- A feature pull request leaves the workflow alone, and a follow-up pull request registers its tests, as #3738 and #3789 did. The 13 pull requests' 35 full runs would have been 13 at best (one per registration; #3738 itself took five), or fewer with several registrations in one pull request.
- Until the follow-up merges, the new test runs only in its own pull request's light job. A forgotten follow-up leaves a file on no lane, which is the state the rounds are cleaning up.
- Putting a round's lane edits in its last pull request saves little. It would have made 6 of the 25 runs of the three multi-member rounds light; the other members stay full for reasons they carry from below.

**Option 5. Leave the rule as it is.** PR #3815 still removes the 4 stale-base runs.

**Recommendation: option 1.** It is the only option under which the pull request still proves everything its edit can break, and the lane jobs it keeps took under 6% of the runner time those full runs used. Its detection compares job blocks as text, which is easier to keep fail-closed than recognising targets inside a shell script. Option 2 is the smallest change and matches what the UI census already gets, at the price of the four items. Option 3 can follow either of them, or neither.

### Seen while measuring, outside these options

- **Nothing cancels a pull request's run when the pull request merges.** "Cancel superseded PR CI" acts on a new push only. 24 of these runs each spent more than half a runner-hour after their pull request had merged, 227 runner-hours in all. 162 of those hours are the 13 runs of the `fu/r24-*` round, whose pull requests merged 21 minutes after they were opened.
- **A full run skips the light job, so a pull request that changes the light job is not tested by its own run.** #3737 and #3791 changed its install line and `scripts/ci/run_light.py`; "Dev smoke and affected contracts" was skipped in all three of their runs.

### Method

Taken 2026-11-28 on Windows, against `origin/dev` 267318a175. The scripts are not in the repository.

1. **Runs.** The run list is TASK-42809's: one row per planned run, with the run id, the pull request, the tested merge commit, its first parent, and the tier and reason the preflight job printed. GitHub still served every merge commit by id (`git fetch origin <sha>`).
2. **A pull request's own change** in a run is `git diff --no-renames <first parent> <merge commit>`. Four of the 96 runs have no change to the workflow in that diff (class X).
3. **Classes.** Both versions of the workflow are loaded as YAML and compared: top-level keys, the job set, each job's keys, each job's steps matched by name. A step's `run:` script is split into shell words the way `tier_policy._run_words` does it. Words that start with `Tests/` are targets, a `--deselect` and its id are a deselect entry, and the remaining words must be equal for an edit to count as list-only. Lane jobs are the required check's `needs` less `preflight`, `dev-light` and `release-qualification`.
4. **Replay.** Each run's tree is put into a sparse clone (`git read-tree --reset -u <tree>`), and `select_changes` is called with the own change, then with the own change less the workflow file. The selector is dev's, patched in memory for Windows path separators as PR #3802 does on disk, under `python -X utf8`. The whole own change reproduces a full plan for all 92 runs, and a light one for the 4 of class X. With the selector each run actually used, 21 of the 96 turn light, not 45: before TASK-42626 the shared-module and `DB`-directory rules kept more of them full.
5. **Cost.** Job records come from `actions/runs/<id>/attempts/<n>/jobs` for every attempt. A job counts when it has a `runner_name`; a re-run's copied records count once. Runner time is `completed_at` less `started_at`.
6. **Lane outcomes.** For each run, the jobs of the lanes its change edits, on the first attempt. For the 7 that were not green in classes 1 and 2, the job log's pytest summary and the check run's annotations were read.

To re-measure after a rule changes, repeat steps 1 to 4 on the newer runs and count the reasons that still name the workflow file.
<!-- SECTION:NOTES:END -->
