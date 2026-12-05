---
id: TASK-42809
title: Select the CI tier of a dev pull request from its own change even when it is behind dev
status: Done
assignee:
  - '@claude'
created_date: '2026-11-28 14:35'
updated_date: '2026-11-29 23:30'
labels:
  - ci
dependencies:
  - TASK-42521
  - TASK-42626
references:
  - scripts/ci/tier_policy.py
  - Tests/CI/test_tiered_ci.py
  - scripts/ci/README.md
  - backlog/decisions/366-tiered-development-and-release-ci.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`scripts/ci/tier_policy.py` chooses between the light run and the full run of a dev pull request from the list of files the pull request changes. It took that list from the base commit GitHub records for the pull request, and GitHub does not move that commit when `dev` moves. On a branch that had fallen behind, the list therefore also held everything `dev` had gained since, and a file the pull request never touched could choose the full run.

On 2026-11-28 this happened to PR #3799 (TASK-42659, four files). Marked ready for review 54 commits behind `dev`, it was planned from 66 files and its Derived Artifacts run ran 60 jobs, for a test file only `dev` had changed. The light run on the same head the day before had run 4. Runner time is what the tier policy exists to save, and the owner runs many agent sessions in parallel against the same runner pool.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A dev pull request is planned from the files it changes itself, however far behind `dev` its branch is: a file only `dev` changed appears in neither the plan's reason nor its targets
- [x] #2 A pull request that itself changes a full-run path still gets that path's treatment, behind `dev` or not: since TASK-43230 a `broad input` note and warning on the light tier (it was the full run when this task was written)
- [x] #3 The preflight job computes the plan from the commits its checkout already has, without fetching another one
- [x] #4 A tested commit that is not GitHub's test merge of two commits is planned as an untrusted range instead of guessing one: since TASK-43230 the smoke set and the UI lane with a `broad input` note (it was the full run when this task was written)
- [x] #5 The merged-tree smoke of a dev push, and every event the selector never lightened, behave as before
- [x] #6 This task records how often the recorded base changed a plan over recent pull-request runs, and how that was measured
- [x] #7 `scripts/ci/README.md` and the existing stale-base lessons describe the range the selector uses and why
- [x] #8 The plan a run prints names the two commits it compared, so a later reader need not replay the run to learn them
- [x] #9 The UI-lane decision (TASK-43230) reads the same range, so `dev`'s UI source does not add the UI lane to a pull request that is behind
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the mechanism on PR #3799's ready-for-review run: the plan its preflight job printed, and the two diffs (recorded base against the merge commit; the merge commit against its first parent).
2. Measure before designing. For every Derived Artifacts `pull_request` run since the opt-in, read the plan the preflight job printed, rebuild the pull request's own diff, and replay the selector on the tested tree with each candidate range.
3. Read ADR-366 and its amendments for a rule the range belongs to. Check what the job's shallow checkout holds, the dev push path, and a pull request whose own diff touches a full-run path. Ask the owner if a rule would change.
4. Change the range, with tests for a pull request behind its base, one that changes a full-run path itself, a tested commit that is no test merge, a shallow checkout and a dev push.
5. Update `scripts/ci/README.md` and extend the stale-base lessons.
6. Run preflight, open a draft PR, and read Linux from the PR's own full run (`scripts/ci/` is a full-run prefix).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A dev pull request is now planned from the tested merge commit against that commit's first parent, the `dev` commit GitHub built the merge on. `pull_request.base.sha` is no longer read.

**Mechanism, confirmed on PR #3799.** Its ready-for-review run (Derived Artifacts 46183191729, preflight job 141097185249) checked out merge commit `36b8b72ba9`, whose parents are `cf788f548e` (dev's tip then) and `21d09d1c30` (the PR head). It printed `"full": true` with `Test file only push or nightly jobs run: Tests/Backup_Recovery/test_inventory.py`. `git diff --no-renames --name-status c0a999302f 36b8b72ba9`, from the recorded base, lists 66 paths, that file among them. The same diff from `cf788f548e` lists the PR's own 4. Dev had gained 54 commits in between. That run has 65 jobs, of which 60 ran; the light run on the same head (46067447397) has 21, of which 4 ran.

**Measurement (AC 6, taken 2026-11-28).**

Method:

1. Listed every Derived Artifacts `pull_request` run created from 2026-11-23 to 2026-11-28 22:02 UTC (`gh run list --workflow derived-artifacts.yml --event pull_request --created <day>`): 346 runs.
2. From each run's "CI preflight" job log, read the tested merge commit and its two parents (the checkout step) and the plan `tier_policy.py` printed, taking the first attempt whose preflight job finished. 21 runs have no finished preflight job (20 cancelled, 1 failed). 50 ran before the opt-in (`CI_TIERED_ENABLED`, set 2026-11-23 20:52 UTC) and printed `Broad policy or release/manual event`. That leaves 275 runs the selector planned, on 92 pull requests: 209 full and 66 light.
3. Fetched each merge commit by id (all were still served) and took two change lists: the PR's own (first parent to merge) and the stale one (merge-base of the first parent and the PR head, to merge). The merge-base stands in for the recorded base, which no API reports after the fact: the Actions run API's `pull_requests[].base.sha` is the PR's base at the time of the call.
4. Replayed the selector for each list on the run's tested tree, with that tree's own copy of `tier_policy.py`, and compared `full`, `targets` and `reason` with the printed plan. On this Windows machine the copy was patched in memory for path separators, as PR #3802 does on disk, and Python ran in UTF-8 mode.
5. Matched each run on a behind branch to the pull-request activity that started it, from the PR's timeline.

Result:

| Runs the selector planned | Count |
| --- | --- |
| All | 275 |
| Printed plan reproduced by one of the two lists | 275 |
| Branch up to date with dev's tip at the event; the PR's own list reproduces every plan | 232 |
| Branch behind dev's tip (21 pull requests, 2 to 174 commits behind) | 43 |
| Behind, both lists give the same plan | 25 |
| Behind, only the PR's own list reproduces the plan | 9 |
| Behind, only the stale list reproduces the plan | 9 |

The 9 runs planned from the stale base:

| Effect | Runs | Pull requests | Run ids |
| --- | --- | --- | --- |
| Full run where the PR's own change is light | 3 | #3518 (2026-11-24), #3790 (2026-11-27), #3799 (2026-11-28) | 45439142340, 46035438493, 46183191729 |
| Full run either way, but for a file only dev had changed | 3 | #3777 (twice), #3788 | 45758524208, 45781117382, 45931006623 |
| Light run with one extra test file, `Tests/Chat/test_console_chat_create_confirm.py` | 3 | #3776 (three times) | 45732933118, 45745529837, 45750171585 |

Counted by the printed reason alone, 6 of the 209 full runs named a path the PR's own diff does not contain. Three more runs (PR #3786) named `Tests/DB/goal_restart_child.py`, which is in neither list: an older rule named a helper that depends on the change, and the PR's own list reproduces those plans.

What started the 43 runs on a behind branch:

| Activity | Stale list only | Own list only | Same plan |
| --- | --- | --- | --- |
| Ordinary push (the new head extends the previous one) | 7 | 1 | 18 |
| Force-push | 1 | 6 | 4 |
| Opened | 0 | 2 | 2 |
| Marked ready for review | 1 | 0 | 1 |

So the recorded base was dev's tip after a pull request was opened or force-pushed, and it had not moved on an ordinary push or when a draft was marked ready. The one ordinary push planned from the PR's own list (PR #3807) came 28 minutes after that PR was opened, before dev moved again. The one stale force-push (PR #3518) came four seconds after that pull request's base branch was changed.

The per-run table and the scripts are kept outside the repository, with the session's hand-over note.

**Choice.** ADR-366 and its amendments state every rule in terms of what a dev PR changes. None names the commits to compare, and none is changed here. The first parent of the tested merge is dev's tip when GitHub built the merge, so the diff from it is what merging the pull request would change. The run that gates a merge is planned as before: strict protection requires the branch to be up to date with dev, and the PR's own list reproduces the printed plan of all 232 runs on an up-to-date branch.

- The old range could also select too little. A branch that merges dev in and loses dev's change to a broad-input file shows no change to that file from the recorded base, because an ordinary push does not move that base. From dev's tip it is a change, and it is noted. No measured run shows this case; a test pins it. Under the light job's file cap, dev's files can also push out the PR's own tests: PR #3961 (run of 2026-12-03, after the measurement) changes 7 files; its stale range gave 101 targets without its own pane-preference and Library focus tests and timed out after 40 minutes, where its first-parent range gives 21 (`Docs/Development/codebase-audit.md`, "CI smoke selection on an older branch").
- `tested_base` reads the two parents from the commit object, which a shallow checkout has even where it cuts history off. The preflight checkout has depth 2. Fetched as CI fetches it (`--depth=2 origin +36b8b72ba9...:refs/remotes/pull/3799/merge`), the shallow boundary is the two parents and the recorded base is absent; with the remote removed, the new range still lists the PR's 4 files (AC 3). A test pins the checkout's depth. `changed_paths` and its one-commit fetch are unchanged, and cover a depth-1 checkout.
- A tested commit that is not a merge of exactly two commits has no range (AC 4). It is planned as an empty range is (TASK-43230): the smoke set, the UI lane, and a `broad input` note `No trustworthy change range: <sha> is not a two-parent merge`. GitHub starts no `pull_request` run without a test merge, so this is a guard, not a path taken today. (When this task was written it chose the full run; TASK-43230 removed full runs from dev PRs.)
- The range feeds `ui_lane` too: it gets the PR's own change list, so dev's UI source never reaches it, and its `edited_jobs` and `project_dependencies_changed` (for workflow and `pyproject.toml` edits) read the same two commits. Dev's UI changes therefore do not add the UI lane to a PR that is behind (AC 9).
- Dev's behind-PR rule (PR #3997, `a68a410b68`) defers the UI lane while `MERGE_QUEUE=on` and GitHub's compare API says the PR head is behind dev. Its lines conflicted with this change in `main()`; the resolution computes the range first, then applies that deferral to the UI decision either way, so an untrusted range's UI lane is deferred too.
- A dev push never used a range: it returns the merged-tree smoke before the range is computed. The removed line's `event["before"]` fallback could not be reached and went with it (AC 5).
- The printed plan gains a `range` key, `<first parent>..<merge>` (AC 8). It is not a job output.

**Tests** (`Tests/CI/test_tiered_ci.py`: 15 new nodes; dev's tests that call `main()` with a made-up `GITHUB_SHA` stub `tested_base` too).

- A real repository where the branch leaves dev, dev moves on, and the test merge is checked out; `policy.main()` runs as the preflight step runs it. A PR behind dev gets the light plan of its own files, and its plan does not name dev's file. Inside that test, a control: the recorded base's range notes the incident's reason.
- A PR behind dev gets no UI lane for dev's UI change; the recorded base's range would add it.
- A PR that itself changes a `scripts/ci/` file, removes an application file or changes the push-only test file still has that broad input noted while behind dev.
- A PR that merges dev in and drops dev's change to a `scripts/ci/` file has it noted.
- Commits with 0, 1 and 3 parents are planned as untrusted, and a message quoting `parent` lines adds no parents. With `MERGE_QUEUE=on` and the head behind, the untrusted range's UI lane is deferred and its smoke set and note stay.
- A depth-2 clone with its remote removed needs no fetch; a depth-1 clone fetches the first parent alone; the recorded base is absent in both.
- The preflight job's checkout has depth 2 or more, or all history, before the selector step.
- A dev push computes no range.

Reverting the range to `pull_request.base.sha` in a copy of the branch made 9 of the 13 then-targeted nodes fail (the second local review, below).

**Evidence** (Windows 10, Python 3.12.10, 2026-12-05, branch on dev `1337f4e2fb`, which has PR #3802's Windows path fix).

- `Tests/CI/test_tiered_ci.py` after the review fixes: 281 passed, none failed (`-n 4`).
- All of `Tests/CI` (before the review fixes): 2,387 passed, 25 skipped, 4 failed. The 4 also fail on unchanged dev on this machine: the symlink-privilege node in `test_canvas_mermaid_asset_checker.py`, and three deadline nodes in `test_ui_lane_hybrid.py` (3 failed, 48 passed on both trees).
- `ruff check` (0.16.6) passes on both files. `ruff format --check` reports drift only in lines dev already had, the same on dev's copies. Preflight: every check but "Canvas Mermaid generated assets" passes; that one needs Python 3.12.11, which this machine does not have.
- Reviews: an independent local review ran before the first push, in three passes; its findings and outcomes are in the PR description. Qodo reviewed `4cf83bcc0f` (one finding, the `tested_base` docstring, fixed in `11e9a009a9` and marked resolved there). A second local review (superpowers requesting-code-review) of `11e9a009a9` found no Critical or Important issue; its five Minor findings were fixed in the review-fix commit, and its findings and outcomes are in a PR comment.
- Linux: the PR's own CI run. Its result is recorded on the PR, since recording it here would cost another push.

**With PR #3802 (TASK-42689).** Both change `scripts/ci/tier_policy.py`, `Tests/CI/test_tiered_ci.py`, `scripts/ci/README.md` and `backlog/docs/lessons-testing-evidence.md`, in different places, and they merge without conflict. PR #3802 changes how paths and text are read inside `select_changes`, `_importers` and `_lanes`; this change adds `tested_base` after `changed_paths` and changes the range in `main`. Its README sentence about `select_changes(changed_paths(<base sha>, <head sha>), ...)` stays true; the base CI passes is now `tested_base(<merge sha>)`.

**TASK-43230 (PR #3837, on dev from 2026-11-29).** It made a dev PR's plan never full: the former broad reasons are `broad input` notes and warnings, the UI Fast Lane is added for UI source, and an empty change range runs the smoke set and the UI lane. This task's range still matters there: a stale range would note dev's files as broad inputs, run their tests, add the UI lane for dev's UI changes, and take places under the file cap. AC 2 and AC 4 were reworded for that policy, and AC 9 added. The measurements above are unchanged; they describe the selector before TASK-43230.

Not done: ADR-366 is not edited, because no rule in it changes. The README now holds the range.

Files: `scripts/ci/tier_policy.py`, `Tests/CI/test_tiered_ci.py`, `scripts/ci/README.md`, `backlog/docs/lessons-testing-evidence.md`, and this task.
<!-- SECTION:NOTES:END -->
