# Development, nightly and release CI (TASK-41564 / ADR-366)

This policy is **active**: the owner set `CI_TIERED_ENABLED=true` on 2026-11-23
(TASK-42521). Since 2026-11-29 (TASK-43230) a dev PR never runs the full lane
set unless it carries `ci:full`; it runs the UI Fast Lane on top of its sanity
checks when it changes UI source. Unset the variable to restore broad dev PR
gating. Execution uses GitHub-hosted runners. The owner canceled the entire
self-hosted CI effort and benchmark on 2026-11-17.

| Event | Checks | Blocking result |
| --- | --- | --- |
| PR into dev, opt-in unset | Existing artifact preflight and broad PR regression census | Existing Derived artifacts context |
| PR into dev, opt-in true | Preflight, CI contracts, core smoke, the PR's changed test files with a capped sample of their importers, the UI-gate test files that import a changed application module (within 120 s of recorded time), and smoke nodes for changed Chat/UI/Widgets/Notes/CSS sources; never the full lanes. A change that used to force the full run is a `broad input` note | Same context, fail-closed |
| PR into dev that changes UI source (`tldw_chatbook/UI/`, `Widgets/`, `css/`) or edits the `ui-fast-lane` job | The above plus the UI Fast Lane (all census shards) | Same context; the UI lane must pass |
| Dev PR labelled `ci:full`, opt-in true | What the PR runs without the label (the rows above), plus the existing broad census; no test command removed | Same context; the lanes and the light job must pass |
| Protected dev push, opt-in true | Preflight, CI contracts and core smoke on the merged tree | Push result; does not rerun every PR matrix |
| Nightly, changed dev | Existing broad census, all smoke selections, Library shell matrix and Backup_Recovery owner suites | Nightly regression **workflow conclusion**, including Library shell |
| PR into main | Broad regression, comprehensive core/UI suite, native lease contracts, package build and installed-distribution checks | Stable Derived context and release-only qualification verdict |
| Protected main push / manual TestPyPI publication | Comprehensive tests and package checks on that exact commit before publishing | Both publishing jobs need successful qualification |

The small smoke tier targets 5–10 minutes including setup and queueing; this is
not a measured server guarantee. The exact combined light-job invocation passed
1,974 tests with one intentional child-test skip in 156.48 seconds locally. After
rebasing onto #3529, all mapped selections plus CI contracts passed 1,977 tests
with one intentional skip in 184.02 seconds locally. These are different test
sets, not a speed comparison. The
isolated smoke union passed 291 cases in 68.98 seconds. Measure the hosted job
from creation through the required aggregate before reporting an end-to-end number. It covers representative seams, not
all transitive effects of a changed module. Most coverage is intentionally nightly.

The light job runs each selected file in its own pytest process, one after
another (Tests/CI and the `PARALLEL_SUITES` files on two or four xdist workers),
within 40 minutes. Since TASK-47841 (owner decision 2026-12-19: split
the job rather than raise that limit) it is a matrix: preflight writes
`light_shards`, one shard per `LIGHT_SHARD_FILES` (9) files with `Tests/CI`
counted as one, and each shard runs every Nth file of the selection
(`scripts/ci/run_light.py`), `Tests/CI` in the first. Most selections keep one
runner. PR #4274's 25 files, about an hour one by one, had been cancelled at
the limit four times.

## Selection and failure behavior

`scripts/ci/tier_policy.py` is the single selector; ADR-366 and its amendments
hold the full rule. It plans a pull request from what that pull request itself
changes: the tested merge commit (`GITHUB_SHA`) compared with its first parent,
the `dev` commit GitHub built the merge on, with
`git diff --no-renames --name-status -z`. The UI lane's detection reads the same
two commits. The preflight checkout (depth 2) already holds both, and the
printed plan's `range` names them. A tested commit that is not a merge of two
commits has no such range: like an empty one, it runs the smoke set and the UI
lane, with a `broad input` note. Dev's behind-PR rule still applies to that UI
lane: with `MERGE_QUEUE=on` and the PR head behind `dev`, it waits for the
queue's rebase.

The event's `pull_request.base.sha` is not used. GitHub does not move it when
`dev` moves, so on a branch that has fallen behind, a diff from it also holds
`dev`'s own commits. PR #3799 changes 4 files; marked ready for review 54
commits behind, it was planned from 66 and ran the full CI for a test file only
`dev` had changed (TASK-42809, which also has the measured frequency). Since
TASK-43230 such a range would no longer run the full CI, but it would still note
`dev`'s files as broad inputs, run their tests, and add the UI lane for `dev`'s
UI changes. It can also leave out the PR's own tests: the light job runs at most
`LIGHT_FILE_CAP` test files, and `dev`'s files compete for those places as if
the PR had changed them. PR #3961
changes 7 files; its stale range listed 458 paths and 101 targets, left out the
PR's own pane-preference file and all 14 of its Library focus cases, and timed
out after 40 minutes. Its first-parent range gives 21 targets
(`Docs/Development/codebase-audit.md`, "CI smoke selection on an older branch").

To compute a tested merge's plan locally, check that merge commit out and call
`select_changes(changed_paths(tested_base(<merge sha>), <merge sha>), Path.cwd())`.
A run from before TASK-42809 printed the plan of the recorded base instead, so
its printed plan can differ.

Without `ci:full`, a dev PR never selects the broad run (TASK-43230). It used to,
and now records a `broad input: <reason>` note, when it changes:

- CI, build or pytest configuration: `.github/`, `scripts/ci/`, `packages/`,
  `pyproject.toml`, `requirements*.txt`, and `conftest.py` or `pytest.ini` at any
  depth;
- anything a `conftest.py` loads, transitively, such as the profile harness and
  the shared doubles, and any data file or unimported helper a conftest (or a
  file it loads) names by a directory-qualified literal its path ends with, by
  module name, or from beside it;
- anything in a `migrations` directory, or application code (a `DB` module
  included) with uppercase DDL, `PRAGMA user_version` or an
  `UPDATE db_schema_version`;
- guard and budget data under `Tests/Architecture/` or `Tests/Performance/`;
- its own test files that no PR lane runs whole, or that a lane deselects nodes
  from, splits across steps or runs only on push or nightly;
- a test module, helper or data file with a dependent that a PR lane (or a push or
  nightly job) runs but the light job cannot (heavy, deselected, split or
  push-only), when nothing laned of it runs after the caps;
- a removed or moved application file, or a type-changed or unmerged path.

The plan still runs what the light job can of such a change: its subsystem's
smoke nodes (for a removed module too), the PR's own changed test files the
light job can run, and the samples of their dependents. An own test file the
light job cannot run (no lane runs it whole, a lane deselects or splits it, or
only push or nightly jobs run it) is noted and not run. A changed or deleted
`Tests/**/conftest.py` runs one test file below its directory when nothing
selected is there: a smoke file first, else the first one by path that a PR
lane runs and the light job can run (where no lane runs one, a note says only
the release run covers it). A removed `tldw_chatbook/` module runs the Tests
files that still import or name it, as a sample. Preflight annotates each
broad input with a "Broad input (consider ci:full)" warning and writes the
tier, its reason and the UI lane decision to the job summary. Only `ci:full`
runs the broad lanes on a dev PR, next to this selection (TASK-60143).

Everything else runs light:
- preflight, `Tests/CI`, the smoke set and a touched subsystem's smoke nodes;
- the PR's changed test files;
- the test files that import or read what changed. Imports are resolved by
  module path, and the search runs breadth first through helpers. A helper
  nothing imports (a child process, a spec-loaded file), changed or met on the
  way, is read like data: the files that name it as a whole word are its
  dependents. With at most 8
  runnable dependents, all of them run. With more, the change is sampled: only
  dependents a PR lane runs, since 4,707 of the 5,872 test files are in no lane
  and run only at release. A PR samples at most 8 files in all, and runs at most
  20 test files: its own changed files first, then the rest in turn. When no PR
  lane runs any dependent, the plan stays light and says so. The plan's reason
  names what was sampled, skipped or cut.
- the UI-gate (census) test files that import a changed application module,
  when the PR holds no UI source (TASK-45217). For each added or modified
  `tldw_chatbook/**/*.py`, the census test files that import it or name its
  dotted module are taken cheapest first, by the UI lane's recorded seconds in
  `scripts/ui_lane_durations.json` plus 5 s for the file's own pytest process.
  A file with an entry the recording has not timed is never added: the
  lane's deal guesses 6 s for such an entry, and one untimed whole file took
  about 340 s in a serial UI lane. They are dealt in turn
  across the changed modules, and a file is added only while it fits what is
  left of 120 s (`GATED_BUDGET_SECONDS`) and of the 20-file cap, after
  everything above. A file listed in the census by node runs those nodes. With
  UI source in the change the UI lane runs the whole census instead, and
  without a readable recording nothing is added. The reason says how many ran,
  and how many it left out because they are not yet timed (unless the deal
  ended at the file cap).
  It is a sample: a file dearer than the budget or not yet timed (the
  recording is refreshed by hand), and a test that reaches the module only
  through another application module, are left to the nightly.

Docs and backlog changes run preflight and smoke only. The nightly and release
runs are the broad gates.

Windows and Linux compute the same plan from the same files: the selector keys
the tree by git's forward-slash paths and reads it as UTF-8 (TASK-42689). It
reads the files on disk, untracked ones included. So to get the `targets`,
`reason` and `broad` list that CI's Linux job prints for a light dev PR, check
out the PR merged into its base commit (a branch head that already contains that
commit is the same tree) with nothing uncommitted or untracked, and run
`select_changes(changed_paths(<base sha>, <checked-out sha>), Path.cwd())`.

The UI Fast Lane runs on a dev PR when preflight's `ui` output is `true`: the
PR changes a file under `UI_SOURCE_PREFIXES` in `tier_policy.py`, or a line
inside the `ui-fast-lane` job of `derived-artifacts.yml` (located from the
`-U0` diff hunks, each side in its own version of the file), or what the lane
installs: `pyproject.toml`'s `[project]` dependencies or a root
`requirements*.txt` (`UI_DEPENDENCY_MANIFESTS`). `Tests/UI`, the
census and its scripts do not trigger it on their own. An empty change range,
or anything the detection cannot read, runs the lane: YAML anchors in the
workflow, a line break other than LF or CRLF (YAML counts it and git does
not), a UI lane job named as a key the locator does not read as its
header (a quoted key, other indentation, a flow mapping), or a column-0 line
that is not a workflow top-level key or comes after `jobs:`. CRLF line ends
are read as LF, so their edits are placed in their jobs. Superseded PR runs
are cancelled by `merge-queue.yml`'s `cancel-superseded` job, not by
`cancel-in-progress`, so the queue's approving tick is never cut off.

A malformed range fails preflight. An empty diff runs smoke and the UI lane.
Missing selected tests, missing or inconsistent outputs (`ui` included),
skipped expected jobs and cancellations cannot turn the required aggregate
green; a lane the tier skips may be skipped. No required workflow uses path filters. Required
preflight executes the pinned Ruff F gate and debt ratchet; the standalone lint
workflow remains available.

For a CI, harness or schema change that should prove itself on the full run,
and for semantic high-risk changes whose filenames do not reveal their effect,
apply `ci:full` before the next push or reopen the PR after applying it. The label
adds the broad lanes when the next normal PR event runs; applying a label alone
does not start another run. Do not dispatch a gate to satisfy PR protection.

The lanes run fixed lists of tests, so a labelled PR still does not run every test
it could break. Unless a lane names them, it leaves out:

- tests that only the PR's app changes affect: the selection follows changed files
  under `Tests/`, and for app code adds only smoke tests, UI-gate files and, for a
  deleted module, a sample of the tests that still name it;
- test files past the light job's 20-file cap (the PR's own come first), and those
  it cannot run;
- test files that depend on a changed file, when more than eight do;
- a new test in a file that a lane lists test by test, until a lane lists it.

The job summary names the first five of the PR's own files past the cap, whether
or not a lane runs them.

## Nightly and immutable evidence

`regression-nightly.yml` is a small default-branch-owned dispatcher at 09:17 UTC
(01:17 PST / 02:17 PDT). It skips a dev SHA only if a matching `Nightly regression`
run succeeded or is still active. Failed/cancelled/skipped runs retry next night.
API errors fail the dispatcher. The actual verdict belongs to the dispatched
Derived Artifacts run, **not the dispatcher**. All its jobs use that run's
immutable checkout SHA. A concurrent dev push may advance the selected snapshot;
no job checks out mutable `dev` independently.

The old `nightly-deep.yml` remains disabled. This new nightly preserves the current
regression census, not the full Tests tree or the old deep cross-platform matrix.
Comprehensive core/UI plus the existing native lease checks run for releases;
other platform-specific qualification workflows remain separately available.
Smoke, regression and release jobs use hosted runners. The light job directly
selects `ubuntu-latest`, including fork PRs. Existing broad workflows select
their hosted defaults with `CI_TEST_RUNNER` and `CI_CONTROL_RUNNER` unset.

## Rollout (do not skip steps)

The owner set the variable on 2026-11-23 (TASK-42521). These steps remain as the
planned activation record and the checklist for re-enabling it after a rollback.

1. Rebase only this policy onto current dev and retain a successful hosted full
   PR gate as the timing baseline. The earlier #3529 result is historical
   evidence from the canceled local-runner topology and does not measure the
   current hosted rollout. The canceled #3532 benchmark and #3537 migration
   impose no wait on light CI. Preserve current queue and review requirements.
2. Run affected workflow contracts and actionlint. Run one normal full PR gate
   for this policy head. Keep `CI_TIERED_ENABLED` unset throughout preparation.
3. Merge the policy into dev. Promote only `regression-nightly.yml` to default
   main in a dedicated reviewed bootstrap PR; a cron present only on dev does
   nothing. Check that the workflow is active in GitHub.
4. Dispatch the nightly workflow and inspect the **resulting** Nightly regression
   run on dev. With opt-in still off it runs broad regression, Library shell and
   every light selection, proving both coverage paths before cutover. Retain SHA,
   job conclusions, runner identities and wall time; don't treat dispatch success
   as test success. Check the next scheduled execution as well.
5. Qualify one exact release candidate through a safe PR or run
   `gh workflow run derived-artifacts.yml --ref <candidate-branch> -f release=true`.
   Pin and retain the resulting event SHA. This calls comprehensive tests and
   package/install checks, with no publication job in the workflow. Do not publish to PyPI/TestPyPI or merge a product release merely to test.
   Require `Derived artifacts reproduce from their sources` and the nested
   `Full release qualification` verdict on main, bound to GitHub Actions, with
   strict/latest-base and admin enforcement. Verify both exact emitted contexts
   on the main PR; the skipped release wrapper is not the verdict. The extra
   existing verdict prevents earlier dev-push smoke from serving as release
   evidence under the shared Derived name. Read/merge with existing
   rulesets rather than overwriting them. A read on 2026-11-13 found no legacy
   branch protection on main; its active `safe` ruleset only prevents deletion
   and force pushes. Recheck both protections and rulesets during activation.
   Qualify comprehensive tests and packaging before release. Ensure dev requires
   PRs and has no direct-push bypass; post-merge smoke relies on that boundary.
6. Before activation, repeat the live check of current heads, required-status
   association, resolved reviews, mapped/unknown/high-risk/fork routing,
   fail-closed missing/skipped/cancelled outcomes, nightly SHA/all jobs/active
   schedule/deduplication/retry, release SHA/tests/package dependencies,
   branch protection/admin enforcement and hosted runner selection.
   Enable `CI_TIERED_ENABLED=true` only after these checks pass. Verify normal
   mapped-source PR selection; a former broad input staying light with its
   `broad input` note, annotation and job summary; the UI lane on a UI-source
   PR and not on others; `ci:full` running the full lanes and the light job;
   and post-merge smoke. Compare measured wall time with the broad baseline.
   Clear the flag if cutover fails.

Clearing `CI_TIERED_ENABLED` restores broad dev PR gating and the former dev-push
Library shell cadence. Existing runs keep their original selection. Keep nightly
coverage active during rollback. Release publication remains fully qualified;
do not remove those dependencies to make a failed release publish.

Weekly or every-other-week release timing is a human decision. No timer promotes
dev, updates main, uploads a package, or grants auto-merge.
