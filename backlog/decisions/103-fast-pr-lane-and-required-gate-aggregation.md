# ADR-103: Fast PR lane and required gate aggregation

Status: Accepted (amended 2026-08-30 for admin/current-base enforcement); amended 2026-09-27 (nightly disabled, guards removed, GGUF evidence narrowed); amended 2026-10-28 for bounded UI capacity
Date: 2026-08-29
Related Tasks: [TASK-24403](../tasks/task-24403%20-%20Fast-PR-lane-preserves-required-gate-and-full-coverage-cadence.md), [TASK-25705](../tasks/task-25705%20-%20Reconcile-diagnostic-inventory-and-enforce-the-dev-required-gate.md)
Supersedes: N/A

## Proposed tier-policy amendment (2026-11-13)

[ADR-366](366-tiered-development-and-release-ci.md) records the owner-requested
opt-in dev smoke, nightly regression and exact-candidate release policy. Existing
requirements below remain active until that rollout qualifies and is enabled.

## Decision

### Amendment 2026-10-29: observe qualification cost (TASK-38100)

The owner requested the remaining CI audit improvements. Add one checkout-free
reporting step after the existing aggregate verdicts, with actions-read permission
and a one-minute step limit. This diagnostic alone tolerates failure; every
verdict and prerequisite stays fail-closed. It adds no runner job or test skipping.

Report observed completed-job execution minutes for the current attempt and all
recorded attempts separately, plus created-to-start job wait. Deduplicate job IDs,
exclude skipped jobs, and disclose unavailable/inverted times and the exclusion
of the running aggregate and later queue tick. This is not a billing estimate.
Warn above 500 cumulative observed runner-minutes (the audit's 397-minute median
first attempt plus roughly 26 percent headroom), without failing or shortening
qualification. Reassess against hosted observations when coverage grows.

Spec: `Docs/superpowers/specs/2026-10-29-ci-cost-reporting.md`.
Plan: `Docs/superpowers/plans/2026-10-29-ci-cost-reporting.md`.

### Amendment 2026-10-29: preflight before test fan-out (TASK-38413)

The owner approved early rejection after the backlog audit measured a median
209-minute gate and 397 runner-minutes per successful first attempt. Move all
13 artifact guards to a preflight job before the application lanes; retain
their ordering and report-all behavior. Preflight also runs the existing static
selector-overlap and node-resolution tests with pytest/PyYAML only and without
application conftests. This narrowly replaces the historical install-free
checker-job constraint; application dependencies and selected tests do not change.

Every application lane needs successful preflight. The stable required context
is a verdict-only aggregate with `always()`, explicitly rejecting unsuccessful
preflight on every event and unsuccessful selected test lanes. Artifact guards
still run on pushes and queue kicks, and full manual dispatch semantics remain.
Moving checks earlier is preferable to duplicating them, broad path filtering,
larger timeouts or shrinking the test census. It adds a small serial preflight
to passing runs while preventing invalid runs from launching 34 application jobs.

Spec: `Docs/superpowers/specs/2026-10-29-ci-preflight-and-superseded-runs.md`.
Plan: `Docs/superpowers/plans/2026-10-29-ci-preflight-and-superseded-runs.md`.

Pull requests into `dev` use one serial, minimal-dependency fast-test job whose
result is aggregated by the existing required `Derived artifacts reproduce from
their sources` context; comprehensive test coverage runs on `main`, manual
events, and a dedicated default-branch-owned nightly workflow instead of every
pull-request update.

   (Clarified 2026-09-27: since TASK-32908 the fast test runs as two parallel jobs,
   PR Fast Lane and UI Fast Lane; see Consequences.)

## Amendment (2026-08-30, TASK-25705) — adopted

The `dev` protection rule applies the existing required context to
administrators and requires the result against the latest base revision:

- `enforce_admins` is enabled; and
- required status checks use strict/latest-base enforcement.

The required context remains `Derived artifacts reproduce from their sources`.
No workflow name or prerequisite relationship changes in this amendment.

This closes a reproduced enforcement gap. PR #2228 merged into `dev` at
15:40:01 UTC while its required workflow was still queued: the fast lane did
not start until after the merge and the derived-artifact job did not start
until approximately 15:48 UTC. The merge introduced persistent-diagnostic
owners without regenerating their canonical inventory, leaving the checker
and its dependent summarization privacy boundary red. The required workflow
correctly detected the drift after merge, but branch protection had
`enforce_admins=false` and `strict=false`, so an administrator could merge
before that evidence existed and a result from a stale base could satisfy the
rule.

Repository-wide generated artifacts compose across pull requests. A required
artifact check therefore protects the branch only when every merger is bound
by it and its result describes the current base. The additional queue/rebase
cost is accepted: administrators wait for the same gate as other contributors,
and a base update may require a fresh result before merge. Force-push policy is
unchanged by this amendment.

**Note (2026-09-27):** the owner relaxed strict to `false` on 2026-09-12, recorded
in `backlog/docs/branch-protection-baseline.md` but not here. The owner restored
strict to `true` on 2026-09-27 after stale-base merges caused breakage, so this
amendment's rule is in force again. See the baseline doc for the reasons and
the runner-starvation root cause found the same day.

## Context

The account-wide CI investigation in TASK-22250 found that `tldw_chatbook`
generated approximately 93% of the account's runner use. One ordinary pull
request can request about thirteen concurrent runners after its core/UI shard
limits and focused guards are counted. Two active pull requests can therefore
exceed the former twenty-runner account ceiling, and several active pull
requests can still create avoidable queueing after the account's GitHub Pro
upgrade raised that ceiling to forty.

Trigger deduplication removed redundant `dev` push and permanent promotion-PR
runs, but each real pull-request update still launches the complete six-shard
core and twelve-shard UI matrices plus specialized jobs. Raising account
capacity does not bound that demand.

The `dev` protection rule currently requires only the stable job context
`Derived artifacts reproduce from their sources`. Adding a new required context
would be operationally unsafe: existing pull-request head commits may never
have reported it and can remain waiting for an expected check. Folding package
installation and tests directly into the existing artifact job would avoid
that rollout problem but would destroy the job's intentionally install-free,
roughly ninety-second diagnostic contract.

Repository paths cannot safely select which PRs need tests. Tests consume
files under `Docs/` and `backlog/`, including directory globs, so documentation-
only heuristics can silently skip load-bearing inputs.

The repository's default branch is `main`, but the schedule added to
`test.yml` during TASK-22250 exists only on `dev`; the live `main` version has no
schedule. GitHub evaluates schedules only from the default branch, and the API
shows that this configuration has created no scheduled `Tests` runs. Nightly
coverage therefore needs its own workflow installed on `main`, not merely a
cron entry on `dev`.

## Alternatives Considered

| Option | Why rejected |
| --- | --- |
| Add `PR Fast Lane` as a new required branch-protection context immediately | Existing PR heads may not report the new context, leaving them permanently waiting unless branches are rewritten or PRs are reopened. |
| Install dependencies and run tests directly inside the existing derived-artifacts job | It mixes unrelated ownership, removes the install-free diagnostic path, and makes artifact drift harder to distinguish from environment/test failures. |
| Keep full matrices on every PR and rely on the forty-runner Pro ceiling | The workload remains unbounded across active PRs and can still consume the whole account pool during ordinary bursts. |
| Select tests from changed paths | Documentation and Backlog files are test inputs; path heuristics have already been reviewed and rejected as unsound in this repository. |
| Reduce only matrix shard counts | Fewer shards reduce instantaneous fan-out but retain hours of setup and execution per PR, so several PRs still monopolize the shared pool. |
| Leave the nightly schedule inside `dev`'s `test.yml` | GitHub does not schedule a workflow version that exists only on a non-default branch, so this preserves an intention rather than a running control. |
| Merge all of `dev` to `main` only to activate nightly | It couples CI activation to every unreleased product change; a dedicated workflow can be promoted independently as one reviewed file. |

## Consequences

- The existing required job name remains unchanged, so branch protection needs
  no migration and existing PRs are not stranded.
- The fast-test jobs and derived-artifact job remain separate. The required job
  declares both fast lanes as prerequisites, runs with `always()`, and fails
  explicitly on pull requests unless both prerequisite results are `success`.
- The required workflow runs its test lanes in parallel, then the install-free
  derived-artifact checks. As amended on 2026-09-27 that was two fast lanes
  (at most two runners at a time), three runners with the one routine
  path-scoped guard (perf-guard), instead of approximately thirteen. It has
  grown since: the UI lane currently runs 17 shards, all 17 at once (TASK-37236, TASK-37266..37268, TASK-43400 and the
  dated capacity amendments below), the Console P0 gate is a third lane (TASK-33621.27), and the PR
  Fast Lane's admission-sensitive half (two jobs since TASK-35575, three since Roleplay frame B2b,
  four since owner decision 2026-11-18, five since Roleplay frame B3), the Dreams
  tracking tests, the Dreams and Guardian boundary contracts, the
  Architecture guard contracts, the architecture-review tests, the
  recovered suites, the MCP workbench files, native plugin recovery UI, and
  project-index contracts are jobs of their own
  (TASK-34916, TASK-34929, TASK-34986, TASK-38989, PR #3399, owner decision
  2026-11-06, TASK-38716, owner decision 2026-11-28, TASK-41217, owner decision
  2026-11-18, TASK-36423, Roleplay frame B3's owner decision O5 of 2026-11-29), so an
  ordinary unlabeled,
  non-GGUF PR now requests 36 test runners in parallel, 37 with perf-guard
  (see the dated notes below).
- That figure is not a global maximum. The two path-scoped GGUF
  evidence matrices can add six jobs, and a synchronize event on a PR carrying
  the opt-in TASK-19637 label can add three more. Those exceptional evidence
  suites retain their explicit contracts.
- The original rollout allowed unchanged PR heads to retain a previously
  reported required result until their next pull-request event. The 2026-08-30
  amendment ends that grandfathering for merge eligibility: the required
  result must now describe the latest `dev` base and applies to administrators.
- The fast lane runs at the supported Python and Textual floor with only core
  application dependencies and explicit test utilities. Optional ML, document,
  and browser stacks remain outside the PR gate.
- Full-tree coverage remains mandatory, but moves to events with bounded
  cadence: `main` pushes, explicit manual dispatch, and a dedicated
  `nightly-deep.yml` installed on default-branch `main` that checks out `dev`.
- The nightly workflow resolves `dev` once and passes that immutable SHA to all
  five matrix legs. Each leg records the SHA, so one cross-platform verdict
  cannot silently combine commits when runners start at different times.
- The change is activated through two atomic PRs: the first changes the `dev`
  PR policy and prepares the reviewed nightly workflow; existing TASK-19600
  promotes only that identical workflow file to `main`, where GitHub can
  actually schedule it.
- The candidate target list must remain non-overlapping. Pytest has silently
  collapsed a directory argument when a file inside that directory was also
  listed, so collection count is part of verification evidence.
- A future change to the required context name, prerequisite relationship,
  event cadence, or fast-lane dependency boundary must update ADR-103 or
  supersede it.

## Links

- [TASK-24403](../tasks/task-24403%20-%20Fast-PR-lane-preserves-required-gate-and-full-coverage-cadence.md)
- [TASK-25705](../tasks/task-25705%20-%20Reconcile-diagnostic-inventory-and-enforce-the-dev-required-gate.md)
- [TASK-19600](../tasks/task-19600%20-%20Nightly-deep-test-tier-has-never-fired-cron-registers-only-from-the-default-branch.md)
- [Fast PR lane design](../../Docs/superpowers/specs/2026-08-29-fast-pr-lane-design.md)
- [TASK-22250](../tasks/task-22250%20-%20CI%20runs%20are%20swept%20by%20simultaneous%20burst%20cancellations.md)

## Amendment (2026-09-27): nightly disabled; duplicated guards removed

- **Full-tree cadence change.** `nightly-deep.yml` was disabled with
  `gh workflow disable` on 2026-09-27 (owner decision). It had produced 0 complete
  runs in 8 nights while using about 22% of the account's runner-minutes and 64% of
  its macOS minutes. Until CI throughput sub-project 3 restores it (`gh workflow
  enable`, once a run can finish and report), full-tree coverage comes only from
  `main` pushes and manual dispatch. The last `main` push was 2026-09-14. This
  records the loss rather than hiding it; the nightly had not produced a complete
  verdict before the change either.
- **Guards.** `css-bundle-guard.yml` and `backlog-guard.yml` were deleted. Their
  checks already ran inside the required job on every pull request and on every
  `dev`/`main` push. The Consequences runner count above is updated to match.
- **GGUF evidence narrowed.** `task-2062-1`/`-2` evidence workflows no longer fire on
  `app.py`, `config.py` or `css/**` edits (about 244 of the PR merges that triggered
  them in 30 days). They still fire on GGUF code, their own tests, `pyproject.toml`
  (the only native macOS/Windows install signal a PR gets) and the shared
  test-harness files they import. Their UI test files are not in the PR gate's UI
  census because neither is green on the fast lane's minimal dependency set (all 11
  failures are `RecoveryRequired: raw_source_selection_changed`). So until that
  harness gate is fixed (CI throughput sub-project 3), an edit confined to `app.py`,
  `config.py` or `css/**` does not exercise the GGUF screens on any PR.
- **GGUF source evidence narrowed again (2026-10-11, owner decision).** `task-2062-2` no longer
  fires on `Tests/UI/app_factory.py` or `Tests/private_profile.py`. In the 13 days after the
  first narrowing, 110 of its 230 runs (1,706 of 3,903 runner-minutes) were fired by those two
  files and no other trigger path. The two-week review (TASK-33160) measured the changed
  workflows at 70% below baseline against an 80% target; replaying those 13 days without the two
  paths gives 82%. `pyproject.toml` and both `conftest.py` files still trigger both workflows.
  The gap this adds: an edit confined to `app_factory.py` or `private_profile.py` does not
  exercise the GGUF source screens on any PR.
- **Strict.** Restored on 2026-09-27 (see the note under the 2026-08-30 amendment).
- Spec: `Docs/superpowers/specs/2026-09-27-ci-conflicts-and-waste-design.md`.

2026-10-03: the required check is now also started by the merge queue's `workflow_dispatch` (input `pr`); see ADR-218.

2026-10-10 (TASK-33621.27): the UI census (`scripts/ui_pr_gate_census.txt`) may list
one test's pytest node id as well as a whole file, so a P0 regression test whose
file is too slow for the lane can be gated on its own. The census checker
verifies a node id's file still defines the test, rejects an entry with
whitespace, rejects a node id beside its own whole file (the overlap rule
above), and resolves a bracketed parametrize id statically, refusing one it
cannot resolve. The same overlap helper pins every PR-lane pytest step.

The Console review's P0 regression tests run in the census (mounted
private-profile node ids) and in a third parallel lane, `console-p0-gate`
("Console P0 regression gate"), with the PR Fast Lane's plugin set and its
sandboxed / admission-sensitive split. They first went into the PR Fast Lane,
which then took 33m41s of its 35-min cap (run 38064483856). The required check
now `needs` all three lanes and fails when any of them is not `success`. This is
one more runner per PR: the PR Fast Lane, four UI shards and the P0 gate make
six concurrent test runners, then the aggregate.
`Tests/CI/test_console_p0_regression_gate.py` pins where each P0 test runs. The
required context name, event cadence and dependency boundary are unchanged.

2026-10-14 (TASK-34916): the PR Fast Lane's admission-sensitive pytest invocation
runs in its own job, `pr-fast-lane-admission` ("PR Fast Lane (admission-sensitive)"),
with the same install line, the same targets in the same order, and the same 35-min
cap; the required check `needs` it and fails when it is not `success`. Over 90
pull-request runs to 2026-10-14 the two invocations in one job took median 31.5 /
max 39.5 min and four runs were cancelled at the cap; each half replays at max
20.8 and 20.1 min. One more runner per PR: seven concurrent test runners, then
the aggregate.

2026-10-14 (TASK-34917): the UI Fast Lane runs six round-robin shards (was four);
the census and its order are unchanged. Four shards measured shard 3 at max 19.7
min against the 20-min cap; a replay of 26 PR runs' shard logs put the heaviest
shard at 17.4 min with five and 14.1 with six. Two more runners per PR: nine
concurrent test runners, then the aggregate.

2026-10-14 (TASK-34929): `Tests/Dreams/test_track_service.py`, in no pull-request
lane before, runs whole on every pull request in its own job, `dreams-tracking`
("Dreams tracking tests", 20-min cap, the PR Fast Lane's plugin set); the required
check `needs` it and fails when it is not `success`. It is not path-filtered: the
file also imports Notifications, Scheduling and the egress guard, and a skipped
job would fail the aggregate's verdict. Its own job, so no existing lane moves
toward its cap; its first run (38588725796) took 6m50s. One more runner per PR:
ten concurrent test runners, then the aggregate.

2026-10-14 (TASK-34986): PR2921's two Dreams/Guardian steps ("Run Dreams and
Guardian boundary contracts", "Run Dreams admission-sensitive contracts") run in
their own job, `dreams-boundary` ("Dreams and Guardian boundary contracts"),
moved verbatim from `console-p0-gate` with the same install line and 20-min cap;
the required check `needs` it and fails when it is not `success`. With them the
Console P0 regression gate measured median 16.1 / max 18.7 min over 76 PR runs
and was cancelled at the cap twice; replaying the 76 runs, the gate keeps median
11.6 / max 13.9 min and the new job takes median 5.2 / max 6.7. In the two cancelled
runs the gate's own steps took ~17.5 (a failing run) and ~16.1 min with setup, so
its worst case keeps about 4 min of headroom. One more runner
per PR: eleven concurrent test runners, then the aggregate.

2026-10-14 (TASK-33007, PR #3057): Phase 7 of the model-configuration redesign
took the UI lane to ten shards (was six). Its 92 census entries sit at the census
tail, ordered by `scripts/ui_lane_shard_replay.py`, and are 66-72 of the
lane's 109-119 pytest minutes in the PR's three CI runs. Replayed over eight
runs' shard logs (those three and five six-shard runs after TASK-34917), each
file at its slowest, the heaviest shard carries 15.2 pytest minutes with nine
shards, 13.7 with ten and 12.4 with eleven, plus ~1.1-1.7 min of setup. Ten is
the fewest that leaves a hung private-profile test's ~3.3-minute report room
under the 20-min cap, as TASK-34917 requires (~15.4 + 3.3 of 20). Four more
runners per PR: that made fifteen concurrent test runners per PR, then the
aggregate, and the matrix sets no `max-parallel`. Those runners bear on the
required check's wall-clock tail that TASK-34917 and TASK-34916 left open for an
owner decision; the owner chose to land the ten shards without `max-parallel`
(2026-10-15).

2026-10-19 (TASK-35575, owner decision): the PR Fast Lane's admission-sensitive
suites run in two jobs. `pr-fast-lane-admission` keeps the 41 targets `dev` had;
Phase 9 of the model-configuration redesign put its 54 (the 52 moved, plus
TASK-33666's two Stop-claim nodes) in a second job,
`pr-fast-lane-admission-2` ("PR Fast Lane (admission-sensitive 2)"), with the same
install line, 35-min cap and `--timeout=300`; the required check `needs` it and
fails when it is not `success`. With all 93 in one job, PR #3169's two runs took
29.8 and 27.4 min of the 35, so one hung test's ~5.3-minute report would have
passed the cap. Over 20 PR runs (2026-10-18/19) `dev`'s 41 alone took median
17.5 / max 20.0 min; the 52 alone ran in 266.9 s serial in the job's install set.
One more runner per PR: that makes sixteen concurrent test runners per PR, then
the aggregate.


2026-10-20 (TASK-35834): thirteen UI shards replace ten, retaining the serial
round-robin checker, all gated tests, dependencies, 20-minute job cap,
180-second test timeout and fail-closed aggregation. TASK-35834: thirteen UI
shards. At that point the total was nineteen concurrent test runners per PR,
twenty including perf-guard. Historical counts retain their dates.

The model-defaults whole-file selector becomes all 16 function selectors,
including every parameter case (415 -> 430 census entries). Only the existing
92-entry Phase 7 block is rebalanced; its first entry stays fixed. Two green
runs' worst file/node costs project 995s pytest at ten shards, 829s at twelve,
774s at thirteen and 797s at fourteen. Adding 110s setup and 15% runner variance
makes thirteen the smallest evaluated layout below the 1020s acceptance cap
(1000s). More shards are not monotonically better. All duration phases are
logged to correct node attribution; unknown costs in older top-25 logs share
only the unmeasured file remainder. Hosted qualification, including three
post-change PR attempts, is recorded in the TASK-35834 QA report.


2026-10-23 (TASK-36454..36458 CI qualification): repeated 20-minute UI job
cancellations require the existing replay/reorder/add-capacity policy. Current
UI lane at that checkpoint: 17 shards, with 23 eligible test jobs per PR;
Perf Guard can add one more. This is a scheduling count, not a concurrency or
queue-latency guarantee. Every selected test, the serial minimal-dependency
checker, 20-minute job cap, 180-second test timeout and fail-closed aggregate
remain unchanged. Timing qualification and the bounded inherited reordering
are recorded in the pending-draft QA report; no hosted pass is implied here.

Worst-observed file/node timing replay over the two recorded layouts requires
at least 17 shards even with ideal balance under the existing 1020s target
(110s setup reserve plus 15% variance). The selected bounded reordering projects
999.83s at seventeen; this is an estimate requiring current-head hosted CI.
The first 181 and last 104 census entries stay fixed, with all 720 unique
selectors preserved. See [qualification evidence](../../Docs/superpowers/qa/2026-10-23-textual-pending-draft-followups.md).

The same follow-up later appends two completion-safety regressions after the
original 720 positions (722 selectors total). The seventeen-shard matrix,
existing caps and aggregation policy stay unchanged; the QA report separates
the earlier passing component timings from final-head qualification.


## Amendment (2026-10-28, TASK-37236): smaller slices with bounded concurrency

At that checkpoint the UI lane had 28 shards and 34 eligible test jobs per PR.
The UI matrix sets `max-parallel: 17`; the six other required application lanes
therefore retain a peak of 24 test runners, or 25 with Perf Guard (23 and 24 before Roleplay frame B2b's third admission lane).
Eligible job count and peak concurrency are distinct. The existing required
aggregate waits for all 28 shards; every shard stays serial with the same
minimal dependencies, 20-minute job cap and 180-second test timeout. No selected
target, gate or failure condition is removed. The 1,140 census entries are
conserved exactly once, including complete parameter selections.

Three observed 17-shard layouts failed through timeouts despite limited-prefix
reordering; separate assertion failures remain failures to repair, not timing
passes. The last observed checkout consumed 289 seconds in shard 1 and 131 in
shard 13 before pytest could use the remaining job budget. Call-only tail models
also omitted roughly 50–145 seconds of per-case teardown in many jobs. Keeping
most positions fixed and treating checkout variance as a fixed per-shard cost
did not provide reliable capacity.

Use the existing `scripts/ui_lane_shard_replay.py` progress and all-phase costs
at their worst observation across the retained runs, then deterministic
longest-processing-time placement over the complete census. The measured
workload is 16,850.38 seconds including a 120-second allowance for TASK-37235's two
new native controls (116.644 seconds in actual loaded local Windows XML).
That local measurement is an allowance input, not hosted capacity proof. Comparing
17, 18, 20, 22, 24, 26, 28 and 30 shards makes 28 the smallest tested layout
meeting the existing 1,020-second target with a 310-second setup/checkout reserve
and 15 percent work variance: `602.73 * 1.15 + 310 = 1003.14` seconds. This remains
a forecast requiring actual final-head hosted CI. Update the projection if the
new control measurement exceeds its allowance; no hosted pass is inferred.

The additional eligible jobs can run in a later wave. This adds checkout/setup
work and can lengthen the tail of a workflow, but it preserves instantaneous
runner demand and avoids repeated whole-matrix retries or timeout increases.
Keeping 17 shards with the measured LPT ordering forecasts 1,450.75
seconds under the same reserve/variance basis; increasing the job timeout would
hide the capacity problem. Raising simultaneous UI runners would increase
account-wide queue pressure, so the concurrency ceiling stays 17.

GitHub's native [matrix concurrency control](https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/run-job-variations#defining-the-maximum-number-of-concurrent-jobs)
bounds simultaneous matrix jobs independently of the number of variations.
CI contracts pin the ceiling, matrix membership, eligible-versus-parallel
counts, unchanged limits and the fail-closed aggregation. Task and QA records
retain the failed runs, exact selected-target conservation, measured replay
inputs and scoped Superpowers review. This amendment implements the existing
replay/reorder/add-capacity policy rather than creating a second required gate.

Even ideal balance at 27 shards has a lower-bound forecast of 1027.70 seconds under the same assumptions, above the target; 28 is therefore the smallest feasible count in this model, not merely the first sampled success.

## Amendment (2026-10-28, TASK-37266..37268): enroll native publication and export controls

Current UI lane: 17 shards. The current total is 36 eligible test jobs per PR
(2026-11-02: includes the third admission-sensitive lane; 2026-11-06: and the
Architecture guard contracts job, TASK-38989, and the architecture-review
tests' own job, `pr-fast-lane-arch`, split out of the PR Fast Lane at its
35-min cap, PR #3399; 2026-11-07: and `recovered-suites` and four more UI
shards, below; 2026-11-13: and two more Console P0 profile jobs, TASK-40724;
2026-11-15: and two more UI shards and native plugin recovery UI, below;
2026-11-17: and four more UI shards, below; 2026-11-24: and a fourth Console
P0 profile job, TASK-42533, below; 2026-11-28: and the MCP workbench files'
own job, `pr-fast-lane-mcp-workbench`, TASK-38716, below; 2026-11-29: and a
fifth admission-sensitive job, Roleplay frame B3, below; 2026-11-30: and 25
fewer UI shards, TASK-43400, below; 2026-11-11: and project-index contracts,
TASK-36423, below).
As of this amendment, the `max-parallel: 17` ceiling (18 since 2026-11-07,
19 since 2026-11-15, 21 since 2026-11-17, below), minimal dependencies, serial execution, 20-minute job cap,
180-second test timeout and fail-closed required aggregation remain unchanged.
2026-11-30 note (TASK-43400): that list no longer describes the lane. It runs
17 shards at `max-parallel: 17` under a 45-minute cap (55 since 2026-12-22,
TASK-48340, below), dealt by recorded duration; minimal dependencies, serial execution in census order, the
180-second timeout and fail-closed aggregation still hold. A hybrid mode
behind `UI_LANE_MODE` runs four serial streams a runner. See the two
TASK-43400 amendments at the end of this record.
All 1,140 inherited selectors remain exactly once. The 43 new concrete native
cases and the previously unenrolled canonical-class governance control bring
the census and its floor to 1,184; split-file contracts protect all new cases.

The existing full-census replay policy applies. The inherited worst-observed
model is updated using only the 28 UI job logs of the last qualified head;
unrelated lane logs are excluded to avoid counting shared selectors twice.
Its 17,138.65 seconds plus 2,004.23 seconds of measured local parent-case work
produce a 19,142.88-second workload. Native parent costs include subprocess and
case setup/call/teardown; Character cases retain the larger successful earlier
or final observation. The canonical-class control's Windows failure supplies
only its timing, never passing evidence. Collection/session overhead remains
outside case costs and is covered by the existing reserve.

Deterministic longest-processing-time placement respects each round-robin
shard's exact slot count. Comparing every size from 28 through 36 selects 32:
`599.34 * 1.15 + 310 = 999.24` seconds against the existing 1,020-second target.
Even ideal balance at 31 forecasts 1,020.14 seconds, so 32 is the smallest
feasible count in this model. The four additional jobs add setup and later-wave
work without raising simultaneous runner demand. This is a forecast, not
hosted capacity or queue-latency proof; final-head CI must qualify it, including
the old Notes Escape/Replace control and the canonical-class guard.

The [implementation QA](../../Docs/superpowers/qa/2026-10-28-textual-followups-implementation.md)
retains source pins, complete-phase timing inputs, selector conservation,
candidate comparisons, native receipts and Superpowers review. This amendment
extends the existing gate policy; it adds no required-check owner or dependency.

2026-10-31 (Roleplay frame B2b, TASK-33910.4, owner decision): a third
admission-sensitive job, `pr-fast-lane-admission-3` ("PR Fast Lane
(admission-sensitive 3)"), runs B2b's mounted Roleplay suites
(`test_roleplay_import_app.py`, `test_roleplay_item_list_app.py` and the painted
search-placeholder contrast test), moved out of lanes 1 and 2, with the same
install line, 35-min cap and `--timeout=300`; the required check `needs` it and
fails when it is not `success`. On PR #3334's run 41169081459 lane 2 with these
suites hit its 35-min cap at 99% (about 17 CI-min for 211 mounted tests, 485 s
serial locally). One more runner per PR: 24 concurrent test runners, 25 with
perf-guard, 35 eligible test jobs.

2026-11-07 (owner decision 2026-11-06; TASK-39142, TASK-39043, TASK-39049,
TASK-38976): a job of its own, `recovered-suites` ("PR lane (recovered
suites)"), runs the non-UI suites that were red in no PR lane and are runnable
again (TASK-38111, TASK-38973, TASK-38756), serially under
`--storage-lease-guard` with the same install line, 20-min cap and
`--timeout=180`; the required check `needs` it and fails when it is not
`success`. It keeps them out of the Dreams boundary job, which keeps its
margin, and out of pr-fast-lane, at its 35-min cap. One more runner per PR:
27 concurrent test runners, 28 with perf-guard. (The peak-runner sentence of
the 2026-10-28 amendment above predates the Architecture guard and
architecture-review jobs, which already made it 26.)

2026-11-07 (TASK-39144; owner decision 2026-11-06: re-deal by measured weight
first, add shards only if that cannot keep the 5-min margin): the UI lane runs
34 shards. Per-entry weights from 22 PR runs' shard logs (each entry at its
slowest), with round 12's new and untimed entries at their local serial
seconds, put 452 pytest min over the census: a 14.1-min floor per shard at 32,
about 15.8 min a job with setup, so no order of 32 reaches 15. At 34,
`scripts/ui_lane_shard_replay.py --rebalance` (79 swaps in all) projects
15.0 min a job on every shard with those entries at their local seconds, and
about 14.7 at the median CI-to-local ratio (0.73) measured on twelve timed
entries; 35 shards would project about 14.6.

2026-11-07, later (TASK-39144, owner decision 2026-11-07: "36 shards, 18 at
once"): once the other round-12 branches' tail entries joined, the census was
estimated at about 465 worst-case pytest min, so 34 shards would project about
15.3 min a job and no re-deal would reach 15. The UI lane runs 36 shards with
`max-parallel: 18`: still two waves of UI jobs, so no wall-clock change per
PR, and one more peak runner (28 concurrent test runners, 29 counting
perf-guard; 46 eligible test jobs). Measured on the stacked census (1913
entries, on dev 3a6498ae14, 2026-11-09), with weights from the 22 latest PR
runs whose UI shards all finished and 92 untimed entries at their local serial
seconds: 430 worst-case pytest min, and `--rebalance 12.7` projects 13.1-14.4
min a job across the 36 shards.

## Amendment (2026-11-13, TASK-40724): independent Console P0 profiles

The first sustained eight-worker local run 43487945840 reached the Console P0
20-minute job cap during its sandboxed invocation; its admission-sensitive
invocation never started. Those two unchanged commands now run in separate
matrix jobs with fail-fast disabled. The required aggregator still requires
the entire Console P0 matrix to succeed. Each job uses the existing long-lane
35-minute budget, below the 45-minute controller deadline. Dreams/Guardian
also uses 35 minutes after reaching 91% of its final test group at its 20-minute
cap. Per-test 180/300-second deadlines and test selection are unchanged.
This adds one eligible job and follows ADR-359's disposable runner boundary.


Follow-up in the same task: run 43496035687 passed Dreams in 21m08s and P0
admission in 13m27s. P0 sandboxed still exhausted 35 minutes: the three
response-rule restore selectors alone completed in 25m46s before Canvas tests.
Those unchanged selectors now run as a third P0 profile with the same 180-second
per-test deadline and 35-minute job limit. This adds one more eligible job;
all existing selectors remain exactly once across the three required profiles.

2026-11-12 (TASK-40307; owner decision 2026-11-12, "Push-to-dev job only"): a
job of its own, `backup-owner-suites-dev` ("Backup_Recovery owner suites (push
to dev)"), runs the 13 Backup_Recovery owner suites that ran on no lane (27 of
their nodes had gone red on dev unseen, TASK-40306) and the restore-journal
file, whole, with two nodes deselected by name (11 at first; review r14bk-rev1
re-admitted three, TASK-40307; TASK-41116 the other eight, of which the two
slow native nodes run in `backup-recovery-binding-dev` since 2026-11-30, as
this step ran up to 81 of its 85 min), on every push to dev (the nightly only
while tiered CI is on) and
never on a pull request, like `library-shell-dev`. It is not in the required
check's `needs`, so no PR runner and no PR verdict: the counts above are
unchanged (30 concurrent test runners, 31 with perf-guard, 48 eligible test
jobs per PR). A dev push starts one more job, about 40 runner-minutes. It runs
`-n 4` (the fast-lane install line plus hypothesis and pytest-xdist): serially
its two rollback files alone would take over an hour. Three local runs took
31-43 min at load 22-57 on a shared 18-core host, so its step cap is 50 min
and its job cap 55; the first CI runs should set both.

2026-11-15 (round 15, TASK-41118 and TASK-41125): the same job also runs
eleven sandboxed files that ran on no lane: two Backup_Recovery files of
TASK-41125 and nine Personal Context backup/restore files of TASK-41118
(five Backup_Recovery, `Tests/Personal_Context`'s three and
`Tests/App/test_personal_context_wiring.py`). Its caps rise by 20 min to 70
(step) and 75 (job). TASK-41112's Actor Pack export file joins the existing
`recovered-suites` step and TASK-41125's known-profiles file the UI census
tail. None of this adds a job or a runner: the counts above are unchanged.
Some tests in the job run past the job's 300 s per-test limit at -n 4 on a
loaded host, so they carry measured `timeout` marks, each about 2x a complete
loaded run. `test_replace_restore_...` and the two roundtrip capture nodes
get 840 s (332-417 s at load 67-110). The
fresh-process later rollback gets 1050 s (212 s setup and a 301 s child at
load 100-129). The marks raise only those tests' hang bounds, not the
step's measured time: 31-43 min before, plus about 12.5 min for
`test_restore_data_groups` and about 7.5 min for the other new files at
-n 4, is about 51-63 min, inside the 70 min step cap.

2026-11-21 (round 19, TASK-42154 AC#5; coordinator decision at review rev1):
a second push-to-dev job, `backup-recovery-binding-dev` ("Backup_Recovery
recovery and first-binding suites (push to dev)"), runs seven sandboxed
Backup_Recovery files that ran on no lane, whole: the replacement recovery
file (six of its finish nodes had gone red on dev unseen), the default
service container file, the four first-binding files and the legacy chat
context roundtrip. It copies `backup-owner-suites-dev`'s trigger, `needs`,
install line and flags (`-n 4 --timeout=300`), and like it is never a PR job
and not in the required check's `needs`: the PR counts above are unchanged.
A dev push starts one more ubuntu runner, about 10-15 runner-minutes. Run
together locally the seven took 5.7 min (159 nodes, load 15-23), so its step
cap is 20 min and its job cap 30. The owner-suite job stays as it was apart
from its caps: CI took 51:23 for its step at dc371f0842, and round 19's
created-owner nodes (this task's four and the backupdef stream's net seven)
bring an estimated 58-70 min, so its caps rise to 85 (step) and 90 (job).

## Amendment (2026-11-15, TASK-39144): 38 shards, 19 at once

Owner decision, relayed by the coordinator at the round-14 closeout: "38
shards, 19 at once". Round 14 appended 111 census entries (2145 in all), each
charged its local serial time from its task's notes, about 36 pytest min.
Replayed over the 25 latest PR runs whose 36 UI shards all finished
(2026-11-14 03:20Z to 19:32Z: 17 on GitHub-hosted runners, 8 on the
self-hosted runners of ADR-359), each entry at its slowest, the census carries
about 493 worst-case pytest min: a 13.7-min floor a shard at 36, so no re-deal
of 36 keeps every job 5 min under the 20-min cap. At 38,
`scripts/ui_lane_shard_replay.py --rebalance 13.0` (46 swaps) puts every
shard at 12.94-12.99 pytest min; 12.97 is the floor.

Against the measured slowest job per shard over those runs (the census before
round 14, replayed the same way), a GitHub-hosted job ran a median 1.82 min
above its replay (0.57-4.25) and a self-hosted job 0.58 min above (-1.03 to
3.08). The 38-shard deal therefore projects about 14.8 min a job at the median
on GitHub-hosted runners and about 13.5 on self-hosted ones.

The UI matrix runs 38 shards with `max-parallel: 19`: still two waves of UI
jobs on GitHub-hosted runners, so no wall-clock change per PR there; on the
self-hosted fleet (ADR-359, eight test slots) the slots, not this ceiling,
bound how many run at once. From dev's counts before this change
(30 concurrent test runners, 31 with perf-guard, 48 eligible test jobs), the
two new shard jobs make 50 eligible test jobs per PR, and the one-higher
ceiling makes 31 concurrent test runners, 32 counting perf-guard.
`Tests/CI/test_ui_lane_shard_count_statements.py` derives all three from the
workflow. At 38 the census has no re-deal margin left: the next tail entries
need another shard-count decision.

## Amendment (2026-11-15, TASK-41217): qualified plugin recovery UI evidence

PR #3524's Derived Artifacts run 43750308318, attempt 2, failed both
TASK-40308 recovery UI journeys on Linux with `plugin runtime platform is
unqualified`. They call the real managed plugin service directly; unlike the
existing native-runtime fixtures and service tests, they did not declare its
64-bit Darwin capability. ADR-162 keeps native single-owner storage qualified
only by platform evidence, so Linux must not impersonate the APFS runtime.

The two cases retain their Linux UI census entries and its floor, and declare
the existing managed-runtime capability. A separate `plugins-recovery-ui` job
executes exactly those two cases serially on `macos-latest`, with Python 3.12,
the existing minimal UI dependencies and their 300-second test deadlines. The
job has a 15-minute cap, needs successful preflight and uses the existing PR
and full-gate-dispatch admission expression. Its JUnit report must contain two
executed passing cases; skipped evidence cannot qualify recovery.

The unchanged required context depends on this job and rejects every result
other than success through the existing fail-closed aggregate pattern. This
adds one macOS application job per gate: 51 eligible test jobs, at most 32
concurrent test runners (33 with perf-guard). The Linux shard matrix and the
bounded self-hosted pool of ADR-359 stay unchanged. The broad, path-selected
plugin-qualification workflow remains separate; running its entire three-OS
suite is not necessary to qualify these two UI journeys.

## Amendment (2026-11-17, TASK-39144): 42 shards, 21 at once

Owner decision of 2026-11-16, applied by the coordinator at the round-15
closeout: "42 shards, 21 at once (Recommended)". The 38-shard deal of
2026-11-15 left no re-deal margin. Round 15, stacked on dev 5e3c8b2bd4, adds
97 census entries: 96 at the tail and one renamed in place, 2243 in all. Each
is charged a local serial time recorded for it, about 34 pytest min: the time
in its own task's notes, except the 48 libtests entries (TASK-41127 and
TASK-41303). Those are priced by per-entry times from their task's notes,
scaled to the group totals of the later rev2 re-measurement in the round's
ledger. Their heaviest entry, literal history, is charged its loaded
per-process time from that task's notes (140 s).

Replayed over the 33 latest PR runs whose 38 UI shards all finished and whose
jobs GitHub served (2026-11-15 18:54Z to 2026-11-17 09:38Z: 27 on
GitHub-hosted runners, 4 on the self-hosted runners of ADR-359, 2 with jobs
on both; 43898439593 is left out because it returned HTTP 502), each entry at
its slowest, the census carries about 520 worst-case pytest min. That is a
13.67-min floor a shard at 38, so no re-deal of 38 keeps every job 5 min
under the 20-min cap. At 42, `scripts/ui_lane_shard_replay.py --rebalance
13.0` (19 swaps, then 1 after the re-charge) puts every shard at
11.66-12.80 pytest min; 12.37 is the floor.

Against the measured slowest job per shard over those runs (dev's census,
replayed the same way), a GitHub-hosted job ran a median 1.73 min above its
replay (0.12 to 2.46) and a self-hosted job 0.47 min below (-1.58 to 1.43).
The 42-shard deal therefore projects at most about 14.5 min a job at the
median on GitHub-hosted runners (15.3 at the high end) and about 12.3 on
self-hosted ones. Over the same runs, priced as the replay prices them, the
CI worst case of round 14's 111 entries was 0.40x of their local charges
(867.3 s against 2174.8 s), so loaded local charges overstate CI time.

The UI matrix runs 42 shards with `max-parallel: 21`: still two waves of UI
jobs on GitHub-hosted runners, so no wall-clock change per PR there; on the
self-hosted fleet the slots, not this ceiling, bound how many run at once.
From dev's counts before this change (51 eligible test jobs, 32 concurrent
test runners, 33 with perf-guard, which include TASK-41217's
`plugins-recovery-ui` job), the four new shard jobs make 55 eligible test
jobs per PR, and the two-higher ceiling makes 34 concurrent test runners, 35
counting perf-guard. `Tests/CI/test_ui_lane_shard_count_statements.py`
derives all three from the workflow. At 42 the floor leaves about 0.63
pytest min a shard, about 26 min of new entries, before the next
shard-count decision.

## Amendment (2026-11-18): a fourth admission-sensitive job

Owner decision of 2026-11-18, "New job (Recommended)". The follow-ups
burn-down of TASK-41306..41320 repaired or added nine `bootstrap_profile`
files that ran on no PR lane (TASK-41307, TASK-41310, TASK-41313..41316):
about 16.7 min serially on a host at load 15-34. No existing job had that
room. Over the ten PR runs before this, the recovered suites measured
15.4-19.6 of their 20 min, and admission lanes 1-3 measured up to 27, 33 and
20 of 35. `pr-fast-lane-admission-4` ("PR Fast Lane (admission-sensitive
4)") runs them, shaped like lane 3 (`Tests/CI`'s `ADMISSION_4_TARGETS` pins
the list). The same PR appends three UI files and five node ids from a fourth to the UI
census (one `--rebalance 13.0` swap; every shard replays at 12.9 pytest min or
less over six recent 42-shard runs) and puts TASK-41319's wrapped-collaborator
Send file in the Console P0 gate's admission-sensitive step.

One more job: 56 eligible test jobs per PR, 35 concurrent test runners, 36
counting perf-guard.

2026-11-19 (owner decision 2026-11-19): `recovered-suites` keeps its single
serial job, and its cap rises from 20 to 30 min. Over 24 PR runs on
2026-11-18/19, 19 took 16 min or more and 5 hit the old 20-min cap, 4 of them
with no test failing. No runner is added.

2026-11-28 (TASK-42779, owner decision 2026-11-28, "Move the file"):
`Tests/Chat/test_workflow_planning_native.py` (27 tests, 315 s of the
lane's 1,583 s at the median hosted runner) runs in the Console P0 gate's
`admission-sensitive 2` profile, as its first target, instead of in
`pr-fast-lane-admission-4`: same flags, same bootstrap profile, no cap
changes, no job or runner added or removed, so the counts above stand.
Lane 4 had grown from 9 to 21 targets in ten days and finished 97 times
from 2026-11-26 at a median 25.4 / p90 32.2 / max 34.9 of its 35 min; PR
#3777 then took `Tests/UI/test_console_right_rail.py` from 37 to 70 tests
(2026-11-27), and timing the 82 runner speeds measured on other branches
against that list gave median 27.7 / p90 32.4 / slowest 38.6, one job over
the cap. Without the file: 22.5 / 26.2 / 31.2, 3.8 min under. The profile
it joins ran median 17.2 / slowest 20.2 over 89 jobs and, timed with the
file, ends median 22.3 / slowest 26.3 (8.7 min under). TASK-35575's margin
for the admission-sensitive jobs (the slowest run at least 8 min under the
cap) is not restored for lane 4 by this move; the owner's alternatives were
a cap of 40 or 44 and a split (+1 runner), costed in
`backlog/docs/ci-lane-headroom-2026-11-28.md`. (Dated note, 2026-12-03:
withdrawn before it landed. TASK-42652 had moved four files into the same
profile, and with this one too it replays at 22.1-38.3 of 35 min, so the file
stays in lane 4. TASK-42779 holds the options.)

## Amendment (2026-11-24, TASK-42533): a fourth Console P0 profile

Owner decision of 2026-11-24, "Split, +1 runner (Recommended)". Over 126 PR
jobs from 2026-11-22 to 2026-11-24, the Console P0 gate's admission-sensitive
profile took a median 29.8, p90 33.6 and max 34.8 of its
35 min, and four more were cancelled at the cap with every test so far
passing. Per-file times from nine CI logs showed no one file to fix: the
three Console trace files took about 13 min together, and four more files
about 2 min each. The profile's tail, from the project-instruction traces
file on (the round-16 trace files, the capture file, the Close-drain groups
and the PR3023 witnesses, still last), is now a fourth matrix profile,
`admission-sensitive 2`, in the same order, with the same flags and its own
bootstrap profile. No file runs in both. The job's `if`, cap and needs, and
the aggregate's single verdict on `needs.console-p0-gate.result`, cover
every profile unchanged. In those nine completed logs the head's pytest
time was a median 846 and max 880 s, and the tail's 1052 and 1115 s. The four
runs cancelled at the cap were slower: head 866-972 s, tail about 1124-1400 s
(45455465752's project-instruction traces file alone took 521 s), with setup
and collection 85-127 s. On the slowest runner seen, a job therefore takes up
to about 18 min (head) and 25 min (tail): about 10 min under the cap. On
Ubuntu 24.04 with the job's install line the unsplit step took 1393 s and the
two profiles 588 and 683 s; completed CI runs took 1.40-1.46x that, and
45455465752 about 1.7x.

Folding the tail into the restore profile (at most 3.9 of 35 min) would have
added no runner. It was not done: TASK-40724 gave each invocation its own
runner after the restore selectors once took 25m46s under sustained load,
and a fold would put that risk back on the admission tests.

One more job: 57 eligible test jobs per PR, 36 concurrent test runners, 37
counting perf-guard, and about 1.5 runner-minutes of setup more per full run.

## Amendment (2026-11-30, TASK-43400): 16 shards dealt by recorded duration, all at once

Owner decision of 2026-11-30: make the UI lane far cheaper in jobs and runner-minutes, with shards balanced by recorded duration (inspired by NousResearch/hermes-agent's CI). The account's hosted pool runs about 40 jobs at once and is throttled, and 42 shards at 21 at once took about half of it. This replaces the 2026-11-17 amendment's "42 shards, 21 at once".

**Measured** over 377 green UI shard jobs on 2026-11-27..29: 5 full PR runs (210 jobs) and 3 nightlies on dev (123).
- Each shard pays about 1.75 min whatever it holds:
  - 51 s of setup: checkout 26, the install 19, setup-python 4;
  - 48 s of pytest collection, almost all fixed (47.8 s + 0.02 s a file), so it is the app and conftest import;
  - about 6 s after the tests.
- The tests themselves are about 450 minutes a run (median), 525 with each entry at its worst recorded run.
- A 42-shard run cost about 526 runner-minutes. The fixed part was 74 of them, 14%; hermes measured 60% for its JS matrix. So fewer shards alone saves little runner time: the gain is in jobs and concurrency.

| Shards | Heaviest shard (worst / median test-min) | Job cap | Wall, one wave | Runner-min | Peak runners |
|---|---|---|---|---|---|
| 6 | 84.2 / 75.1 | 91 | 77 | 461 | 6 |
| 8 | 63.2 / 56.3 | 70 | 58 | 465 | 8 |
| 10 | 50.5 / 45.0 | 58 | 47 | 468 | 10 |
| 12 | 42.1 / 37.5 | 49 | 39 | 472 | 12 |
| 16 | 31.6 / 28.2 | 39 | 30 | 479 | 16 |
| 21 | 24.1 / 21.5 | 31 | 23 | 487 | 21 |
| 42 | 12.0 / 10.7 | 19 | 12.5 per wave, two waves | 524 | 21 |

The table replays the shard logs of 3 PR runs and 1 nightly, with the 156 entries added on 2026-11-29 (untimed in every log) at 3 s. The decision below uses the committed durations instead: 3 nightlies, recorded seconds only, 30.9 worst-case test-min on the heaviest of 16 shards (31.8 with the untimed entries at 6 s). Wall times exclude queueing, which dominated: 64-177 min from first shard start to last end on those runs. Round-robin at 42 had a 16.8-min heaviest shard where longest-processing-time-first has 12.0.

**Decision.**
- `check_ui_pr_gate_census.py --shard` deals the census by recorded duration (`balanced_shards`): each entry, slowest first, goes to the least-loaded shard, and each shard runs its entries serially in census order.
- Every shard is still a subsequence of the census, so TASK-32908's run-as-verified guarantee and TASK-34353's in-shard census order hold.
- The deal is sticky (review of 2026-11-30, I1). Round-robin moved no existing entry when entries were appended at the tail; a full duration re-deal does: one appended untimed entry moved 1,953 of 2,988 entries, and 1 s more on one entry moved about 1,400. So `scripts/ui_lane_durations.json` stores each entry's place (its `shard`, and its hybrid `stream` or `serial_shard`) beside its seconds. A recorded entry keeps its place through census growth and through re-recordings; only an entry without one is dealt, longest first, onto the least-loaded shard. Every entry is re-dealt only by an explicit `scripts/ui_lane_durations.py --redeal`, or when the shard (or runner, stream or serial-shard) count changes. What moves is therefore exactly the new entries, plus whatever a deliberate re-deal moves.
- The durations are written only by `scripts/ui_lane_durations.py`, and only from successful UI shards of a `push` or `workflow_dispatch` run on dev or main, in practice the nightly (a nightly with a red shard still supplies its green ones). A pull request's runs never supply them, so a test that hangs on a PR cannot raise its own shard's share. Every shard of a run deals from the same committed file.
- A change to the durations file or to `scripts/ui_lane_serial_only.txt` moves entries, so `tier_policy.ui_lane()` runs the UI lane on that PR ("UI lane deal: ..."). Preflight's census check also validates the file: finite seconds from 0 to 2,400 (NaN and Infinity are refused at parse), non-negative integer places, and dev or main provenance.
- An entry the file has not timed yet is charged 6 s in the deal, the median timed entry at the first recording. The cap pins count recorded seconds only, so a PR adding census entries can never fail them.
- The lane runs 16 shards with `max-parallel: 16` and a 45-min cap. The heaviest shard records 30.9 worst-case test-min plus its 1.75 fixed: 81% of the 38.25 min the cap leaves after the fixed part and 5 min for a hung test's report. Tests/CI keeps 15% of that budget free (`GROWTH_MARGIN`) for entries added between recordings, about six days of the heaviest growth yet (156 entries on 2026-11-29, about 1 min a shard). (Dated note, review of 2026-11-30: 17 shards now; see the hybrid amendment's "Serial shard count".)
- When a re-recording leaves less than that margin, its PR fails Tests/CI and fixes the deal in the same PR: first `scripts/ui_lane_durations.py --layout-only --redeal` (a fresh longest-first deal), then, if the heaviest shard is still over, one more shard (the matrix, `max-parallel` and `SERIAL_SHARDS`), which re-deals every entry. Raising the cap is the owner's call, not the procedure. Re-record from green nightlies at least weekly, and soon after a large census append.
- On the full tier that is 31 eligible test jobs per PR (57 before), 31 concurrent test runners (36), 32 counting perf-guard (37). A UI-source dev PR runs 16 UI jobs instead of 42. (At 17 shards: 32, 32 and 33, and 17 UI jobs.)

**Not adopted.**
- (a) Four serial census-order processes on each 4-vCPU runner would cut UI runner-minutes by about 60-75% (10 runners: about 130-200 runner-min a run, 13-20 min wall). Each process is still a census subsequence, but four share a runner's CPUs. On one real shard (71 entries, 130 tests) a local trial ran 2.3x and 3.0x faster than serial in two runs (235 and 183 s against 545 s), on a host other sessions kept at load 28-50. Both parallel runs failed paint-frame tests in `test_console_character_section_collapsed_render.py` (one test, then two) that passed serially. Running tests beside each other is a change to how the census was verified. It is the owner's decision, with that trial as its evidence. (The owner chose it later the same day, behind `UI_LANE_MODE`: see the next amendment.)
- (b) pytest-xdist changes the plugin set and the order: rejected by TASK-32908.
- (d) 42 balanced shards at a lower `max-parallel` keep paying the 1.75 fixed minutes 42 times and finish later than fewer shards at the same peak. That makes it worse than this decision on every measure.

**Caches** (corrected after review, from the cache list of 2026-11-30: 59 caches, 5.93 GB; 54 are pull-request scoped, and 28 of those 54 were read again, by later pushes of the same PR).
- `tool-recovery.yml` runs only on pull requests, on Python 3.12 and 3.14. Its 3.12 leg restores the Linux 3.12 key that the first Derived Artifacts run on dev to save it leaves there (dev-light on a light push, the dev-only library and backup jobs, or the nightly dispatch), and saves nothing. No push saves its 3.14 key, so each PR saved its own: 43 caches, 3.12 GB, of which 17 were read by that PR's later pushes. Only the 3.12 leg now uses `cache: pip`; the 3.14 leg installs cold.
- `task-598` and `task-601` platform evidence keep `cache: pip`. They have been skipped since 2026-09-27, so they save nothing now, and a re-enabled Windows leg would restore dev's 630 MB cache rather than build its own.
- Ten caches (0.74 GB, all read again) belong to Derived Artifacts PR lanes. Same-repo PRs run on the Ubuntu 24.04 image (`vars.CI_TEST_RUNNER`), and no dev or main push saves that image's key, so each PR saves its own. Restore-only PR lanes would therefore restore nothing until a push on that image saved the key, and would need a restore and a push-only save in each of the workflow's 18 `setup-python` caches. TASK-43400 defers that.

**Cost accepted.**
- A UI-source PR's lane holds 16 runners for about 30 min where it held 21 in two waves of about 12.5 min. (Dated note, review of 2026-11-30: 17 runners at 17 shards, about 27 min median and 32 worst; hybrid mode holds 7.)
- A recording lags the census: new entries are placed at 6 s until the next recording, and a sticky layout drifts from the best balance as durations change, until a re-deal.
- A durations or serial-list PR also runs the UI lane (16 jobs). (Dated note, review of 2026-11-30: 17 jobs, or 7 in hybrid mode.)

## Amendment (2026-11-30, TASK-43400): hybrid mode behind `UI_LANE_MODE`

Owner decision of 2026-11-30, later the same day (the hybrid). It adopts option (a) above, with the files that fail beside other streams kept serial. Pull requests keep the serial shards (17 since the review below) until the owner switches them.

**Layout.**
- `ui-fast-lane-hybrid` runs N = 6 runner legs and M = 1 serial leg.
- The census minus the serial-only files is dealt longest first onto the 24 streams (6 runners × 4), balancing each stream's load rather than each runner's, since a runner waits for its slowest stream.
- The files listed in `scripts/ui_lane_serial_only.txt` are dealt onto the serial shard.
- Both deals are sticky, as above: each entry's `stream` or `serial_shard` is stored in the durations file.
- Each stream and the serial shard is a subsequence of the census, in census order.

**Runner.**
- `scripts/ui_lane_hybrid_runner.py` starts four pytest processes at once, one per stream.
- Each process has its own subsequence, the lane's flags and 180-s timeout, and its own `--basetemp`, `--junitxml` and `TMPDIR`. `TLDW_TEST_CONFIG_ROOT` and its owner variable are not inherited, so each stream's conftest makes its own config root, and `-p no:cacheprovider` keeps four processes off one `.pytest_cache`. There is no pytest-xdist, so TASK-32908's order holds inside each stream, and its plugin set less the cache provider (no Tests/UI test uses the cache).
- Each process runs in its own session. The deadlines count from the job's start, which the job's first step stamps (`UI_LANE_JOB_START`), not from after checkout and the install.
- Every stream has been stopped and its output read 39 min after the job's start. One still running 50 s before that (two 10-s graces, then 30 s for its output) is stopped with its process group: SIGINT first, so pytest writes its junit and its short summary's FAILED lines (the serial re-runs read them); then SIGTERM; then SIGKILL to the whole group, sent even once the leader has exited, so no child outlives the stream. It is reported as `::error::stream N timed out`, and the job uploads its junit instead of dying at the 45-min cap. Output pumps held open by a grandchild that left the group get those 30 s in all, never past the deadline. (Third review of 2026-11-30, minors 1-3; fourth review, minor 1.)
- Each output line carries `[stream N] ` in the job log. `ui_lane_shard_replay.py` and `ui_lane_durations.py` split the log back into streams, from `gh api` job logs or tab-prefixed `gh run view --log` lines. The replay keeps stream times as measured; the recorder stores them per mode, below.
- The runner waits for all four streams and fails if any fails. The junit files are uploaded.
- The serial leg runs exactly as a `ui-fast-lane` shard does.

**Measurements per mode** (review of 2026-11-30, I-1, implementing the owner's self-calibration decision). Every future recording is hybrid: the nightly always runs hybrid, and the UI lane never runs on a push. A single c that turned stream times into serial ones would skew the serial gate's pins by c's error.
- Each entry's row keeps its serial time as `seconds`, from serial-lane shards and the hybrid serial shard, and its raw hybrid stream time as `stream_seconds`. A recording replaces each with the slowest of its runs' times of that kind, and keeps the stored one otherwise.
- Each time names the run it came from (`seconds_run`, `stream_run`), and `recorded_from` keeps only the runs that still supply one, each with how many (`times`), so weekly recordings do not grow it. The first recordings' rows name no run, so their runs stay until every such time is replaced. Preflight rejects a row naming a run the file does not list. (Third review of 2026-11-30, minor 5.)
- The serial deal and its pin read `seconds`. The hybrid deal and its pin read `stream_seconds`, and for an entry with none they read `seconds × c`, where c is the latest measured contention (1.3, the planning figure, until a recording measures one).
- `scripts/ui_lane_durations.py` measures c for each hybrid run as its summed stream seconds over the summed measured serial seconds of the entries that have both. It needs at least 100 such entries and a c in [1.0, 2.5], or it refuses the recording and says why. A first recording with nothing stored refuses, and so does a run whose stream logs timed nothing. c and the entry count are stored with the run in `recorded_from`, and preflight rejects a hybrid run stored without them.
- An entry timed only in a stream gets an estimated serial time, `stream_seconds / c` of the run that timed it, marked `estimated` until a serial run times it. An estimate never calibrates.
- A stored serial time is the slowest of the runs that timed it (the worst of 3 nightlies today), while a run's stream times are that run's own, so a measured c reads slightly below the true contention.
- Serial times of streamed entries are refreshed only by serial runs, so once every nightly is hybrid they age, and c, measured against them, drifts. The recorder refuses a hybrid run whose c moved more than 25% from the previous measured c (`MAX_CONTENTION_SHIFT`), and says the serial times may be stale or the runners changed; `--accept-contention-shift` records it once the cause is known. (Third review of 2026-11-30, minor 4.)
- To refresh the serial times (when that guard fires, and also periodically once every nightly is hybrid, monthly say: the guard compares each c only with the previous one, so steps of 25% or less can still walk c up to the 2.5 clamp):
  1. With no UI run in flight, unset `UI_LANE_MODE`.
  2. Dispatch Derived Artifacts on dev with `release` set, or with a `pr` number, and without `nightly`, which always runs hybrid. The run takes the serial lane.
  3. Set the variable again once that run, and any PR run started meanwhile, has finished (the verdicts read it, as in Rollout).
  4. Record the run with `scripts/ui_lane_durations.py <run-id>`. `run_refusal` accepts it, a `workflow_dispatch` on dev. Its times replace `seconds` and clear the `estimated` marks, and the next hybrid recording calibrates against them.
- Note for the owner: until stream times are recorded, the hybrid pin charges each stream entry its serial seconds × c. At today's layout, with the 15% margin, it then fails above a measured c of about 1.56 (Tests/CI pins that figure while the file holds no stream times), and a first measured c above it means a 7th runner leg (`HYBRID_RUNNERS` and the matrix).
- Once stream times are recorded, the pin charges them as measured, and c prices only the untimed entries and the four collections. The headroom is then in stream minutes: a stream holds at most about 32 recorded stream-minutes (85% of what the 45-min cap leaves after 5 min, setup, teardown and four collections at c = 1.3). A re-record that puts a stream over that fails its PR, and the headroom procedure applies (review of 2026-11-30, Important 1).

**Verdict.** `derived-artifacts` needs both UI jobs, and each has a verdict step whose `if` is its job's `if` (the Tests/CI truth table pins both, and that the two jobs never both run). Each step requires `success`. A failed, cancelled or skipped leg of the job that should have run fails the gate.

**Rollout.**
- With the repository variable `UI_LANE_MODE` unset, or set to anything but `hybrid`, pull requests run the serial shards.
- With `UI_LANE_MODE=hybrid`, pull requests run the hybrid job instead.
- The nightly dispatch runs the hybrid job whatever the variable says, so the mode is proven where its failures cost no PR.
- Switch-over (owner decision 2026-11-30): the owner sets `UI_LANE_MODE=hybrid` after 3 consecutive green hybrid nightlies, each with every hybrid stream green and no new serial-list candidate. A candidate first gets a reviewed serial-list PR, and the count of three starts again after it lands.
- Flip the variable only while no UI run is in flight. A run reads it when its jobs are planned and its verdicts when they run, so a flip mid-run leaves the job that should have run skipped, and the fail-closed verdict reds the run.
- On the full tier, hybrid mode is 22 eligible test jobs per PR (32 with the serial shards), 22 concurrent test runners, 23 with perf-guard. A UI-source dev PR runs 7 UI jobs.

**Serial-list candidates.**
- After its streams finish, a runner re-runs each file that failed in a stream, alone and serially, on that stream's entries of the file. At most five files are re-run (the owner accepted five); none starts in the last 50 s before, and every re-run has returned by, 42 min after the job's start.
- A file that passes alone is reported at once as a serial-list candidate: a warning annotation, a job-summary line, and a machine-readable line. Each names the run's event and branch, because a pull request's candidate may come from that pull request's own change, and says it passes alone and may be a timing race or state leaked from a stream predecessor. (Re-running it after its stream predecessors would tell the two apart; that is not built.)
- The job stays red. A candidate is never added to the list on its own and never retried to green.
- `scripts/ui_lane_serial_candidates.py <run-id>...` reads those lines and prints the proposed list as a diff for a reviewed PR. That PR runs the UI lane, as above.
- Each list line names its file and its evidence: the failing test, where it failed and the date. Preflight rejects a line whose file is not in the census, a duplicate, and a line without evidence.

**Sizing** (committed durations with the 156 untimed entries at 6 s, c = 1.3; median runs are about 0.86 of each entry's worst):

| Runners (N) | Runner job, median / worst | Worst at c = 1.6 | Runner-min, median / worst | Jobs |
|---|---|---|---|---|
| 4 | 37.4 / 43.3 | 53.1 | 152 / 176 | 5 |
| 5 | 30.3 / 35.0 | 42.9 | 154 / 178 | 6 |
| 6 | 25.6 / 29.5 | 36.1 | 156 / 180 | 7 |
| 7 | 22.2 / 25.6 | 31.3 | 158 / 182 | 8 |
| 8 | 19.7 / 22.6 | 27.7 | 160 / 184 | 9 |

- Runner-minutes barely move with N, because the fixed cost per runner is small beside the tests. So N = 6 is the fewest runners whose worst case fits the 25-30 min wall target.
- M = 1, because the serial set is two files (1.4 min).
- The hybrid job's cap is 45 min. The heaviest stream records 20.6 serial worst-case minutes and no stream seconds yet, so at c = 1.3 a runner leg takes 28.8 min. That is 70% of the 38.0 min the cap leaves after setup, four contended collections and 5 min for a hung test's report, with the same 15% growth margin pinned.
- The headroom procedure is the serial lane's, with a runner leg (and `HYBRID_RUNNERS`) in place of a shard.

| Mode | Jobs | Runner-min a run | Wall (one wave) | Peak runners |
|---|---|---|---|---|
| 42 serial shards (before TASK-43400) | 42 | about 526 (measured) | about 25 (two waves of 12.5) | 21 |
| 17 serial shards (default) | 17 | about 466 median, 539 worst | about 27 median, 32 worst | 17 |
| Hybrid, 6 × 4 + 1 | 7 | about 156 median, 180 worst | about 26 median, 30 worst | 7 |

Wall times exclude queueing. Fewer jobs also means less of it, because the account's pool runs about 40 jobs at once.

**Trials** (local, on a shared host at load 10-28, so they test isolation, not c; the 2026-11-29 trials are those of the previous amendment):

| Trial | Deal | Entries / tests | Serial-eq min | Wall | Result |
|---|---|---|---|---|---|
| Shard 7 of 42, one process (2026-11-29) | round-robin shard | 71 / 130 | - | 545 s | all pass |
| Shard 7 as 4 streams, run 1 (2026-11-29) | that shard, LPT into 4 | 71 / 130 | - | 235 s | 1 fail in `test_console_character_section_collapsed_render.py`; passes serially |
| Shard 7 as 4 streams, run 2 (2026-11-29) | same | 71 / 130 | - | 183 s | 2 fails, same file; pass serially |
| A: runner 0, first 45% of each stream | the hybrid deal before review I1/I2 (untimed at 12 s) | 77 / 247 | 39.5 | 505 s | all pass |
| B: runner 3, last 45% of each stream | same | 294 / 475 | 39.5 | 424 s | all pass |
| C: runner 5, all four streams | the committed sticky layout | 501 / 1,458 | 84.7 | 928 s | 1 fail in stream 2, `test_settings_console_thinking.py::test_reasoning_history_defaults_auto_and_remembers_current_model_override[local_ollama]` (KeyError: the saved override not yet in `app_config`); the file passes serially (3 passed, 20 s) |

- Trials A-C took 31 min of local time.
- They cover about 32% of the parallel set's serial-equivalent minutes (163 of about 509).
- Two files failed beside other streams and passed alone. Both are on the serial-only list, with their evidence.
- The other 68% is untried locally. The nightly's candidate reports cover it.

The local host is not a 4-vCPU runner, so c is unmeasured. Recording a hybrid nightly with `scripts/ui_lane_durations.py <run-id>` measures that run's c against the stored serial seconds and stores it with the run. From then on the hybrid deal and pin use the latest measured c, in place of the planning 1.3, for entries without stream seconds. A first measured c above about 1.56 calls for a 7th runner leg; once stream times are recorded, a stream over about 32 recorded stream-minutes does (see Measurements per mode).

**Cost accepted.**
- Four streams share a runner's CPUs and memory. That changes how the census was verified (TASK-32908 verified it serially). A file that needs to run alone shows up as a candidate and goes to the serial list only through a reviewed PR.
- A hybrid red leg is re-run in part, so it takes up to five files' serial time longer to report, never past its 42-min deadline.
- Serial seconds of parallel entries stop being refreshed by the nightlies once every nightly is hybrid; only the serial dispatch in Measurements per mode refreshes them. The serial lane is the fallback until the switch-over, and reads them as last measured.

**Owner answers** (2026-11-30, on the hybrid's open questions).
- `Tests/UI/test_settings_console_thinking.py` stays serial-only. TASK-43517 makes it wait for its save (polling `app_config`) and then takes it off the list; this change does not edit the test.
- Contention self-calibrates per recording, as above.
- The switch-over needs 3 consecutive green hybrid nightlies, as above.
- The serial lane's 45-min cap is accepted, because that lane is only the fallback while `UI_LANE_MODE` is unset. (2026-12-22: raised to 55, TASK-48340, below.)
- The weekly re-record stays manual for now. TASK-43518 automates it.
- Five candidate re-runs per runner is the right cap.

**Serial shard count** (review of 2026-11-30). At 16 shards the heaviest recorded 30.9 test-min, 81% of its budget: 4 points under the pin, room for about 250 new entries at 6 s. The serial lane is the PR gate until the switch-over, so it now runs 17 shards. The heaviest records 29.2 (76%), with room for about 570. Changing the count re-dealt the serial places and left the hybrid ones as stored. It is one more job and about 1.75 more runner-minutes a run: 32 eligible test jobs per PR on the full tier, 32 concurrent test runners, 33 with perf-guard.

## Amendment (2026-11-30, TASK-43740): a fifth Console P0 profile

Owner decision 2026-11-30, "Add one P0 profile (Recommended)". Since #3717 and #3844 the sandboxed and restore profiles each held one large `bootstrap_profile` file: the mounted trace-recovery file (747-1135 s a run in CI) and the traced actions file (1057-1671 s). Over the eight CI runs of each since, they took 19.7-28.3 and 20.0-31.9 of their 35 min.

A fifth matrix profile, `traced`, runs a named set of each file's test functions by node id. Each home step runs its file whole with exactly that set deselected, so a new test function lands in its home profile without a lane edit. `Tests/CI/test_console_p0_regression_gate.py` pins that every test of the two files runs in exactly one profile, and that no named function is a prefix of another (`--deselect` matches prefixes). The tier policy treats a node that one step deselects and another runs as laned, so the light job still runs either file whole.

Sized from per-function times measured serially (826.3 s and 1341.4 s), scaled to each file's slowest CI run. At that speed the profiles come to about 20.0 (sandboxed), 19.5 (restore) and 21.8 (traced) of 35 min.

It is one more job: 33 eligible test jobs per PR on the full tier, 33 concurrent test runners, 34 with perf-guard. Under tiered CI that applies to the nightly and PRs into main.

## Amendment (2026-11-28, TASK-38716, TASK-42413): a job for the MCP workbench files, and 40 minutes for the recovered suites

Owner decision of 2026-11-28, "Apply my picks": the recommendations of PR 3804
for the two jobs that were being cancelled at their caps. From 2026-11-26 the PR
Fast Lane was cancelled at its 35-minute cap in 11 of 86 jobs and the recovered
suites at their 30-minute cap in 6 of 89, each read from the job's annotation.
Five of the eleven PR Fast Lane cancellations were one branch's hang (PR 3345,
silent at 98% until the cap); the rest were slow hosted runners. Over 81 jobs
the runner speed ran 0.66 to 1.12 of a reference complete log (about 1.7 times;
AWS-hosted jobs fastest), so each cut job, scaled from the files it had
finished, would have needed 35.1 to 38.5 minutes.

`Tests/UI/test_mcp_workbench.py` and `Tests/UI/test_mcp_tools_mode.py` were 605
of the PR Fast Lane's 1,957 s of tests (31%; the first alone 555 s for 357
tests) and ran in no other PR lane. They now run in `pr-fast-lane-mcp-workbench`
("PR Fast Lane (MCP workbench)", 20-min cap, `--timeout=180`), moved unchanged
with the same install line; the required check `needs` it and fails when it is
not `success`. The PR Fast Lane keeps its 35-minute cap. Timed against the list
before the move, the 81 measured runner speeds gave the lane median 31.3 / p90
34.6 / slowest 38.5 min; without the pair they give 22.1 / 24.4 / 27.2, which is
7.8 min under the cap, and the new job takes about 13 of its 20 min at the
slowest runner. One more job: 58 eligible test jobs per PR, 37 concurrent test
runners, 38 counting perf-guard, and about 1.4 runner-minutes of setup more per
full run, against the account's ceiling of forty.

`recovered-suites` keeps its single serial job and its cap rises from 30 to 40
min. Round 27 added twelve targets on 2026-11-27 (2,024 to 2,274 tests, 22% of
the test time), and all six cancellations ran that list, cut at 97 to 100% of
their tests with none hung. Timed against today's list, the 89 measured runner
speeds give median 27.4 / p90 30.8 / slowest 33.7 min, 16 of 89 at 30 or more,
so 40 leaves 6.3 min at the slowest runner seen. No runner is added. 40 stays
under the 45-minute busy-job deadline of the self-hosted runner controller
(ADR-359). Neither job is ever the last lane of a run (a UI shard was, in 333 of
335 full-run attempts), so the longer cap and the new job delay no required
check. Measurements, the per-cancellation list and the options not taken are in
TASK-38716 and TASK-42413.

(Dated note, 2026-12-03: with dev merged in, after TASK-43400 (17 UI shards)
and TASK-43740 (a fifth Console P0 profile), the full tier with this job has 34
eligible test jobs per PR, 34 concurrent test runners and 35 with perf-guard;
UI hybrid mode has 24. Since TASK-43230 both lanes run on the nightly and on
PRs into main, not on PRs into dev. On the nightlies of 2026-11-29..12-03,
without this change, the PR Fast Lane was cancelled at its 35-min cap four
times and the recovered suites at their 30-min cap twice.)

## Amendment (2026-11-28, TASK-42719): 30 minutes for the Dreams riders job

2026-11-28 (TASK-42719, owner decision 2026-11-28): `dreams-tracking` keeps its single
serial job, and its cap rises from 20 to 30 min. From 2026-11-25 to 2026-11-28 it
finished 107 times at a median of 17.1 and a max of 19.9 min, and 7 of 114 hit the
old cap with no test failing; the same tests took up to 1.6 times as long on the
slowest hosted runner as on the fastest. No runner is added.

(Dated note, 2026-12-03: since TASK-43230 the job runs on the nightly and on
PRs into main. Without this change the nightly of 2026-12-01 cancelled it at
its 20-min cap.)

## Amendment (2026-11-11, TASK-36423): qualified project-index contracts

The project-index allocation positives require the actual SQLite 3.49.1
source and compile options delivered by Windows CPython 3.12.10. Restore the
draft's bounded 17-selector job on that pinned runtime with core and test
dependencies. The runtime assertion precedes pytest, so an unqualified
runner cannot skip all positives. Its 20-minute job and 180-second test caps
remain in force. The mounted semantic consent control runs there with the
other project-index checks. Ubuntu's UI census remains at 17 shards with
17 concurrent UI jobs (after TASK-43400; historically 36 shards / 18 concurrent
at the time of TASK-36423).

The project-index job waits for preflight and the existing required
aggregate checks its verdict. The change adds one eligible test job and one
peak runner (35 eligible test jobs, 35 concurrent test runners, 36 with
perf-guard). Existing lane topology, checks, and historical counts are
retained. Hosted qualification still applies to the actual integration head.

## Amendment (2026-12-22, TASK-48340): the serial UI lane's cap rises to 55 minutes, and its durations are re-recorded

Owner decision 2026-12-22: raise the cap and re-record the durations. With the durations last recorded on 2026-11-29,
shard 5 was cancelled at 45 minutes with no failed test in the shard on five PR runs that day:

- #3569 twice, at 97%;
- #4026, with all items run and the job cut inside pytest's durations report;
- #4257 and #4322, at 88-89%.

Each shard carried about 30 untimed entries charged 6 s each, and shard 5's took minutes. The shards ran 26-45
minutes against about 29 recorded test-minutes.

`scripts/ui_lane_durations.json` takes the 2026-12-20 to 12-22 nightly regression runs and is re-dealt. Those runs
are hybrid: they refresh the stream times and give 508 untimed entries a serial time estimated from stream time over
the run's contention, and 2 entries a new serial time. The other 2,825 timed entries keep their 2026-11-29 serial
seconds, so a sizing decision that needs fresh serial times still needs a serial run recorded. Keeping the committed
layouts left one hybrid stream over its cap. 3,335 of 3,338 entries are timed. Each serial shard now records 33.6 test-minutes, past the 32.5-minute limit the
shard-fits-its-cap pin allowed under 45, so the two changes ship together.

The cap is 55 minutes on GitHub-hosted runners. The self-hosted pool's controller (ADR-359) still ends a busy job at
45 minutes, so routing this job to that pool (`CI_TEST_RUNNER`) brings back a 45-minute limit. That pool needs either
fewer minutes a shard or a longer controller deadline first. The 17 shards, `max-parallel: 17`, serial execution in
census order, the 180-second test timeout and fail-closed aggregation are unchanged.

## Amendment (2026-11-29, TASK-33910.5): a fifth admission-sensitive job

Owner decision O5 of 2026-11-29, "New admission lane 5 (Recommended)".
Roleplay frame B3 (keyboard foundations) adds 132 mounted tests of the
Roleplay items list (118 when they moved; B3's final review added 14). In
`Tests/UI/test_roleplay_item_list_app.py` the 118 took that file and its
Import sibling in `pr-fast-lane-admission-3` from 583 to 1017 s serially on
one host (B3 branch only, never on dev), and at 2.24x that local time (the
ratio of lane 3's fastest green CI step to its two Roleplay files) the job
would have run 37.0-48.6 of its 35 min over its last 19 green PR runs
(20.8-32.4 min).
The tests move verbatim into `Tests/UI/test_roleplay_item_list_keys_app.py`,
which `pr-fast-lane-admission-5` ("PR Fast Lane (admission-sensitive 5)")
runs, shaped like lane 3 (`Tests/CI`'s `ADMISSION_5_TARGETS` pins it). The
item list's own file stays in lane 3, which keeps its 21-32 min. Measured
on B3's head, serially with the job's flags on 2026-12-01 at load 1.4-1.6:
the new file 132 passed in 200.0 s, about 7.5 CI-min of pytest at 2.24x and
about 11.4 on lane 3's slowest observed run (1.52x its fastest over its last
19 green runs), so 9.0-13.4 of its 35 min with 1.5-2 min of setup (the 118
moved tests took 218 s on 2026-11-29, at load 7-11). Lane 3's two Roleplay
files take about dev's time after the move: 510.6 s against 506.1 s on dev
d7bab8ee25, re-measured on 2026-12-01 at load 1.4-2.4 (a first reading of
611 against 669 s was load noise). Moving the whole item-list file instead
(654 s) would have put lane 5 at about 24-38 of its 35 min.

One more job: 36 eligible test jobs per PR on the full tier, 36 concurrent
test runners, 37 counting perf-guard (35, 35 and 36 on dev since TASK-36423's
project-index contracts job). In hybrid mode (`UI_LANE_MODE=hybrid`,
TASK-43400) it is one more as well: 26, 26 and 27 (25, 25 and 26 on dev).
