# Adaptive Interview Egress Lease Plan

**Goal:** Enforce the accepted purge barrier at the actual configured-model
interview call, not merely when saving drafts or capturing context.
**Architecture:** Reuse the genuine canonical repository shared dispatch lease.
Capture the draft-bound immutable owner/generation with turns/eligible records;
launch injects the existing canonical repository. Nonstreaming provider work,
validation and any returned response close remain inside the shared lease.
**Tracking:** TASK-33000.24, parent TASK-33000; BASE `b49cc393c1`.
**ADR required:** No new ADR; direct accepted Stage3 adaptive-interview send
contract/ADR-190. No new storage/schema/dependency, coordinator or fallback.
**Workflow:** Approved inline executing-plans/TDD/review/verification.

## Stage 24.1: Prove Actual Egress Gap
**Goal:** Real canonical/request/coordinator owners expose missing send fence.
**Success Criteria:** Missing lease/reference RED; no mocked ownership bypass.
**Tests:** `Tests/Personal_Context/test_purge_interview_dispatch.py`.
**Status:** Complete

Genuine-owner RED: four intended missing request-reference failures, 13.33s.

1. Capture immutable owner/generation on adaptive requests from the already-pinned
   draft owner; fixed requests and non-egress provider test doubles stay unchanged.
2. Reproduce actual configured-call egress after committed purge and mutation
   entering a held admitted call. Add missing/wrong refs, fail/retry and closure.

## Stage 24.2: Wire Existing Owners
**Goal:** Minimal extension of the existing provider/coordinator/launch.
**Success Criteria:** Actual `_call` uses `canonical.dispatch_sync(reference)`;
no SQL/exclusive lease spans provider I/O; normal launch provides genuine owner.
Missing/refused proof yields bounded content-free errors, never a network fallback.
**Tests:** Pre-admission purge rejection, admitted call/close drain, typed refs,
coordinator snapshot provenance, unchanged fixed flow and response parsing.
**Status:** Complete

Minimal owner wiring: initial eleven genuine admission/drain/retry/coordinator
tests pass in 33.31s. Actual launch/dispatcher and SQL-free call/close qualification
passes with the production pack. The adapter-error passthrough privacy RED fails
in 3.88s; removing that passthrough gives four privacy controls GREEN in 11.46s.

1. Append optional immutable reference to `InterviewProviderRequest`.
2. Capture it from coordinator's fixed draft owner/generation; never rebind a
   stale request to fresh canonical state. Fixed mode remains local.
3. Inject genuine canonical repository into configured provider at launch.
   Unbound configured providers refuse before `_call` (no test-only bypass flag).
4. Hold its synchronous shared lease through the actual call, parse/validation
   and owned response closure; preserve existing pinned model/tools/streaming flags.
5. Update the three existing configured-provider tests with real disposable
   canonical owners/typed requests, retaining all output/schema assertions.

## Stage 24.3: Qualify and Commit
**Goal:** One independent scoped code review, targeted actual privacy/lifetime
tests, existing coordinator/launch regressions, exact static/security and commits.
**Success Criteria:** No new touched-scope findings or stranded owned work.
**Tests:** Venv pytest, Ruff/Bandit/compile/AST/range formatting/whitespace.
**Status:** Complete

Final six-module regression suite: 136 passed in 198.67s, no pytest warnings;
provider/coordinator/launch statement coverage 90%/92%/80%, combined 90%.
One independent scoped review found no runtime blocker and suggested answered
request coverage. The added case holds a real coordinator's answered request
before admission, then uses genuine local removal to advance generation and
destroy content; the original captured reference/turns/records remain pinned,
and no second provider call occurs. All twenty dispatch cases pass in 60.38s.
Production and existing-test hashes stay identical to the 136-pass run; only the
new test file gained that case afterward. No second clean-review claim.

Five final Python files compile/AST/format cleanly. Venv Ruff 10/13 current/BASE,
runtime Bandit 2/2 and test Bandit 2/2 (B101 excluded only for tests); zero new
findings or scan errors. Full inherited diagnostics remain recorded separately.
Normal scoped source commit `c95a3974bdb1ee5b80065b21e6cdc72bdc1a2b0c` contains exactly nine
qualified files. Final/precommit/postcommit static/hash reports are byte-identical;
all owned pytest/static handles are drained, reviewer closed, process audit found
no owned survivors. Existing shared Git GC warnings were left untouched.
Tracking-only closeout records this source identity; no push, PR or merge.

No automatic/background sync, new provider type or async conversion. Fixed
questionnaires still perform no egress. Already-sent provider content cannot be
recalled. Root/retry/child/Console lifetime integration, policy freshness,
coordinator/ACK/Settings/HTTP peer and concrete native custody remain parent gates.
