# Personal Context Dispatch Read Leases

Tracking: TASK-33000.22, parent TASK-33000. Implement the accepted lifecycle
contract in the purge recovery plan/ADR-190. Dependency: TASK-33000.21.
BASE: `ab48ad4bad` (normal TASK-33000.21 tracking closeout).
ADR required: no new ADR; reuse the accepted cooperative shared/exclusive guard.

## Stage 22.1: Prove Lease Contract
**Goal**: Genuine fixed-registry lifecycle instances lack the planned sync/async
dispatch admission/lifetime interfaces.
**Success Criteria**: Focused RED is missing behavior, not fixture failure.
**Tests**: `Tests/Personal_Context/test_purge_dispatch_leases.py`.
**Status**: Complete (eight intended missing-interface failures in 3.65s;
initial two in 2.70s).

## Stage 22.2: Implement Shared Admission
**Goal**: Minimal extension to the existing lifecycle and installed portalocker;
no new store, lock library or caller-asserted provenance.
**Success Criteria**: A pinned shared OS lease blocks exclusive mutation through
the caller-owned lifetime; control proof is read existing-only. No SQL spans the
body, no shared-to-exclusive upgrade, no exclusive lease over network I/O.
Async acquisition/settlement runs off the event loop and survives cancellation.
**Tests**: Shared readers, writer contention/drain, bounded timeout, unavailable
or fenced proof, invalid generation, errors and repeated cancellation.
**Status**: Complete. Sync/async real shared leases use the existing pinned lock
file and authenticated existing-only control discovery. Domain admission errors
and caller cancellation retain their intended semantics; native worker completion
is settled before returning. No new dependency/store or provider wiring.

## Stage 22.3: Qualify Cooperating Lifetimes
**Goal**: Real thread/process/fork and async schedules, one independent review,
baseline-relative Ruff/Bandit/compile/format and normal scoped local commits.
**Success Criteria**: No stranded lease or new finding; limits remain explicit.
**Tests**: Lease tests plus existing lifecycle/admission callers as appropriate.
**Status**: Complete. Source committed locally as `6e07cac1de` with exactly six
task-owned source/test/plan/tracking files. One review completed/closed with two P2 cancellation
gaps; both reproduced in RED and fixed at the executor settlement boundary.
Five focused GREEN in 4.41s. Native plain/fork teardown GREEN two in 6.29s;
explicit context teardown follows the existing fixture, avoiding full inherited
interpreter shutdown. Task-owned subprocess sessions are cleaned as a group.
First finalized lifecycle run: 66 passed in 38.11s, 96% lifecycle coverage;
terminal/public recheck coverage added afterwards, final rerun pending.
Two Python files compile/parse/format; Ruff and runtime/test Bandit zero findings
and errors against BASE (B101 tests only). No second clean-review claim.

Frozen final qualification: 80 targeted passes in 97.51s, exit 0, no pytest
warnings, 96% lifecycle coverage. This includes all 27 new dispatch cases,
42 existing lifecycle cases and 11 genuine owner/cold-import regressions.
Explicit terminal fences and public async shared rechecks are included.
Static report `/private/tmp/chatbook-dispatch-lease-static-frozen.json`:
runtime SHA256 `0d497e1816e4573352b6af1df41bf72ad3839f93118165c7f4b9eb4519ba5b31`,
test SHA256 `191b6665166f070a7cadac4c3d3912272dbfb0f273d7e591e55701465ff57d4f`.
Native fixture stderr is file-backed, descendants have task-owned sessions,
and fork teardown exercises the context exit without inherited interpreter
shutdown. Final run has no cold import stall; it does not establish a general
config import diagnosis or OS/native credential qualification. Normal scoped
source commit complete; tracking closeout separate. No push/PR/merge.

This unit does not wire actual root/retry/child/Console/interview sends. Their
trusted current-canonical identity/generation check under the shared lease,
captured snapshot provenance and transport/stream closure remain required.
Lifecycle generation validation alone is not proof of current canonical state.
No provider egress, native Windows, real-keyring, cleanup/ACK/UI/peer, physical
erasure or complete purge/parity qualification is claimed here. Old
uncooperative processes require stop/upgrade; no process-local lock fallback.
