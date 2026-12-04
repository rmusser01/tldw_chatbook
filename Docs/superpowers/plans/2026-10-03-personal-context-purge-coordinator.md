# Personal Context Receive-Only Purge Coordinator

Task: TASK-33000.37. Parent: TASK-33000.
BASE: `c7061c5a80b16d91e5083dfc10fee91a48849c42`.
ADR required: no. ADR path: `backlog/decisions/190-personal-context-purge-receipt-custody.md`.
Reason: direct composition of the accepted Stage 3 service interfaces, original
cleanup owners and qualified committed ACK transport. No new schema or authority.

## Contract

Implement `PersonalContextPurgeService` in the existing `purge_service.py`.
Inject genuine control-only canonical/draft owners, fixed durable state,
lifecycle/verifier/receipt protector, exact immutable binding, original server
service, original local runtime, canonical protector and explicit link custodians.
Validate collaborator types, provenance and captured object identities; no
ordinary runtime bootstrap, automatic profile/key creation or client replacement.

`check_server_deletion` first discovers authenticated local control entries by
installation path. An exact pending entry goes directly to recovery; terminal
acknowledgement is a local result without HTTP. An unrelated binding cannot be
hidden by the selected peer or caller-supplied profile. With no committed entry,
capture the exact live peer/link and check existing integrity custody under
lifecycle admission before requesting purge-only pages. Bound each explicit
action to four pages. Empty `has_more`, repeated/null/no-progress cursor on an
incomplete page, or the page limit returns bounded retry status, not local
deletion. A completed page with an exact authenticated barrier remains admissible
when `next_cursor` is null or unchanged; ACK uses the barrier's delivered cursor.
Validate the raw
exact barrier using existing adapter/HMAC and existing key custody under exclusive
admission immediately before independently sealed received-journal/FULL fence
commit. Multiple incompatible barriers are attention-required; do not guess a
receipt. Recheck peer/link after HTTP and before first admission/destruction.

`resume` uses only the exact authenticated original committed decision and never
fetches another barrier. Run original `cleanup_committed_purge` off-loop; keep
its original owner preflight, lifecycle and checkpoint contracts. After all keys
are confirmed removed and all native work is settled, recheck captured sources
and original peer revision, then call only
`acknowledge_committed_personal_context_purge`. After its exact successful echo,
reacquire exclusive lifecycle admission, reauthenticate original committed proof,
and publish `acknowledged` through the original FULL/CAS state owner. Release
every exclusive guard and SQL transaction before HTTP. Lost response or phase
commit failure remains retryable with original cursor/time/idempotency. Legitimate
cooperating terminal advancement is idempotent. Terminal content-free fences and
receipt custody remain; no ordinary cursor update or mutable-link recreation.

`recover_local_fence` is synchronous/local-only authentication and bounded status
discovery. The existing atomic Sync fence already closes all installation
admission; this entry point never creates a substitute fence, fetches or loads
content/link keys, destroys content or advances cleanup. Pending entries report
retry-required, terminal ones acknowledged, unavailable/foreign proof attention.
Actual startup wiring remains required in the parent, before ordinary admission.

Finite workers copy context and settle through repeated cancellation before
return. Original file-backed Sync, canonical and draft transaction owners close
their native connections on that same creator thread; SyncState has no cached
thread-local handle, so the generic cached-owner helper is unnecessary here.
Capture genuine collaborators once and reject replacements
at callback entry, after every await and under final destructive admission.
Bounded known failure classes map to content-free result codes; cancellation
propagates after settlement and unknown programming errors propagate.

First receive admission must recheck the peer after original receipt sealing.
`begin_personal_context_purge` and `advance_personal_context_purge` accept optional **pure**
`admission_guard` callback and invokes it after original custody/snapshot reads
under their original write transactions before changing journal/fence/phase rows. The
coordinator's guard checks only captured object identities and the original
runtime's immutable state/revision snapshot, with no keyring/authentication
resolution, network, other SQL or lifecycle acquisition inside that callback.
Full peer/credential/link validation remains outside SQL under the lifecycle
guard. This closes selection switches during synchronous custody and native write
acquisition without retaining SQL over credential I/O or nesting transactions.
Apply this guard to first admission and final acknowledged-phase publication.
Existing callers omit the guard and preserve their existing owner contract.
There is no new schema, proof capability or ordinary transport API.

## Stage 1: Establish Requirements
**Goal**: Genuine local owners and real client HTTP serialization demonstrate
the absent coordinator; document/review the complete implementation intent.
**Success Criteria**: Intended API feature-absence RED, not setup/privacy RED;
plan reviewed before runtime changes.
**Tests**: New `Tests/Personal_Context/test_purge_service.py` with real cleanup,
lost response and terminal/no-key recovery positives and owner failure controls.
**Status**: Complete
- [x] Record whole-plan review and genuine feature-absence RED.

Locke whole-plan review initially rejected an overbroad null-cursor rule; exact
server fallback was verified and the rule narrowed to incomplete pagination.
Corrected whole plan Approved before runtime edits; reviewer closed. Original
local cleanup positive plus four API feature-absence failures completed in
28.86s without warnings/setup errors (`chatbook37-feature-red3`). Five further
receive API feature-absence cases use actual empty registry/link custody and
HTTP fixture identities. These are missing-functionality RED, not original
producer privacy/security failures. First command plugin-registration failure
and second command unrelated default pytest temp cleanup warnings are retained
separately; original test/locking/durability guards were not changed.

## Stage 2: Compose Original Owners
**Goal**: Implement all three accepted service entry points and terminal phase.
**Success Criteria**: Receive admission and complete cleanup precede ACK;
restart, cancellation and stale collaborator/peer schedules stay fenced.
**Tests**: No barrier/malformed HMAC, pagination, exact source changes, original
owner and each phase faults, repeated cancellation while real native work lives,
distinct-task lifecycle probe during HTTP and terminal reopening without keys.
**Status**: Complete
- [x] Implement and verify receive/recovery/terminal status and checkpoints.

Whole-plan and optional pure-admission-guard amendment reviewed before their
runtime edits. Ptolemy approved the runtime and narrow guard repair; Raman's
five test/evidence findings were verified and repaired, followed by scoped
approval. An execution-only mistake remained in the new pagination assertion:
actual purge pulls are GET/domain-query requests, not JSON POST bodies. The
44-case candidate had 41 passes and three JSONDecodeErrors, all original input
hashes unchanged; preserve it as unqualified. Corrected assertion-only delta
reviewed against the actual client, without changing runtime guards. Final
coordinator module: 44 passed in 385.37s, exit 0, no warnings/errors/skips, frozen
47 selected common inputs. Other qualification groups remain in progress.

The genuine synchronous admission revision gap was reproduced after original
seal, receipt opening and native write acquisition (three RED failures in
21.37s). Original state begin/advance now use an optional pure veto at original
write entry and before commit; coordinator source/snapshot checks perform no
credentials, keys, other SQL or lifecycle acquisition inside the transaction.
Three narrow GREEN controls passed in 16.64s before independent repair review.
The generic cached-connection helper was removed because this original Sync
owner already closes each native file connection in its creator's context
manager; no wrapper/GC retirement evidence is claimed.

## Stage 3: Qualify and Commit
**Goal**: Independently review and qualify this service boundary, not rollout.
**Success Criteria**: Current source/fixture/config inputs match terminal passing
targeted reports; no new BASE-relative Ruff/Bandit findings; normal local commits.
**Tests**: Complete new module, original owner composition, committed ACK,
purge transport, state repository API and journal/registry/lifecycle affected
controls, in six named serial runs with both touched runtime modules covered. Run targeted
pytest only with project venv and unchanged native guards; preserve failed runs.
Ruff/Bandit runtime and tests (B101 excluded only tests), AST/compile/format,
passing-only changed executable coverage, `git diff --check`, final readback.
**Status**: Complete
- [x] Independent runtime/test review and qualified scoped evidence.
- [x] Normal source/tracking commits, official Backlog/readback and local ledger.

### Qualified Evidence

Selected terminal runs: fresh 44 in 385.37s; committed ACK 49 in 498.98s;
original owners 27 in 249.06s; scoped transport 144 in 14.34s; scoped proof 163
in 39.38s; scoped state APIs 84 in 33.82s. These are **511 unique cases across
six runs**, not one 511-case invocation. All selected reports have exit 0, zero
failures/errors/skips and no pytest/coverage warnings. The first three use the
frozen original driver and 47 selected common input hashes; the last three use
a separate scoped driver with its own additional hash (48 inputs), while all
47 common hashes remain identical before/after/current. Runtime/test bytes did
not change between these final runs.

The original transport/proof/state bodies passed but their overbroad coverage
arguments requested an unimported coordinator module. Those warning reports
remain diagnostic, excluded from final selection. The three scoped reruns
measure only their actual Sync state module; the first three measure both
touched runtime modules. No warning filter, runtime/native guard or test was
changed to obtain clean reports. The frozen original driver/batch is preserved.

`/private/tmp/chatbook37-custody-precommit.json` validates selected report
identities/counts/current common and supplemental hashes. Passing-only union
coverage is `/private/tmp/chatbook37-changed-coverage-final.json`: changed
executable lines **186/199 (93.5%)**, coordinator 175/186 and state 11/13.
Thirteen executable lines are uncovered, not exercised claims: coordinator
99/117/159 construction/source refusals; 236 no-journal status; 252 generic API
transport mapping; 283/289 missing integrity custody; 344/360/364 concurrent
terminal short-circuits; 400 existing-pending Check delegation. State
1089/1193 noncallable optional-guard refusals are also uncovered. This is not
whole-module, repository, every interleaving or native-platform coverage.

`chatbook37-static-final.json` and `chatbook37-static-precommit.json` are
identical: Ruff 3 current/5 BASE inherited, runtime Bandit 4/4, tests 0/0 with
B101 excluded only for assertions, no new findings or scan errors. All three
Python files compile/parse, touched ranges/new test format clean, and whitespace
passes. Hashes: coordinator `76e39f08ef824f9319f598ed758000e0d31da8a97d529171afc57e25003020c9`;
state `f086bc0a2a6cb2a71d4611a83a6f7f20749e6f06d16158ebddf70601102aec79`;
test `b170ede8cf74f15fe0d7c1cad6aac126818ae5231a0e99f7306b1e896e1583bd`.
Tesla final evidence/custody-only review Approved, no actionable discrepancies;
current source, common/supplemental hashes, report/JUnit/log selection, unique
counts, static lineage and changed coverage independently reconciled. Reviewer
closed. Normal seven-file source commit
`4b0cb6c112089f1abe3c1e9fb22c466ed66be716` completed; post-source custody and
static reports exactly match qualification, BASE-to-HEAD whitespace clean.
Child completion and parent-open official readbacks accompany the tracking-only
closeout. Existing nonfatal Git gc.log/unreachable-object warnings are retained;
no housekeeping or hook bypass. No runtime/test edits in the tracking closeout.

## Remaining Parent Gates

App control-only composition, canonical F9 worker/actions and stale completions,
actual server HTTP canaries/restarts, concrete native custody and stop/upgrade
rollout remain open. TASK-33000.31 direct Console integration remains unsupported
and To Do. Ordinary Sync remains v0. No full suite, platform/keyring erasure,
global leak, hidden HTTP-hop or complete parity claim. No push/PR/merge/GC.
