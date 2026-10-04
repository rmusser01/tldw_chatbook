# Committed Personal Context Purge ACK Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans inline with original-owner TDD and independent whole-plan/runtime/test reviews. Update checkboxes incrementally.

**Goal:** Send an authenticated exact-cursor purge ACK from complete committed recovery proof after cleanup has deleted mutable links and content keys.

**Architecture:** Add an explicit committed-recovery entry point on the existing ServerSyncService, requiring the original PurgeJournalVerifier and same fixed Sync registry. Separate peer/account/client/revision capture from live-link authority without relaxing existing pull or live-link ACK. Settle off-loop journal verification before HTTP and again after response, then recheck current peer/policy on the continuation; use the existing exact ACK wire/echo behavior.

**Tech Stack:** Existing ServerSyncService, immutable purge journal/verifier/lifecycle, copied ContextVars/executor/shield, actual TLDWAPIClient/httpx MockTransport, original local cleanup and private SQLite fixtures. No dependency or schema change.

**Spec:** Approved parent `Docs/superpowers/plans/2026-09-26-personal-context-purge-recovery.md`, Stage3; accepted ADR190 post-journal Removed/Locked recovery and cleanup-before-ACK. This focused plan does not complete the coordinator or UI.

**Tracking:** TASK-33000.36; immutable BASE `ee7d2d4ce27782766d2399c7d745b5ae9e92c5a7`. Reuse current worktree/branch and inline execution. Parent33000 stays open.

## Global Constraints

- Domain personal_context.purge, schema1, adapter1, exact delivered receipt cursor, stable original applied_at and idempotency key; no blob ACK or ordinary cursor updates.
- Original exact authenticated peer/account, configured client credentials, server headers and runtime revision remain required, including selection switch-away-and-back.
- Complete authenticated keys_removed/acknowledged proof from the same fixed existing registry is required; a supplied receipt alone is not cleanup authority.
- No content/interview/link key loading/creation, mutable-link recreation, profile bootstrap, ordinary sync, new background traffic or barrier refetch.
- No SQL transaction or exclusive lifecycle guard over HTTP. Native verification work settles on cancellation and closes SQL on its creator before the owning operation returns.
- Unknown/corrupt/missing/foreign/incomplete proof refuses; no recovery bootstrap/migration/fallback repair. Existing native custody refusals remain intact.
- No production caller uses the legacy live-link ACK as post-cleanup recovery. New coordinator integration is separate and must call the proof-requiring entry point.
- No new ADR amendment: direct implementation of accepted ADR190. Parent recovery composition, canonical F9 actions, actual peer and native rollout remain open; Syncv0, .31 unsupported/To Do.
- Scoped tests only, venv first, Backlog through official tools, normal scoped commits; no push/PR/merge/hook bypass/GC/prune/unrelated changes.

## Stage 1: Original Cleanup-to-ACK Evidence and Review
**Goal:** Establish the actual mismatch without a missing-API privacy claim.
**Success Criteria:** Original cleanup reaches authenticated keys_removed/all targets deleted, exact live-link capture works before cleanup, then original ACK refuses because cleanup removed the mutable link. No runtime edits before whole-plan review and repository evidence.
**Tests:** Original owner composition, canonical/interview/Sync/key cleanup, exact journal readback and actual ServerSyncService with TLDWAPIClient/MockTransport. Test binding principal and seeded Personal Context artifact principal come from the actual observed disposable authentication context before original journal admission; no post-commit authority rewriting.
**Status:** Complete

Files: create `Tests/Sync_Interop/test_personal_context_committed_purge_ack.py`; modify only test source for RED before runtime implementation.

- [x] Disposable original probe `/private/tmp/chatbook36-probe3.log`:1 genuine post-cleanup transport failure and1 live-link positive passed47.09s. Runtime BASE unchanged. First missing-fixture errors and second seed-principal provenance refusal are preparation failures, not ACK RED.
- [x] Authentic repository reproduction using existing raw ACK method, plus positive original capture:1failed1passed40.63s, no warnings/setup errors, `/private/tmp/chatbook36-red.log`. Exact original cleanup/proof/linkabsence checks completed before raw ACK refused `personal_context_purge_link_mismatch`; runtime BASE diff empty through terminal. Retain failure unchanged as historical producer evidence. New proof API's initial absence is a feature/TDD assertion, not the producer privacy reproduction.
- [x] Independent whole-plan review Faraday Approved all three stages after current-source/immediate post-HTTP ordering corrections; reviewer closed. Read original transport peer capture/ACK, verifier, native worker settlement and cleanup owners completely. Runtime BASE diff empty through approval and both original/feature RED.

## Stage 2: Explicit Committed Recovery Transport
**Goal:** Permit only positively authenticated complete cleanup to use the original ACK protocol without a live mutable link.
**Success Criteria:** New proof path sends once only after exact complete journal admission, refuses stale/unknown authority before HTTP, settles native work on cancellation and leaves all local destructive phases unchanged. Existing live-link control pull/ACK remains unchanged.
**Tests:** Genuine local cleanup then actual HTTP ACK; raw live-link route still refuses missing link. Terminal restart needs only receipt custody, not content keys. Wrong receipt/cursor/applied_at/registry, tampered or incomplete proof, proof failure, auth/peer/revision/policy switch during admission or response all refuse. Lost ACK retries identical original parameters without GET; response echo mismatch never reports success. SQL-free/exclusive-free HTTP and held real creator SQL cancellation are exercised separately from a merely delayed post-read wrapper.
**Status:** Complete

Files: modify `tldw_chatbook/Sync_Interop/server_sync_service.py`; new test module above. Existing runtime owners/verifier/client protocol stay unchanged.

Interfaces:
- Consume `PurgeJournalVerifier.require_committed(receipt, allowed_phases=("keys_removed", "acknowledged")) -> PersonalContextPurgeJournal`, original lifecycle/state registry and actual ServerContextProvider runtime snapshot.
- Produce `async ServerSyncService.acknowledge_committed_personal_context_purge(*, receipt: PersonalContextPurgeReceipt, journal_verifier: PurgeJournalVerifier) -> dict[str, Any]`. Caller cannot choose applied_at; read it from exact committed journal. Do not advance local acknowledged phase here; coordinator owns that durable step after return.
- Add narrow private `_capture_purge_peer(binding)` returning original client/state/revision/peer identity, with original authenticated server/account/client credential checks but no mutable-link read. Existing `_capture_purge_context(binding)` composes this with unchanged exact live-link lookup and a final peer/revision equality check.
- Add narrow private original ACK wire sender for request/response echo validation, called by both wrappers under the existing producer/policy scope. It does not authorize cleanup; wrappers supply admitted client/receipt/applied_at. Avoid a generic callback-based transport framework.
- Add private proof verifier requiring genuine verifier, actual PersonalContextLifecycle/PurgeReceiptProtector/SyncStateRepository, matching fixed state DB identity/path and verifier protector identical to that registry's original `_require_purge_custody()` result. Capture the original actual service repository plus verifier/lifecycle/repository/protector/registry-custodian binding once before awaiting; replacement during either proof/response interval refuses even when a coarse path or key material matches. Never refresh that capture after an await. Check this capture before native proof work as well as on the caller's continuation. Delegate original exact committed verification and require complete deleted targets/keys_removed or acknowledged. Do not accept a DTO or unsupported cache adapter as proof or load canonical storage. Native work uses original copied-context/executor/shield/settlement pattern locally, without importing private repository dispatch authority.

Order on the new path:
```python
enforce_existing_ack_policy()
peer = capture_original_authenticated_peer(receipt.binding)
journal = await settle_original_committed_verification(receipt, journal_verifier)
enforce_existing_ack_policy()
require_same_peer(peer)  # after awaited proof, no await before adapter entry
require_same_state_source()  # never resample a replacement registry
response = await send_original_exact_ack(peer[0], receipt, journal.applied_at)
enforce_existing_ack_policy()  # immediately after HTTP, before more native work
require_same_peer(peer)
require_same_state_source()
await settle_original_committed_verification(receipt, journal_verifier)
enforce_existing_ack_policy()
require_same_peer(peer)  # including switch away/back during response/proof
require_same_state_source()
return response
```

Proof rechecks must accept legitimate keys_removed -> acknowledged progression by another cooperating coordinator while retaining exact immutable receipt/applied_at/inventory; no equality on mutable phase alone. A cancelled admission or post-response verification settles its original worker, then propagates cancellation; it never marks local acknowledgment or refetches. No exclusive lifecycle/SQL is retained across send. Unknown currentness or response settlement remains retryable at the later coordinator, not success.

Faraday whole-plan review initially NotApproved for one verified ordering gap:
the post-HTTP path started native proof before its immediate currentness check.
The corrected order checks policy/peer/all captured source bindings after every
public await, including HTTP and final proof. Tests hold proof after original
verification settles and replace the service repository at the same path; a
separate actual HTTP callback replaces it and requires no second proof worker.
This is a plan correction, not a claimed runtime fix; runtime remains at BASE.

- [x] Write/observe feature RED on the new explicit proof API:2failed2passed55.73s, no warnings/setup errors, `/private/tmp/chatbook36-feature-red.log`. Missing-API AttributeErrors are explicitly feature absence, not original producer privacy RED. Genuine positive original owners construct proof; no fake success verifier or manually completed cleanup journal for integration positives. Original capture and raw missing-link refusal controls pass.
- [x] Minimal implementation then focused GREEN:15passed324.75s, no warnings/setup errors, `/private/tmp/chatbook36-green.log`. Candidate only, not frozen qualification. Original raw no-link refusal remains an intentional guard; the explicit proof path handles post-cleanup recovery.
- [x] Add terminal reopening/lost-response/exact-wire/echo negatives, mutation/currentness/held native cancellation and SQL-free/exclusive-free HTTP controls.43 total cases prepared; final frozen qualification below. Fixture shutdown errors propagate; original guards/deadlines remain unchanged.
- [x] Independent scoped runtime and test review, including the constructor/custodian binding repair and six new admission/currentness cases. Heisenberg narrow repair Approved blob2c1ff517efe569e8adfefb53482333f85233b530; Singer new-test scope Approved. Eight repair/real-positive cases passed122.39s,41deselected; reviewers closed. These candidate passes are not frozen final qualification.

Heisenberg scoped runtime Approved, no actionable findings, runtime blob
`44fbd90dbf11d049897ad61554f12b27c6da0c5a`; reviewer closed. Subsequent
runtime edits remove unused raw-wrapper imports and format touched lines only.
Initial native boundary candidate3failed9passed24deselected186.74s is retained:
the test observer incorrectly applied existing-only proof-read assertions to the
final ordinary journal readback. Restricting observation to original
`existing_only=True` fixed all three native checks:3passed33deselected56.20s.
No runtime/native guard change or promotion of the failed report.

Singer test review NotApproved two verified coverage gaps: same-task HTTP
exclusive-probe reentry and final-proof interval lacking source replacement.
Tests now await a distinct-task original lifecycle probe inside the actual HTTP
callback and check same-path service/verifier registry, lifecycle and protector
replacement after the second original proof.9-case repair candidate passed
147.78s. A final test-review P2 correctly distinguished missing-key refusal
from bad newly recreated key refusal: original exact-reference missing-key
reads now succeed as negative checks before/after refusal, and creation-capable
custody calls fail the test.1-case repair passed30.23s. Singer Approved; no
remaining actionable scoped findings in that earlier test scope. No native guard changes.

Later narrow construction clarification found a verified P2 missed by the prior
runtime approval: PurgeJournalVerifier's constructor does not validate its supplied
lifecycle/protector. Actual registry custody history deliberately normalizes
deleted flags and cannot substitute for original committed terminal discovery.
Unknown cache/open adapters can therefore fabricate cleanup admission while
holding an actual registry. External admission RED3failed61.99s: each unsupported
construction emitted one MockTransport ACK. Two used uncommitted terminal-shaped
proof over genuine complete received inventory; the detached typed protector
case used genuine cleanup but lacked the registry custodian binding. These are
unsupported-construction conformance negatives, not original-producer privacy
RED, production occurrence or hostile same-process security claims.

First frozen43fresh850.75s and144legacytransport31.34s passed on the prior bytes;
retain those reports as partial/superseded evidence. The obsolete owners run was
interrupted via its observed pytest process only: exit1,15partial JUnit cases,
255.98s and pytest tmp_path stashKeyError during interrupted setup; unqualified,
not a clean report. All old processes settled; proof group never ran. Six new
repository RED cases now exercise original-collaborator admission and exact
registry custodian replacement after all three awaited intervals. Runtime
remained unchanged through repository RED6failed43deselected99.91s, no warnings
or setup errors. Minimal typed/custodian repair preserves the original actual
crypto/registry/lifecycle guards, captures custodian5 once, and short-circuits
first-four identity failure before touching a changed registry. All eight
repair/genuine-positive cases passed122.39s, no warnings or setup errors. Both
narrow reviews approved. All four final named runs remain mandatory; no source
commit/Done claim.

## Stage 3: Frozen Qualification and Closeout
**Goal:** Qualify this transport unit without implying completed recovery composition or parity.
**Success Criteria:** Frozen current inputs, terminal scoped reports, BASE-relative static/security/changed coverage and independent final evidence review; normal commits and official readbacks.
**Tests:** New module; full existing `Tests/Sync_Interop/test_personal_context_purge_transport.py`; direct original `Tests/Personal_Context/test_purge_owner_composition.py`; selected journal/verifier/registry/cold import controls according to touched dependency risk, no full suite.
**Status:** Complete

- [x] Frozen named qualification:49fresh644.27s,144legacytransport25.34s,27owners290.59s,163proof47.16s, all terminal passing with no pytest warnings/errors/failures/skips.383 unique cases across FOUR runs, not one run. All38 common current input hashes match before/after every run and final custody report. Failed fixture/native/setup/interrupted reports remain failed/unqualified, never silently promoted by later passes.
- [x] Compile/AST/touched-range format/whitespace, immutable BASE Ruff/Bandit comparison (test B101 assertion exclusion only), changed executable coverage and uncovered lines. Final static matches repair evidence exactly: Ruff13/13, runtime Bandit0/0, tests0/0, new0/errors0. Passing-only fresh/transport coverage67/69changed executable lines97.1%; uncovered peer revision change during synchronous capture and defensive post-proof applied_at mismatch raises are explicit, not exercised claims.
- [x] Erdos final independent evidence/custody Approved: all383 unique cases across four reports and all38 current before/after input hashes reconcile; static/coverage/uncovered lines and RED/failed-report classification agree. Reviewer closed. No hidden SDK/real peer/global leak/native-platform/full-suite claim.
- [x] Normal six-file source commit `a0719048f810ad5b9f99f159bea64ea761839c9c`; postcommit38-input custody/383-case evidence and scoped static exactly match qualification, BASE..HEAD whitespace clean. Official child Done/all5AC and parent In Progress/AC1-6open7checked readbacks confirmed. This tracking-only closeout records the final state; source/tests stay frozen, no push/PR/merge/hook bypass. Parent coordinator/ACK-phase checkpoint/F9/actualpeer/native rollout stays mandatory; Syncv0.

Frozen helper `/private/tmp/chatbook36_qualify.py` captures the common union of
runtime, direct test/fixture/owner/native/client/config/helper inputs before and
after every named terminal run, with JUnit for all four groups and branch
coverage for the actual source-bearing fresh/transport groups only. Original
owner/proof controls qualify their behavior without artificial zero-data
coverage against an unrelated transport module.
`/private/tmp/chatbook36_batch.py` runs exactly fresh/transport/owners/proof
serially and stops on failure. Failed/preparation/candidate reports retained;
no full suite or actual peer is run. Current static freeze: Ruff13/BASE13,
runtime Bandit0/0, tests0/0 (B101 assertion exclusion only), new0/errors0,
compile/AST/touched-range formatting/whitespace clean. Repaired final source
SHA2564d46d715211e4be73cb8d1bb7abca34d1a234db1b6b7f9447e4e45cd0fedc9d6,
newtestc8a9518ac202af66a9775277713ef4b8a9a946db0b18a6b537b8f27a394444a6.
Final fresh49passed644.27s and legacy transport144passed25.34s, no pytest
warnings/setup errors/skips,38-input hashes unchanged through each terminal.
Original owners27passed290.59s and proof163passed47.16s, no pytest warnings/setup
errors/skips, matching the same38-input freeze. Final custody report confirms
383 unique case IDs across the four runs and all current inputs equal their
terminal reports. Erdos independent evidence/custody Approved with no actionable
discrepancies; reviewer closed. Normal source commit and postcommit custody,
static equality and whitespace verified. Child Done/all5AC and parent-open
readbacks confirmed; this tracking-only closeout makes no additional runtime,
peer, platform, full-suite or overall parity claim. Inherited nonfatal Git gc.log
and unreachable-object warnings remain untouched, no GC/prune/cleanup.

Command template:
```sh
source /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/activate &&
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="/private/tmp:$PWD:$PWD/packages/tldw_profile_core/src" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p pytest_asyncio.plugin -p pytest_timeout -p hypothesis.extra.pytestplugin -p chatbook_agent_baseline_profile -o addopts='' -o cache_dir=/private/tmp/chatbook36-cache --basetemp=/private/tmp/chatbook36-red --timeout=90 -q --tb=short --show-capture=no Tests/Sync_Interop/test_personal_context_committed_purge_ack.py
```

No activation/bootstrap factory, mounted Settings, actual server peer, native
keyring-route adoption or local acknowledged-phase publication is introduced by
this unit. Those remain explicit parent gates. The raw live-link transport is
not weakened to turn missing rows into authenticated recovery authority.
