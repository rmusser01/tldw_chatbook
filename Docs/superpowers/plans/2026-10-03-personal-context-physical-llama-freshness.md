# Physical Llama Personal Context Freshness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans inline with independent whole-plan/code review and original-producer TDD. Update checkbox steps incrementally.

**Goal:** Refuse a physical llama HTTP attempt whose original selected Personal Context is no longer eligible, including a separate stream-to-completion fallback.

**Architecture:** Preserve the original captured source and generic provider lifetime, but hand the initial synchronous agent preparation lease to fresh per-physical-request ownership for llama HTTP. The original repository privately binds its verified repository/reference and live process-scoped preparation owner to the existing copied model-task context. At each llama HTTP boundary, settle release of preparation admission exactly once, acquire a fresh canonical async lease, and retain it through physical response closure. No authority comes from bodies, no owner/body resampling or nested leases; purge can run between attempts.

**Tech Stack:** Existing canonical repository, ContextVar/Event, asyncio executor/shield, Console gateway, httpx MockTransport, pytest and existing owned native fixtures.

**Tracking:** TASK-33000.35; immutable BASE `83231983b7d76db6c2b41ccc76e18158af844b9c`. Reuse approved worktree and inline execution. Parent33000 remains open.

**Design Status:** Corrected whole plan approved by Bernoulli. The rejected
retained-lease proposal is not implemented. No ADR amendment has been approved;
this revision follows the already accepted per-request lease contract. Runtime
remained at BASE through approval and authentic terminal RED. Implementation
may proceed under the accepted per-request contract.

ADR required: no new ADR for the corrected per-request implementation
ADR path: `backlog/decisions/190-personal-context-purge-receipt-custody.md`; `backlog/decisions/102-personal-context-profile-authority-sync-and-encryption.md`; lazy imports per `backlog/decisions/097-boot-budget-ratchets.md`
Reason: Actual fresh cross-process admission and retained physical closure directly implement ADR-190. The synchronous logical caller retains its original captured source, but releases preparation admission before a fresh physical lease; it does not keep one lease across fallback. The previously suggested uninterrupted lease requires an explicit amendment and is not chosen without requester approval. No new storage/wire/consent/key custody or automatic enablement boundary.

## Stage 1: Original Producer RED and Plan Review
**Goal:** Prove the separate actual HTTP freshness gap before implementation.
**Success Criteria:** Original AgentService -> _StreamingModelAdapter -> ConsoleProviderGateway -> actual HTTP MockTransport sends original selected body at/after expiry after first response closes. Before-expiry fallback permits. Missing APIs/setup errors do not count as RED.
**Tests:** Create `Tests/Chat/test_personal_context_llama_freshness.py` from disposable original probe, reusing original canonical/installation/record/owned-agent fixtures, expiring_snapshot, config/agent/run, real resolution and model lifeline. Empty actual HTTP stream closes and advances original canonical UTC clock; genuine fallback HTTP records original payload. Negative count expects only initial contact and RUN_ERROR, positive two contacts/RUN_DONE. No manually manufactured dispatch wrapper as producer proof.
**Status:** Complete

- [x] Read-only original probe: at/after expiry2failed, before-expiry1passed43.59s; `/private/tmp/chatbook35-probe.log`. Runtime untouched/target clean at BASE. External-root marker warnings and inherited SyntaxWarning retained, not setup RED.
- [x] Independent review of the corrected whole plan against accepted ADR/spec and actual original source. Initial Beauvoir review rejected retained-lease semantics; corrected plan approved by Bernoulli for all three stages. Runtime BASE diff empty through approval. Ordinary completion cancellation during HTTPX EOF closure must be qualified as a Stage2 gate, including first completion and fallback.
- [x] Repeat authentic three-case RED from repository test source:2failed1passed30.71s/exit1,1inherited SyntaxWarning. Exact actual HTTP contact assertions fail at/after expiry; before-expiry control passes. No missingAPI/setup RED. `/private/tmp/chatbook35-red.log`; runtime BASE diff empty through terminal.

## Stage 2: Fresh Physical Admission Handoff
**Goal:** Admit each physical llama attempt under a fresh lease while preserving exact original source and physical cleanup ownership.
**Success Criteria:** Stale/unknown/malformed source refuses before HTTP; current and ordinary context-free calls permit. Initial preparation lease closes exactly once before physical acquisition. SQL and cancellation settle before release. Purge can acquire between attempts; copied dead/foreign-process context cannot authorize a later send.
**Tests:** Original actual HTTP expiry/control cases; initial stream and nonstream delayed-admission expiry; genuine public mutation or committed purge before fallback lease acquisition; pinned reference identity and creator-thread SQL closure; initial transfer cancellation; copied dead context/no native work; context-free isolation and concurrent independent original calls; fresh stream and completion physical-close/repeated-cancellation controls. Final automatic-work revocation during held admission must prevent HTTP. Do not perform public exclusive mutations inside an admitted shared lease or count caught fixture errors as refusal. Native guards and production deadlines stay unchanged.
**Status:** Complete

Files:
- Modify `tldw_chatbook/Personal_Context/repository.py`: private process-scoped preparation owner containing original repository/frozen reference, live Event and initial lifecycle context under a Lock. `dispatch_sync` acquires/verifies exactly as before, binds the private owner only after admission, still yields None, and finally deactivates/resets context and closes any remaining initial lease once. If no llama physical handoff occurs, generic call/parse/response.close lifetime is unchanged. A new async context manager `physical_dispatch()` returns a no-op only if no private context is present (ordinary path); otherwise require exact typed live/current-process owner and complete selected source. Settle off-loop initial lease release once; recheck live status; use the unchanged original `repository.dispatch(original_reference)` for fresh acquisition/current metadata/final expiry and physical lifetime; recheck live status before yielding. Never sample replacement owner/generation/records. Preserve the existing async executor/context/shield settlement; a narrow `_settle_dispatch_worker` may share that unchanged pattern for initial native release and current identity verification. No creator-owned SQL handle is transferred or closed by another thread.
- Modify `tldw_chatbook/Chat/console_provider_gateway.py`: import `physical_dispatch` at its use sites, preserving lazy Console boot. After original trace adapter admission, wrap each actual llama stream request and its existing awaited response cleanup in `async with physical_dispatch()`. Wrap completion post/body consumption and response settlement likewise. The initial stream's physical lease exits before fallback transition/trace/admission; fallback completion enters its own fresh lease. Keep `_check_automatic_dispatch()` after all new awaited admission, with no intervening await before adapter entry, preserving reservation settlement. Preserve capture/trace, sensitive logging and cancellation semantics. Qualify owned completion body closure on both sensitive and ordinary HTTP paths; if a real cancellation closure gap is demonstrated, use existing owned stream/cleanup primitives rather than shielding generation indefinitely. No AgentService/adapter bypass or fake-gateway accommodation, authority kwargs or body fields.
- Create `Tests/Personal_Context/test_physical_dispatch_handoff.py` for genuine original source/context/initial-native retirement and cancellation settlement. Extend the actual-agent HTTP module with a held third lifecycle acquisition (initial preparation, first HTTP, fallback HTTP) before the saved real OS acquisition. Main test performs the real public mutation/committed purge only after initial HTTP has closed and its lease is released, then resumes; require zero fallback contact and exact original ref. Hold native SQL checks on their creator worker, never inspect/close a live foreign SQL handle. Existing HTTP-close deadline controls must exercise the physical phase, not accidentally time out before new admission; repair test timing only if evidence proves that cause, retain production/overall guard deadlines and exact worker settlement.

Physical handoff sketch:
```python
owner = _CURRENT_SYNC_DISPATCH.get()
if owner is None:
    yield
else:
    owner.assert_active()
    await settle_initial_release_off_loop(owner)
    owner.assert_active()
    async with owner.repository.dispatch(owner.reference):
        owner.assert_active()
        yield
```

The initial lifecycle generator captures its holder at entry and removes that
same reader on release. Private-path StorageLease.close explicitly supports
worker retirement; this transfers only an owned native lock handle, not SQL.
Serialize close-once state and settle worker completion on cancellation before
the logical caller can end. Context copying already occurs at the original
asyncio model-loop submission. Deactivate the source before logical scope exit,
and reject late/foreign-process copied context before any acquisition/HTTP.
Each physical async lease uses the original repository's current verification
and final UTC check. Hold it through actual response closure, never between
initial-stream closure and fallback admission. No SQL over HTTP awaits or lock
upgrade/nesting. This qualifies the demonstrated llama HTTP path; unrelated
hidden SDK request internals remain separate evidence scope.

- [x] Minimal implementation after genuine producer RED; same original cases GREEN in exploratory12passed100.91s, including original first/fallback completion-close controls. Retirement failure candidateRED1failed9.29s repaired by deactivating the unknown owner; independent scoped runtime review Lorentz approved.
- [x] Genuine current/unknown/late-source/isolation/off-loop/final-clock and native-owner cancellation/response-close tests pass on final frozen runtime bytes: 31 cases245.30s. Review repairs include actual live creator SQL, exact per-invocation references, first-stream repeated cancellation and observed shutdown cleanup success; original native guards are unchanged.

## Stage 3: Frozen Qualification and Closeout
**Goal:** Qualify and commit this unit without implying parent completion.
**Success Criteria:** Named consumers/current byte hashes, BASE-relative static/security/changed coverage, independent reviews and normal commits/readback; limitations preserved.
**Tests:** New two modules plus selected direct original Consumers: `Tests/Agents/test_personal_context_dispatch_records.py`, `Tests/Agents/test_personal_context_purge_dispatch.py`, `Tests/Chat/test_personal_context_purge_dispatch.py`, `Tests/Personal_Context/test_dispatch_record_fence.py`, `Tests/Personal_Context/test_dispatch_record_boundary_controls.py`, relevant gateway llama fallback/trace/capture tests found by source search. No unapproved full suite.
**Status:** Complete

- [x] Frozen named qualification with before/after runtime/test/common input hashes and terminal reports: fresh31passed245.30s, consumers102passed629.78s, gateway75passed13.54s/398deselected, 208 unique passing cases across three runs, not one208pass run. Reports `/private/tmp/chatbook35-{fresh,consumers,gateway}-qualified-report.json` and matching logs/JUnit/coverage; current35-input custody `/private/tmp/chatbook35-custody-final.json`. No errors/failures/skips; two runs retain one inherited SyntaxWarning each. Failed readiness/setup/candidate attempts remain failed evidence, never silently reclassified as passing.
- [x] AST/compile/touched range format/whitespace and immutable BASE-relative Ruff/Bandit (B101 assertion exclusion only for tests): five Python files clean; Ruff62/63, runtimeBandit17/17, tests0/0, new0/errors0. Final static exactly equals reviewed static. Passing-only combined changed executable111/125=88.8%: repository65/65, gateway46/60. Fourteen uncovered reindented legacy usage/structured-thinking/think-splitter lines4516-4522,4539-4541,4554-4563; all new admission/cleanup lines exercised. Reports `/private/tmp/chatbook35-static-final.json` and `/private/tmp/chatbook35-passing-changed-coverage.json`. No new findings in changed code.
- [x] Independent runtime and test/evidence reviews: Bernoulli whole-plan Approved, Lorentz runtime Approved, Volta repaired test code and final evidence/custody Approved. Final evidence independently matches208 unique terminal passes,35 current hashes, raw static results and the exact three passing coverage inputs; no actionable discrepancy. All reviewers closed. No FD census/global native leak/platform/real-peer/real-fork guarantee inferred.
- [x] Normal scoped source commit `7f9dc4adbeacb2cd77fd6edf2c24ad966652c5dd` includes nine reviewed files. Postcommit35-input custody and five-file static exactly equal qualifying evidence; BASE..HEAD whitespace clean. Official task completion/parent-open readback and ignored ledger checkpoint accompany this tracking-only closeout. Parent recovery/cleanup-beforeACK/F9/actualpeer/native rollout remain open; .31 unsupported/ToDo, Syncv0. No push/PR/merge, hooks bypass, GC/prune or unrelated changes; inherited Git GC warnings preserved.

Command template:
```sh
source /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/activate &&
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="/private/tmp:$PWD:$PWD/packages/tldw_profile_core/src" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p pytest_asyncio.plugin -p pytest_timeout -p hypothesis.extra.pytestplugin -p chatbook_agent_baseline_profile -o addopts='' -o cache_dir=/private/tmp/chatbook35-cache --basetemp=/private/tmp/chatbook35-red --timeout=90 -q --tb=short --show-capture=no Tests/Chat/test_personal_context_llama_freshness.py
```

The requester was offered retained-lease semantics as an alternative, but no
amendment approval has been received. This corrected draft implements the
already accepted per-request lease contract. Do not treat a preselected UI
option as a submitted human choice or amend ADR-190 without explicit approval.

Initial whole-plan review also identified a revocation window after new awaits;
this revision requires a final automatic-work check after physical admission and
held-revocation coverage. At that checkpoint both review repairs were design changes only, not a
claimed runtime fix. Stage1 original-producer RED remains valid; original source
bytes were unchanged through second whole-plan approval. No runtime closure
claim was made by that review; held cancellation controls subsequently passed
on the frozen final bytes described above.

## Qualification Limits

Preserve `/private/tmp/chatbook35-extended.log` (24 test bodies passed plus two
teardown errors), `chatbook35-fresh-final` (27 passed plus one snapshot setup
error) and interrupted `chatbook35-fresh-reviewed` (exit130); none counts as
passing qualification. The historical snapshot exception was swallowed by the
original builder and its cause remains unavailable. Passive observation now
surfaces original fixture failures without substituting authority or retrying.
Creator-owned disposable automatic ledger cleanup was repaired; no global
native leak/availability conclusion follows. The old physical-close test's real
0.2s timeout now arms at actual HTTP body entry; production deadlines and native
guards are unchanged, and a separate fresh-admission timeout control passed.

This unit qualifies explicit gateway physical requests and response cleanup,
not hidden SDK/internal HTTP hops, real peer transport, all-platform native
custody, full-suite health, complete purge or parity. Parent33000 stays open;
recovery/cleanup-before-ACK/F9/actual-peer/native rollout and Syncv0 remain.
