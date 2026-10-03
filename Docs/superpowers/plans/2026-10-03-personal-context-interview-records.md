# Adaptive Interview Record Freshness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans inline, with independent plan/code review and authentic producer TDD. Track checkbox steps incrementally.

**Goal:** Reject captured adaptive interview context whose selected records or scoped authority are no longer eligible at provider admission.

**Architecture:** Keep the original draft owner/generation and explicitly consented interview independent of automatic enablement. Capture exact record/version/scope/expiry and selected scope/version/workspace-binding metadata at the original coordinator request boundary. Authenticate those current typed objects in the existing canonical read transaction, then reuse the SQL-free final clock check and retained dispatch lifetime. Never resample the body or infer authority from serialized content.

**Tech Stack:** Existing service/repository, frozen local DTOs, Shared Core models, SQLite, pytest/Hypothesis.

**Tracking:** TASK-33000.34; immutable BASE `844643770aac6df28f647cf6b656afd8d13cf677`. Reuse the approved worktree and inline execution. No new wire/storage schema.

ADR required: no new ADR
ADR path: `backlog/decisions/102-personal-context-profile-authority-sync-and-encryption.md`; `backlog/decisions/190-personal-context-purge-receipt-custody.md`
Reason: Direct implementation of accepted user-only exclusion, canonical scoped ownership and adaptive-interview admission. No new consent, automatic grant, storage, transport or key-custody boundary.

## Stage 1: Genuine Interview Producer RED
**Goal:** Prove stale egress through original coordinator/configured-provider before runtime edits.
**Success Criteria:** Actual provider contact after original capture and selected privacy/local-only/lifecycle/head change, expiry or selected workspace mapping change; unchanged/unselected positives permit with automatic disabled. No missing-new-API/setup errors count as RED.
**Tests:** Create `Tests/Personal_Context/test_interview_record_dispatch.py`, reusing original canonical/installation/record fixtures, actual `ProfileInterviewCoordinator.start`, original memory-only owner-bound drafts and configured provider. Hold at its original `next_question` boundary after request capture, apply original service mutations or genuine clock changes, then invoke the saved real provider. Separate fixed-pointer corruption controls are not described as public unmap actions.
**Status:** Complete

- [x] Independent whole-plan review against approved spec/ADR and current code. Lagrange approved the whole plan against BASE844, no consequential findings; reviewer closed.
- [x] Corrected original RED: privacy/device-only/archive/delete/head-only and expiry at/after plus workspace remap/missing-binding/corrupt-scope all contacted provider (10 failures); unchanged, before-expiry and unselected edit positives passed (3). Exit1,140.33s, `/private/tmp/chatbook34-red-corrected.log`; runtime BASE diff empty until terminal.

## Stage 2: Explicit Selected Authority
**Goal:** Capture and authenticate the original explicitly selected source without imposing automatic policy.
**Success Criteria:** Original selected sources/empty selection permit. Stale/private/inactive/local-only/expired/missing/corrupt or mismatched authority refuses before contact. Explicit records are not accidentally limited by automatic serialization's 256-reference cap. Automatic local-only behavior and fixed questionnaire stay unchanged.
**Tests:** Add focused DTO/property/current/malformed/mismatch and actual retry/held/native controls; adapt only existing configured-provider test helpers to genuine captured authority after original RED.
**Status:** Complete

Files:
- Modify `tldw_chatbook/Personal_Context/purge_models.py`: append hidden `interview_scope: tuple[str, str, str | None] | None` (scope ID, scope version, selected binding version). Strict tuple/member validation; mutually exclusive with automatic policy. Complete explicit selection requires `records` tuple (including empty); bounded exact record DTOs and unique IDs must match this scope. Keep automatic cap256, but preserve original uncapped explicit record count. Generic owner-only reference with no selected data remains valid for existing non-provider control callers.
- Modify `tldw_chatbook/Personal_Context/service.py`: `capture_interview_dispatch_reference(scope_id, audience, owner, generation, existing_records)` reuses original `validate_interview_target` and current binding-version APIs. Compare original owner/path/profile, never replace owner/generation from current state. Fence binding version before/after target validation; missing workspace mapping refuses. Construct metadata only from the supplied original selected immutable records, not a new record read. Source changes between selection/capture are refused by final current-head comparison.
- Modify `tldw_chatbook/Personal_Context/interview_coordinator.py`: select existing records once; for actual owner-bound adaptive requests ask the canonical service to capture authority, then attach it to the same request. Fixed/ownerless local test providers retain their existing behavior. No selected authority enters durable draft state. Put authority preparation inside the existing safe provider-error boundary so normal unavailability does not expose details or break session settlement.
- Modify `tldw_chatbook/Personal_Context/interview_provider.py`: before serializing/calling, require a complete explicit (not automatic/owner-only) reference, exact selected request scope and record metadata, correct source profile/audience, and typed immutable record tuple. Mismatch/unavailable authority raises existing bounded `InterviewProviderError`. Never construct authority at send from a current owner or parse the serialized body.
- Modify `tldw_chatbook/Personal_Context/repository.py`: reuse the fixed typed scope-head read from automatic policy validation without changing its kind/grant behavior. Explicit scope requires captured current version, appropriate global/workspace kind and authenticated exact workspace binding version under the same original `BEGIN`. Authenticate `records` whenever selected metadata exists; additionally require `SYNCABLE` for explicit interviews, preserving automatic visible local-only records. Existing postverification sync/async clock, lease, cancellation settlement and SQL closure remain unchanged.

Reference construction:
```python
PersonalContextDispatchReference(
    owner, generation, records=tuple(selected_record_references),
    interview_scope=(scope.scope_id, scope.version_id, binding_version),
)
```

- [x] Minimal five-file implementation after corrected genuine RED; original 13 producer cases passed228.49s. Poincare runtime review found no consequential issues. No new repository admission/key operations in provider serialization.
- [x] Unit/property malformed/mutable/mixed authority, exact profile/scope/record mismatch, explicit empty and >256 refs, automatic256 cap and local-only semantics. Actual current/unselected/expired/stale retry and workspace mapping/corruption controls. Final reviewed supplemental7cases pass53.62s.
- [x] Existing genuine coordinator/launch, response-close/drain and creator-thread SQL/cancellation regressions pass within the recorded split qualification. Old owner-only request helpers use actual captured explicit metadata, not relaxed validation.

## Stage 3: Frozen Qualification and Closeout
**Goal:** Verify and commit this unit without substituting it for full parent completion.
**Success Criteria:** Named direct consumers pass on frozen bytes; exact BASE-relative static/security introduces no findings; review/coverage precise; normal local source and tracking commits, official task readback. Parent remains In Progress.
**Tests:** New interview-record modules plus existing `test_interview_coordinator.py`, `test_purge_interview_dispatch.py`, actual launch tests located by source search, automatic `test_personal_context_dispatch_records.py`, `test_dispatch_record_fence.py`, `test_dispatch_record_boundary_controls.py`, `test_dispatch_policy_fence.py`, `test_context_service.py`, and relevant service scope tests. Use targeted tests only, not an unapproved full suite.
**Status:** Complete

- [x] Frozen split qualification252unique cases:130passing unchanged cases from other main modules,81affected cases408.68s,34authority cases from boundary41pass127.19s,7final reviewed supplemental cases53.62s. Thirty current input hashes match; runtime unchanged between runs. This is not one252pass run. Original native guards/deadlines retained; no GC/filter/foreign-close workaround or numerical FD/global-leak claim.
- [x] Ten Python files AST/compile/scoped format clean; BASE-relative Ruff16/19, runtimeBandit17/17, tests2/2 B101 assertion exclusion only, new0/errors0. Fresh passing-run changed executable coverage56/58=96.55%, not whole-file/project coverage. Defensive missing scope and typed scope identity mismatch raises remain unexercised in these passing coverage sets.
- [x] Independent runtime/test review and verified repairs; changed-line coverage and residual limitations stated precisely. No platform/full-file/full-project/global-leak/peer proof inferred. Pascal's supplemental ordering assertion gap is closed by a delegated actual-record model_dump spy, verified read-only; all reviewers closed.
- [x] Update focused/parent plan, lessons, ignored ledger and official tasks; normal scoped source commit and tracking closeout, exact postcommit custody and task/status readback. No push/PR/merge, hook bypass, GC/prune or unrelated edits.

Command template:
```sh
source /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/activate &&
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="/private/tmp:$PWD:$PWD/packages/tldw_profile_core/src" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p pytest_asyncio.plugin -p pytest_timeout -p hypothesis.extra.pytestplugin -p chatbook_agent_baseline_profile -o addopts='' -o cache_dir=/private/tmp/chatbook34-cache --basetemp=/private/tmp/chatbook34-run --timeout=90 -q --tb=short --show-capture=no <exact targets>
```

Read-only original two-case probe already proves USER_ONLY contact with an unchanged explicit-consent positive; repeat at repository test source before implementation. Reject manifest-wide invalidation and send-time resampling. Separate physical HTTP fallback, receive-only Removed/Locked recovery, cleanup-before-ACK, canonical F9 Settings, actual HTTP peer and native rollout remain parent requirements. .31 remains unsupported/To Do, ordinary Sync v0. No full purge/parity/erasure guarantee.

Initial original RED returned nine genuine provider-contact failures, three valid positives and one false negative pass: a test used nonexistent `SyncMode.LOCAL_ONLY` rather than `DEVICE_ONLY`. The coordinator caught that setup exception before dispatch. Preserve `/private/tmp/chatbook34-red.log`, exclude that pass from evidence, and rerun with the real enum plus an explicit mutation-completion assertion before runtime edits.

Expanded candidate:91passed1failed1warning453.84s, not qualification. The bulk coordinator timeout90 occurred in original collection reading before authority capture/provider. Exact BASE844 source archive reproduced that same preparation timeout, plus two genuine scope-version-only stale provider contacts (3failed116.48s). Preserve both logs. The large integration now isolates the new service/provider boundary on 258 genuinely batch-committed records, compares every metadata/body identity, and makes tailindex257 stale; it does not qualify bulk coordinator preparation performance. A genuine enum fixes the new serializer warning.

Descartes test review found four meaningful coverage/evidence gaps; targeted repair readback confirms all addressed structurally: automatic-disabled mapped workspace empty/nonempty positives, authenticated global/workspace scope-version-only edits on empty selection, held admission positively reaching the saved boundary with the exact bounded refusal, and bulk exact identities/stale tail. No runtime repair was needed. Both reviewers closed. Frozen named targeted qualification with coverage and before/after hashes is running; its result, native cleanup, coverage and final commits are not yet claimed.

Final main attempt245cases returned242passed2failed1setupError1022.47s;29inputs unchanged, preserved `/private/tmp/chatbook34-final-*`. Fix the missing explicit create CAS keyword in the new workspace fixture, not runtime. Existing durable draft construction timed out in the original private SQLite helper's5s prepare handshake; canonical metadata setup failed closed with lifecycle unavailable, whose original wrapper masks its underlying native/I/O exception. Isolated BASE durable+UI collection passed11.83s and is not a reproduction of the combined failure. Neither native availability incident is claimed fixed.

Serialized affected3module qualification81passed408.68s, no failure/error/skip/warnings. Boundary2module qualification41passed127.19s; its new7case import-only formatting repair was requalified7passed32.29s. The qualified set uses130unchanged passing main cases,81affected,34unchanged authority and7final boundary cases. `/private/tmp/chatbook34_custody_split.py` validates252unique cases,30current inputs and exact runtime equality. Passing coverage uses only the three passing reports, not failed-main coverage. Source/runtime/test reviews, static checks, precise residuals and ordinary commits remain separate from parent completion.

Supplemental review found that provider-contact refusal alone did not assert the
claimed pre-serialization ordering. The seventh case now records actual
ProfileRecord.model_dump calls and asserts none alongside zero provider calls;
runtime ordering was already correct. Pascal confirmed the repair structurally
and closed. Final reviewed supplement7passed53.62s, exit0, unchanged inputs,
no errors/failures/skips/warnings; `/private/tmp/chatbook34-supplement-reviewed-*`
supersedes the earlier seven-case bytes. Refreshed ten-file static report
`/private/tmp/chatbook34-static-reviewed.json` and split custody validate current
30 inputs/252 unique cases, runtime unchanged and passing changedexec56/58.
Normal source/tracking commits and official closeout readback remain pending.

Source `acf5e5661b369ac344a768e75af223bb73e636f4` committed the thirteen scoped
files normally. Postcommit30-input custody still matches252 unique cases;
ten-file refreshed static report equals reviewed precommit output exactly.
Official child is Done/all5ACs; parent stays In Progress/AC1-6open7checked.
Focused and parent plans/task records are the tracking-only closeout scope;
ignored ledger stays untracked. All required sessions and reviewers settled.
Inherited nonblocking Git GC warnings retained, no housekeeping. Next required
gate is genuine per-physical llama HTTP fallback freshness/admission, then
receive-only recovery, cleanup-before-ACK, F9 Settings, real-peer/native rollout.
No full parent/goal completion or broader guarantee is implied.
