# Personal Context Dispatch Record Freshness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans inline with independent review checkpoints. Steps use checkbox syntax for tracking.

**Goal:** Refuse later automatic-context admission when an actually serialized record becomes stale, unavailable, private, inactive or expired.

**Architecture:** Preserve the original repository, owner/generation and local-policy reference. Capture only content-free record/version/scope/expiry identities at the original serializer's actual selection point. Authenticate each current selected head and typed encrypted record inside the existing canonical read transaction. Check captured selected expiry on the sync/async continuation immediately before yield, after verification/SQL closure. Preserve the immutable block rather than resampling or silently stripping it; explicit interview owner-only consent remains separate.

**Tech Stack:** Python frozen dataclasses, existing encrypted Personal Context repository/read leases, SQLite, pytest/Hypothesis.

**Tracking:** TASK-33000.33, immutable BASE `2ec045354701e5bdf224485ccfd625e305be4276`; reuse the approved parent worktree/inline execution.

ADR required: no new ADR
ADR path: `backlog/decisions/102-personal-context-profile-authority-sync-and-encryption.md`; `backlog/decisions/190-personal-context-purge-receipt-custody.md`
Reason: Direct implementation of approved current record-control/lifecycle/expiry intersection and per-attempt canonical admission. No storage/schema, Sync, provider transport, consent or custody redesign.

## Stage 1: Genuine Producer RED
**Goal:** Prove selected-record stale egress at the actual existing producer before runtime edits.
**Success Criteria:** Original authorized snapshot/AgentService calls provider after genuine selected record privacy/archive/delete change or controlled expiry; unchanged control permits. No missing new fields/classes/APIs count as RED.
**Tests:** Create `Tests/Agents/test_personal_context_dispatch_records.py` using original canonical/snapshot/native-owner fixtures and actual `agent`, `config`, `run` producer helpers.
**Status:** Complete

- [x] Independently review this entire plan against approved spec/ADR and current sources. Wegener approved exact selection/current-head/late-clock/owner-only/no-new-ADR boundaries; no actual contract conflict or parent-completion claim. Plan-only review, no edits/tests, reviewer closed.
- [x] Original service privacy/archive/delete and missing/corrupt selected heads: five genuine first-run provider negatives. Corrected head-only unchanged-manifest edit and retry were genuine original RED; timestamp setup failures are excluded. Runtime diff against BASE was empty throughout original RED.
- [x] Corrected expiry at/after deadline and both postverification sync/async body-entry assertions are genuine original RED in `/private/tmp/chatbook33-authentic-red.log`: six failed, one beforedeadline positive passed. First-run unchanged positive also passed. Stored timestamps use original service UTC millisecond clock and expiry-bearing working-context records; no product guard bypass.

## Stage 2: Original Selected Authority and Final Time Check
**Goal:** Fence exact source eligibility without invalidating unrelated unselected data.
**Success Criteria:** Current selected sources permit; stale/private/inactive/unknown sources and elapsed selected expiry refuse before body/provider. Both wrappers check time after verification, including async continuation delay; SQL closes first and original lease/cancellation/transport contracts remain unchanged.
**Tests:** Create `Tests/Personal_Context/test_dispatch_record_fence.py`; extend original actual-agent controls for retries/held admission and selection.
**Status:** Complete

Files:
- Modify `tldw_chatbook/Personal_Context/purge_models.py`: frozen slots `PersonalContextDispatchRecord(record_id, version_id, scope_id, expires_at=None)` with bounded exact strings and strict aware UTC immutable timestamp. Optional hidden exact tuple `records` on original dispatch reference; exact record type, unique record IDs, maximum256, scopes selected by original policy. `None` is unfinished automatic authority, distinct from authenticated empty tuple. Owner-only explicit consent remains policy/records None.
- Modify `tldw_chatbook/Personal_Context/context_service.py`: inside `_serialize_whole_records`, append record identity only when that whole record actually fits and is appended to JSON. Return those exact selected references as a sibling result; derive existing `source_version_ids` without matching/inference from version strings or serialized bytes. Attach through `dataclasses.replace` of the original reference. Fake authorized views with no reference retain existing rendering-only behavior. Unsupported-indicator-only snapshot has an authenticated empty selection.
- Modify `tldw_chatbook/Personal_Context/repository.py`: reject policy-bearing unfinished record authority at original validation boundary. Under `_assert_dispatch_identity`'s same `BEGIN`, fixed record-head/envelope joins plus decrypt/`ProfileRecord` validation require original record/profile/version/scope/expiry, active state, payload and agent-visible control. No public admitted reader or mutation/key operation inside dispatch. A small SQL-free freshness helper checks earliest captured selected expiry against current UTC immediately before each sync/async yield. Do not rely only on worker-time validation or return values from instrumented identity callbacks.

- [x] Minimal three-file implementation after original RED. Initial candidate `/private/tmp/chatbook33-green.log`: 13 passed in 193.88s. Preserve owner-only interview and context-free path, policy binding, actual original reference propagation, no new wire/durable metadata/ingress.
- [x] Unit/property controls cover mutable/duplicate/oversize/untyped authority, bad expiry, foreign scope, shared version IDs and exact budget selection. Candidate sole zero-budget expectation corrected to original retained reference/empty selection; final frozen qualification pending.
- [x] Expanded candidate actual current/corrupt/missing/stale, unselected private edit/override/expiry, retry, held admission, retained child and original Console cases passed. Final unchanged-source qualification pending.
- [x] Initial sync/async late-clock GREEN and expanded creator-thread SQL closure passed; original cancellation settlement controls included in final qualification. No sentinel/GC/filter/foreign-handle workaround.

## Stage 3: Frozen Qualification and Closeout
**Goal:** Verify and commit this scope while keeping full parent requirements intact.
**Success Criteria:** Actual producer and direct consumers pass; immutable BASE static/security comparison introduces no findings; byte custody matches passing coverage/review; ordinary local commits and official task readback. Parent remains open until all its gates actually pass.
**Tests:** New two modules plus existing `test_context_service.py`, `test_dispatch_policy_fence.py`, `test_personal_context_dispatch_policy.py`, snapshot identity, actual agent/Console/interview admission and Console snapshot modules. Run targeted modules only; split qualifying evidence only with explicit exact unchanged input custody, never label a failed run passing.
**Status:** Complete

- [x] Frozen eleven-module run194 passed1177.14s, exit0/errors0/failures0/skips0, one inherited Tools SyntaxWarning. Nineteen named runtime/test/config/fixture input hashes unchanged. Supplemental reviewer boundary module2 passed33.41s, original runtime and module hashes rechecked.196 unique scoped cases across two runs, not one196-case run. Main changedexec59/61=96.72%; defensive records-unavailable and same-version typed-ineligible raises unexercised. No FD-growth warning or numerical FD census; native ownership fixtures preserved, no full-suite/global-leak/whole-project coverage claim.
- [x] Eight-file static checks: Ruff8/11 current/BASE, runtimeBandit13/13, tests0/0 with B101 assertion exclusion only; new0/errors0. Original BASE pyproject identical, compile/AST/scoped formatting/whitespace clean. Two test-only lint findings repaired before final frozen run; first deliberately interrupted qualification remains unqualified.
- [x] Laplace reviewed runtime/contract against immutable BASE and found no blocker. Huygens found two genuine test coverage gaps; added real empty-selection and post-worker delayed-continuation controls,2 passed33.41s. Followup confirmed both findings resolved and no remaining test-module blocker; both reviewers closed. No runtime repair or platform/actual-peer inference.
- [x] Normal thirteen-file source/test/docs/task commit `fd71211f7d9e307d19ca3b93edb2f7a1b4faa56a`. Postcommit nineteen-input custody and eight-file static reports exactly match qualifying bytes. Parent/ignored ledger updated; official Done/readback and tracking-only closeout recorded below. No push/PR/merge, GC/prune, hook bypass or unrelated changes; inherited Git GC warnings left untouched.

Final test review identified two actual coverage gaps, not runtime bugs. Added
`Tests/Personal_Context/test_dispatch_record_boundary_controls.py` without
changing the frozen eleven-module inputs: original zero-budget snapshot with
authenticated empty selection reaches actual AgentService; original identity
worker settles before expiry, then a delayed event-loop continuation advances
to expiry and refuses body. Supplemental run2 passed33.41s; eight-file static
checks include this module; reviewer followup confirmed both gaps resolved.
Main final qualification completed as recorded above. Earlier
expanded candidate36 passed/one mistaken zero-budget expectation is preserved,
not a passing run; original authorized empty reference behavior was retained.

Source qualification and postcommit custody close this automatic-record unit,
not the parent objective. Original adaptive interview coordinator/provider probe
still sends a captured record after USER_ONLY change (one provider negative,
one unchanged consent positive); next fix must preserve explicit interview
consent independently of automatic runtime policy. Fallback, recovery, ACK,
canonical F9 Settings, actual HTTP peer and native rollout remain open.

Command template (use exact targets and unique suffix):

```sh
source /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/activate &&
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="/private/tmp:$PWD:$PWD/packages/tldw_profile_core/src" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p pytest_asyncio.plugin -p pytest_timeout -p hypothesis.extra.pytestplugin -p chatbook_agent_baseline_profile -o addopts='' -o cache_dir=/private/tmp/chatbook33-cache --basetemp=/private/tmp/chatbook33-run --timeout=90 -q --tb=short --show-capture=no <exact targets>
```

Manifest-only rejection is insufficient for head-only updates and needlessly rejects irrelevant unselected edits. Selected authority is not inferred from `source_version_ids` alone: different record IDs can share version strings, and overridden/overbudget/private records must not be captured. Already admitted/sent context cannot be recalled; a fresh next admission must refuse. Record conflict composition beyond the canonical selected-head contract, separate physical HTTP fallback admission, control-only recovery, cleanup-before-ACK, F9 Settings, actual peer and native rollout remain parent gates. .31 remains unsupported/To Do; no manufactured direct automatic ingress or complete purge/parity/erasure claim.
