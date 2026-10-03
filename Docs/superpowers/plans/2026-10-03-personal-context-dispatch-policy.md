# Personal Context Dispatch Policy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this approved parent scope inline with independent review checkpoints. Steps use checkbox syntax for tracking.

**Goal:** Refuse later automatic-context sends after the captured local runtime policy or selected workspace binding changes.

**Architecture:** Preserve the original repository and owner/generation reference. Add a frozen content-free policy revision fence to that same reference from the already version-fenced authorized context view. Compare and authenticate those exact revisions inside the existing canonical read admission, close SQL before provider work, and retain existing physical cleanup. Explicit interview consent uses owner-only references and remains distinct from automatic personalization.

**Tech Stack:** Python dataclasses, existing encrypted Personal Context repository, SQLite, cooperative lifecycle leases, pytest and Hypothesis.

**Tracking:** TASK-33000.32; immutable BASE `53b69077625d5bdb4b13d49a1fd194fc94186d30`. Existing worktree and approved parent inline execution remain in use.

ADR required: no new ADR
ADR path: `backlog/decisions/102-personal-context-profile-authority-sync-and-encryption.md`; `backlog/decisions/190-personal-context-purge-receipt-custody.md`
Reason: Direct implementation of the approved current local-grant and per-attempt canonical admission contracts. No schema, persistence, Sync, transport or consent redesign.

## Scope Correction

TASK-33000.31 prerequisite review found no automatic non-agent direct/prebuilt producer at BASE. Disposable preview consumers only render/export/estimate; live injection enters AgentConfig through the first-request planner and existing AgentService lease. No missing-field or copied-preview RED is valid. Keep .31 To Do with original ACs open. Existing producer controls: six passed, one inherited warning, 38.61s in `/private/tmp/chatbook31-prerequisite.log`.

This child covers global/scope local policy and the selected workspace binding only. Record privacy/expiry freshness, separately issued HTTP fallback admission, receive-only recovery, cleanup-before-ACK, Settings, actual peer and native rollout remain parent gates. Do not claim complete current-policy/privacy or parity qualification.

## Stage 1: Original Producer Regression
**Goal:** Demonstrate the actual stale policy send before runtime changes.
**Success Criteria:** Real authorized snapshot and original AgentService send contacts provider after committed disablement on BASE; existing-current control succeeds. Failures are provider-call assertions, not missing APIs/setup.
**Tests:** New `Tests/Agents/test_personal_context_dispatch_policy.py`, reusing genuine installation/canonical/snapshot and native owner fixtures; existing Console producer controls.
**Status:** Complete

- [x] Independently review this plan against ADR102/190 and original producer source. Hypatia approved narrow scope; exact pointers/heads and encrypted-envelope authentication are required. Preserve default PROPOSE when a scope policy is genuinely absent. Commit changes between admissions, not inside held calls.
- [x] Write original producer disablement/disable-enable/scope/binding, owner-only automatic authority, retry and current encrypted corruption controls.
- [x] Runtime diff against BASE empty for all RED runs. Original producer RED4 failed/1 passed42.05s; owner-only/retry RED2 failed18.87s; encrypted global/scope/binding corruption RED3 failed27.59s. All actual provider-entry assertions, no missing APIs or setup failures; logs `/private/tmp/chatbook32-{red,authority-red,authentic-red}.log`.

## Stage 2: Capture and Recheck Original Policy
**Goal:** Preserve selected authority through the original request-local dispatch identity.
**Success Criteria:** Stale or missing automatic policy refuses before entry; unchanged policy permits; explicit interview owner-only reference works; no nested lease, owner resampling, wire/persisted metadata, SQL over provider work.
**Tests:** New `Tests/Personal_Context/test_dispatch_policy_fence.py`; snapshot identity test alignment and original agent/Console/interview dispatch regressions.
**Status:** Complete

Files:
- Modify `tldw_chatbook/Personal_Context/purge_models.py`: frozen `PersonalContextDispatchPolicy` containing immutable unique `(scope_id, version_id | None)` policy revisions (global first plus one/two selected scopes), optional exact workspace binding `(scope_id, version_id)`. Strict bounded validation, no content, hidden repr. Optional typed `policy` sibling on `PersonalContextDispatchReference`; owner-only reference remains valid for explicit interview.
- Modify `tldw_chatbook/Personal_Context/service.py`: at authorized_context_view return, construct policy from the exact existing `global_policy_version`, `scope_policy_versions`, and `selected_binding_version`; do not reread current service/owner at send.
- Modify `tldw_chatbook/Personal_Context/repository.py`: in `_assert_dispatch_identity`'s existing read-only transaction, fixed-table lookup of the captured policies/binding; require exact current pointer and authenticated encrypted head alignment. Validate encrypted global enabled policy, scope policy shape and binding shape. Missing/changed/unverifiable metadata raises bounded `ProfileLockedError`. SQL closes before yield. No call to public admitted readers inside the shared dispatch lease.
- Modify `tldw_chatbook/Agents/agent_service.py`: nonempty automatic block requires typed policy-bearing original reference; keep plain sends and owner-only explicit interview separate.
- Modify `Tests/Personal_Context/test_purge_snapshot_identity.py`: assert exact original owner/generation plus captured policy rather than old owner-only whole-reference equality.

- [x] Add malformed/duplicate/mutable/oversize fence, typed reference, stale/missing metadata, selected binding, SQL-closed sync/async, held-before-admission and original identity controls. Existing async cancellation controls remain in the targeted qualification.
- [x] Capture selected revisions and authenticate fixed pointers, heads and encrypted metadata under existing admission. Also authenticate selected Scope profile/ID/version/kind before granting default PROPOSE. No owner resampling, extra lease or SQL over provider work.
- [x] Actual retry, child reference propagation, retained disabled child with a context-free parent and original Console bridge controls added or reused.
- [x] Original nine egress REDs passed in first candidate run; initial run52 passed/1 failed217.31s is not qualification because async closure probe attempted a foreign-thread SQLite operation. Corrected probe checks closure on the original creator worker; nine ownership/interleaving cases passed80.81s. Self-review Scope missing/corrupt admission gap RED2 failed19.15s, minimal authentication repair GREEN3 passed25.06s. Preserve failed logs separately.

## Stage 3: Qualification and Review
**Goal:** Qualify this exact scope and commit without overstating the parent milestone.
**Success Criteria:** Focused new/existing direct consumers pass, no new static/security findings, frozen bytes match tests and review, ordinary local commits and official Backlog readback.
**Tests:** New two modules, `Tests/Personal_Context/test_purge_snapshot_identity.py`, `Tests/Personal_Context/test_purge_interview_dispatch.py`, `Tests/Agents/test_personal_context_purge_dispatch.py`, `Tests/Agents/test_personal_context_prompt.py`, `Tests/Chat/test_personal_context_purge_dispatch.py`, `Tests/Chat/test_console_personal_context_snapshot.py`; additional failing direct consumer only as needed.
**Status:** Complete

- [x] Run scoped runtime coverage and original native/FD ownership guards without changing thresholds, forcing GC, filtering warnings or closing foreign handles. Split qualification: final affected three modules56 passed351.73s, plus118 unchanged passing cases in the earlier run;174 unique scoped cases. Failed initial run is preserved, not relabeled green. Final14-file manifest matches current bytes; all runtime and other seven test modules unchanged. No numerical FD-growth or global leak-free claim.
- [x] Compile touched Python, check changed formatting/whitespace; compare Ruff and Bandit on touched runtime against immutable BASE. Fresh post-run Ruff57/65, runtimeBandit21/21, tests0/0 excluding B101 assertions only; new0/errors0, scoped formatting/AST/compile/whitespace clean. Changed executable runtime coverage68/73 (93.15%), not whole-file/project coverage.
- [x] Hypatia independently approved latest narrow source after selected Scope authentication. No remaining correctness/security/compatibility blocker. Reviewer ran no tests; no new API/ADR/lease redesign. Residual negatives for workspace Scope and authenticated identity/kind mismatch are not independently exercised; selected Scope global missing/corrupt controls are. Record this coverage limit, not an invented defect.
- [x] Update this plan, parent scope correction/progress and official task with exact evidence/limits. Source committed normally as `c88f22a99dce43bd4c11ebdc6ac42eeb3394ba72`; official .32 Done/all4ACs readback confirmed. Parent remains In Progress and .31 To Do. No hook bypass, push/PR/merge; tracking-only closeout records this completion.

Focused test command template (substitute exact node/module list and unique run suffix):

```sh
source /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/activate &&
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="/private/tmp:$PWD:$PWD/packages/tldw_profile_core/src" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p pytest_asyncio.plugin -p pytest_timeout -p hypothesis.extra.pytestplugin -p chatbook_agent_baseline_profile -o addopts='' -o cache_dir=/private/tmp/chatbook32-cache --basetemp=/private/tmp/chatbook32-run --timeout=90 -q --tb=short --show-capture=no <focused targets>
```

Expected RED: original actual provider is called after policy disablement. Expected GREEN: no provider entry after stale policy; current/context-free/explicit-interview controls pass. Full suite is not authorized.

Candidate static comparison includes immutable BASE's original pyproject for identical Ruff Python-target inference. First incomplete temporary archive comparison is excluded. Corrected candidate: Ruff57/63 current/BASE, runtime Bandit21/21, tests0/0 excluding B101 assertions only; new0/errors0. AST/compile, changed formatting and whitespace clean. Frozen ten-module coverage/native regression is running; exact args and before/after byte manifests are retained under `/private/tmp/chatbook32-qualified*`. No final test, global leak, record privacy/expiry, fallback or parent-completion claim yet.

The first frozen ten-module run has now finished: 170 passed/1 failed/1 inherited SyntaxWarning in1249.20s, exit1, all14 Python inputs unchanged. The sole failure is the existing explicit-interview removal test's `held.wait(3)`, before actual dispatch. The immutable BASE isolated test passed15.44s; this is not a baseline failure reproduction. Original coordinator preparation precedes this gate and does not execute the new automatic-policy checks. Test-only repair waits for the actual event while surfacing completed future errors; main finally releases and the original worker is joined under the unchanged overall test timeout. No runtime code changed. Added genuine current encrypted scope-policy and workspace-binding positive sends plus missing-binding validation negative.

Final qualification is intentionally split: the full three changed test modules pass56 cases351.73s with coverage and original ownership guards. Retain118 other cases from the seven unchanged modules only because their complete inputs and all four runtime hashes match the first frozen manifest. `/private/tmp/chatbook32-final-report.json` records exact replaced modules and both byte manifests; `/private/tmp/chatbook32-split-evidence.json` validates174 unique cases and current14-file custody. Preserve the failed initial report rather than calling it passing. Fresh post-run static is57/65 Ruff,21/21 runtimeBandit,0/0 testBandit B101-excluded, new0/errors0;68/73 changed executable runtime lines covered. No FD-growth warning appeared; no numeric FD census was performed. Zeno independently reviewed the final test-only gate repair and added positive/negative cases: no blockers, no tests run, reviewer closed. Source commit `c88f22a99dce43bd4c11ebdc6ac42eeb3394ba72` contains16 exact scoped files; postcommit14-file custody and ten touched-Python static report match final qualification, tracked worktree/BASE..HEAD whitespace clean. .32 Done/all4ACs officially read back; parent/.31 and recorded residual gates remain open. Inherited GitGC warnings unchanged; no required test or reviewer remains running.
