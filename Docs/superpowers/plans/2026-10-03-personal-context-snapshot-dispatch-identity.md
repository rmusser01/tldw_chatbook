# Snapshot Dispatch Identity Implementation Plan

> Use superpowers:executing-plans for the accepted inline workflow.

**Goal:** Capture genuine canonical snapshot ownership and reauthenticate it
under shared read admission before a future actual provider attempt.
**Architecture:** Reuse the existing immutable owner, lifecycle and repository.
A content-free frozen owner/generation value is evidence to check, not an
authority grant. Repository-owned read SQL authenticates the current manifest
and custody while a real shared lease is held; close SQL before yielding.
**Tech Stack:** Existing Python dataclasses, SQLite, asyncio and lifecycle.
**Tracking:** TASK-33000.23, parent TASK-33000. BASE `f3cdc6ee79`.
**ADR required:** No new ADR; accepted Stage3 snapshot/read-lease contract and
ADR-190. No schema/storage/dependency or provider contract redesign.

## Stage 23.1: Prove Missing Identity Contract
**Goal:** Actual durable canonical/view/snapshot owners expose missing behavior.
**Success Criteria:** Intended missing-reference/admission RED, not fixture errors.
**Tests:** `Tests/Personal_Context/test_purge_snapshot_identity.py`.
**Status:** Complete. Intended producer missing-reference RED 1/8.51s after
normal opt-in fixture setup; initial missing value/read boundary RED. Plan
review approved the scoped accepted contract; reviewer completed/closed.

- [x] Add immutable value validation and actual authorized snapshot provenance.
- [x] Add genuine repo sync/async body admission and stale/current ownership tests.
- [x] Run targeted RED before runtime edits.

## Stage 23.2: Implement Owning Read Admission
**Goal:** Minimal existing-owner changes, no SQL or exclusive lease over body.
**Success Criteria:** Reference owner/path/gen match active authenticated metadata
and manifest; current custody matches the cached epoch; missing files never
create. All read worker work settles before cancellation releases the lease.
**Tests:** Wrong owner/gen, changed/removed/corrupt/fenced metadata, missing DB,
genuine shared body lifetime and canceled off-loop verification.
**Status:** Complete. Minimal runtime implemented, first GREEN 16 cases;
one fixture custody UPDATE refused by immutable SQL trigger, now exercises a
genuine competing selected origin. Review schema downgrade gap reproduced in
four genuine RED cases (sync/async, fenced/unfenced) and requires exact current
schema without migration. Native readonly connection contract RED proved the
need for `read_only=True`; corrected. Focused fix GREEN 12 cases in 39.30s,
including shutdown cancellation with worker success/failure and no SQL/lock loss.

- [x] `purge_models.py`: frozen `PersonalContextDispatchReference(owner,generation)`.
- [x] `service.py`/`context_service.py`: append optional reference to the immutable
  authorized view/snapshot and copy it from the real authenticated manifest.
- [x] `repository.py`: add `dispatch_sync(reference)` and `dispatch(reference)`;
  reuse lifecycle leases, compare trusted actual path/current identity and
  custody, authenticate manifest in a short existing-only owning read transaction.
  Async verification uses context-copied executor Future and shielded settlement,
  preserving cancellation after worker completion; no helper Task abandonment.
- [x] Run focused GREEN and existing context/lifecycle/canonical callers.

## Stage 23.3: Qualify and Commit
**Goal:** One scoped independent code review, exact security/static/regression
evidence and normal local source/closeout commits.
**Success Criteria:** Review findings reproduced/fixed; no new touched-scope
findings. Source hashes remain those qualified. Parent stays incomplete.
**Tests:** Targeted pytest only; venv Ruff/Bandit, compile/AST/formats/whitespace.
**Status:** Complete. Normal nine-file source commit `827bb1ef0c`. One scoped
independent code reviewer completed/closed;
schema gap and a concurrent formatter-restoration import error were identified
and reproduced. Both fixed; no second clean-review claim. Unrelated formatter
changes were removed; new ranges are formatted, old formatting is retained.
Candidate static has no new findings against BASE (Ruff 9/10, runtime Bandit
15/15, test Bandit 0/0), no scanner errors. Final frozen regression/security
evidence follows; targeted snapshot/context/lifecycle/owner run completed.

Frozen final: 116 targeted passes in 240.32s, exit 0, no pytest warnings.
This includes 26 new identity cases, context builder, all existing shared/exclusive
lifecycle cases and selected genuine canonical/bootstrap/cleanup callers.
Context builder coverage 95%, purge models 83%; large repository/service totals
are only 43%/45% and are not full-suite coverage. Five source hashes and exact
baseline-relative report are in
`/private/tmp/chatbook-snapshot-dispatch-static-frozen.json`, unchanged from the
reviewed candidate. Ruff 9/10, runtime Bandit 15/15, tests 0/0, no new findings or
scanner errors; compile/AST and formatting checks pass. Source commit complete,
tracking closeout separate. New wrapper statement coverage 100%, canonical
identity helper 89.5%; no complete branch/repository coverage claim.

- [x] Review, qualify, update task/plan and commit explicit scope normally.

No actual root/retry/child/Console/interview send uses this boundary yet. Pure
builder fixtures may remain unbound; later actual send boundaries must refuse
nonempty profile blocks without references. Generation/owner values alone do
not establish producer authority, current policy, stream closure or native
credential custody. No provider/ACK/Settings/peer/parity proof is claimed.
