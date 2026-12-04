# Serialized Console Writer Retirement

**Tracking:** TASK-33000.29; related TASK-33000.28 and .27; parent TASK-33000.
**ADR check:** Existing ADR-079 and operation-owned native borrowing contract. No new authority, schema or admission policy; no new ADR.

## Stage 1: Original Callback Qualification
**Goal:** Prove retention and capture actual writer owners before runtime edits.
**Success Criteria:** Original SQL/writer callbacks expose newly retained native handles; success/failure controls fail on native lifetime, not setup assumptions.
**Tests:** Generation/context/roleplay writes on a single explicit executor; native handle observed inside original worker; cleanup dispatched on that same worker. Borrowed/native/custom/default-None controls remain unchanged.
**Status:** Complete

The .28 original native census identifies six retained workers from the three `asyncio.to_thread` sites in store generation settings, context policy and serialized roleplay persistence. The strict test-owner fixture now reports four genuine foreign-handle teardown assertions after 184 passing bodies (105.39s); it does not close those workers. Context policy's original repository is constructed from the same `ChatPersistenceService.db`.

## Stage 2: Captured Finite Ownership
**Goal:** Retire only newly opened file-backed handles on their actual callback worker.
**Success Criteria:** Serialization, typed outcomes, CAS arguments, current-plan checks and roleplay's existing repeated-cancellation drain stay unchanged.
**Tests:** Original callback success/failure, roleplay held cancellation, preexisting worker borrower, memory/custom/default-None plans, real owner A frozen plan executed after live persistence changes to B, context-only construction and rebasing.
**Status:** Complete

- Use existing `run_owned_db_call`, not a new SQLite closure mechanism.
- Capture each generation/context writer and its original persistence database together before awaiting. Unknown/custom sources use `None` and retain original observational behavior, not a refusal.
- Add an optional repr/compare-excluded database capture to the existing frozen roleplay plan. Populate all three original constructors from the same proven original persistence source that supplied the frozen writers; retain it through `replace()` and rebasing. Unknown/custom ownership stays `None`.
- Serialized roleplay executes the unchanged original static callback using the plan's captured database, never current `self.persistence.db`. A valid old-owner plan is not rejected because current persistence changed.
- No changes to sync writers, SQL, locks, cancellation draining, result publication, provider entry or native borrowing.

## Stage 3: Review And Verification
**Goal:** Qualify the finite writer repair and remove the strict fixture's residual native failures.
**Success Criteria:** Native controls, unchanged durable behavior, original FD sentinel, scoped Ruff/format/AST/Bandit, independent review and normal local commits all complete.
**Tests:** New native controls plus original first-send/settings/roleplay interleavings and the frozen expanded cancellation/ownership scope.
**Status:** Complete

No force GC, foreign native close, quiescence, registry mutation, increased thresholds, filtered warnings, broad sweep, push or merge. Independent design review approved explicit source capture over callable introspection with the old-owner/custom controls above.

Final controls include all three real plan constructors, materialized system and
greeting writes, original callback failures, held cancellation, frozen A/current B,
memory and preexisting worker borrowers. A custom adapter whose unsupported
metadata property raises reproduced an unnecessary ownership probe (2 RED, 1
positive control in 4.37s); probing is now limited to the proven original source.
Corrected native controls pass: 18 writer cases plus six then-existing test-owner
cases, 24 in 22.28s. The later seventh owner control is included in the frozen
expanded run. Final source review is clear; qualification and commits remain open.

Final split qualification: structural116 passed/777.23s and runtime/native1,116
passed/765.11s, both exit0; inherited syntax warnings3 and1 respectively. All
seventeen changed Python hashes match final static and both frozen reports.
Native teardown errors0; writer module net FD growth0, original session sentinel
14 to23/growth9 versus285. Store changed executable coverage11/12; the defensive
mismatched context-repository owner fallback remains uncovered. Ruff374/374,
runtime Bandit29/29 and tests8/8 (B101 tests only), new0/errors0; compile/AST,
scoped formatting and whitespace clean. No source edits after final freeze or
native/threshold/GC workaround. Final source review is clear. Normal local
source commits and post-commit closeout remain pending.

Source committed as `15219ffdc6a31f493599becb3e965ce9e5689c81` with normal
hooks/no bypass. Its controls borrow unchanged first-send helper functions,
not28's module-local fixture. Seventeen Python hashes and pre/post-commit
static reports unchanged; tracked worktree and BASE-to-HEAD whitespace clean
before tracking closeout. Inherited Git GC warnings untouched. Parent still
open; no global leak-free, parity, push/merge or full-sweep claim.
