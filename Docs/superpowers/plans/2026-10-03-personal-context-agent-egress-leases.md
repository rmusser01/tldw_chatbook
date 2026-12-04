# Agent Personal Context Egress Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline, with TDD and
> one independent scoped code review. Steps below use tracked checkboxes.

**Goal:** Actual AgentService root/retry/child attempts honor the captured
canonical purge identity through provider settlement, including resumed children.
**Architecture:** Reuse genuine `PersonalContextRepository.dispatch_sync` at the
one actual `_make_call_model` provider boundary. Pure config/retained transcript
models carry immutable references under TYPE_CHECKING only. The production
Console controller already captures the raw profile service: inject its genuine
repository through the bridge, separately from pure snapshots/previews.
The agent adapter must settle its actual source and registered physical provider
work before its synchronous call returns. Reuse the gateway's existing
`register_provider_work` hook; it carries cleanup ownership, not purge authority.
**Tech Stack:** Existing dataclasses, contextlib, SQLite, portalocker and pytest.
**Tracking:** TASK-33000.25, parent TASK-33000; BASE `2df297476d636dae3c18502c56d6090a2b1fc4da`.
**ADR required:** No new ADR; direct accepted Stage3/ADR-190 captured identity
contract. No new store/schema/dependency/authority callback or bypass flag.

## Stage 25.1: Prove Actual Root and Retained-Child Gaps
**Goal:** Real canonical owners expose missing actual-call admission/provenance.
**Success Criteria:** Intentional missing fields/admission RED, not fake authority.
**Tests:** `Tests/Agents/test_personal_context_purge_dispatch.py` and
`Tests/Chat/test_personal_context_purge_dispatch.py`.
**Status:** Complete

- [x] Read actual `_make_call_model`, loop retry, spawn, finish/retention/resume,
  Console first-request planning/controller composition and existing tests.
- [x] Review this direct accepted-plan extension independently before runtime edits.
- [x] Use a genuine disposable canonical repository and authorized snapshot;
  capture its immutable reference, commit a real barrier, and require zero calls.
  Cover missing/untyped/foreign/stale refs and unavailable genuine owner.
- [x] Hold actual call/owned response close; require exclusive purge refusal until
  settlement. Track canonical/control connections closed at the actual callback.
- [x] Drive actual loop retry after provider failure, and real spawn/resume paths;
  retain original transcript identity even if the next supervisor has no context.
- [x] Reproduce adapter timeout/Stop/redirect returning before owned closure:
  genuine canonical lease around the actual adapter, held source finalizer,
  exclusive contender; three RED cases and normal completion control GREEN.

RED qualification: the first unbound test was invalid because the per-case
config redirect stopped real request assembly (`raw_source_selection_changed`).
The existing private `bootstrap_profile` marker fixes test setup, not production.
Corrected actual-call RED includes one successful empty-context control.

## Stage 25.2: Wire Actual Attempts and Original Provenance
**Goal:** Small extensions of existing models/service/fleet/Console owners.
**Success Criteria:** Fresh genuine admission per actual attempt; no rebinding,
SQL/exclusive across network, or shared-to-exclusive upgrade during tool work.
**Tests:** Actual loop, callback, closure, thread, child and Console owner tests.
**Status:** Complete

- [x] `Agents/agent_models.py`: append repr-hidden, keyword-only optional
  `personal_context_dispatch_reference`; keep model runtime imports pure.
- [x] `Chat/console_agent_bridge.py`: copy `snapshot.dispatch_reference` next to
  `serialized_block`; add optional `canonical_repository` to live `run_reply`
  and inject it into the actual AgentService (not preview construction).
- [x] `Chat/console_chat_controller.py`: pass the genuine repository from the
  already captured raw service. Catch only `ProfileLockedError` from `_repo()`
  and pass None for unavailable/locked facades. Do not drop/rebind block or ref;
  empty/no-reference sends remain usable, retained old references refuse.
- [x] `Chat/stream_stall_watchdog.py`: add a small cancellation-settling cleanup
  await primitive (shield one owned cleanup Task, wait through repeated caller
  cancellation, then propagate it). Make source closure unconditional, including
  watchdog-disabled mode. This is transport lifetime, not an authority callback.
- [x] Agent adapter: explicitly own/close the watchdog source on cut/error. Put
  the generation deadline on its async loop; the synchronous worker waits for
  actual coroutine completion, not `concurrent.Future.cancel()` acknowledgement.
  Its existing turn/child lifeline remains alive until the worker returns; reject
  submissions to a non-running loop rather than queueing stranded work.
- [x] Before that rejection, `_ModelCallLifeline.start()` must wait for a bounded
  readiness Event set from a callback on the running driver loop (not merely
  `thread.start()`). Preserve failed-start unwind and operation ownership. Prove
  it with a deterministically held driver start, successful first-call control,
  and stopped-loop zero-submission regression.
- [x] Actual gateway: explicitly close nested llama/generic iterators before the
  outer stream settles. Close the HTTP stream context through the settling
  primitive so a deadline cannot interrupt its response finalizer. Generic worker
  and off-loop response-close registrations must expose Futures completed from
  their physical worker `finally`, not cancellable `to_thread` Tasks.
- [x] A call-local `ConsoleProviderCallSignals` subclass in the existing adapter
  owns registrations via the existing hook, starts recorded closers and drains
  all registered work before call return. Keep usage/capture on the same aggregate;
  do not introduce a new coordinator/store/authority callback or policy bypass.
- [x] Tests: hold timeout/Stop/redirect and natural-end cleanup; repeat cancellation
  while close is held; drive genuine gateway nested HTTP close and generic SDK
  worker/response-close settlement, not only fake outer-generator finalizers.
- [x] `Agents/agent_service.py`: accept that genuine repository; before each
  actual `chat_call`, require a typed reference whenever block or reference is
  present, then hold `canonical.dispatch_sync(reference)` around call, response
  conversion and returned owned `close()` in finally. Empty/unbound previews
  are unchanged; empty actual context with no reference uses nullcontext.
- [x] Copy the reference onto newly spawned child configs. Capture the child's
  config reference in the existing atomic `fleet.finish(..., transcript=...)`.
- [x] `Agents/fleet_coordinator.py`: append repr-hidden immutable reference to
  in-memory RetainedTranscript; forward it through existing finish/retention
  methods, preserving first-writer-wins/caps/copies and no new persistent state.
- [x] On resume, use the retained original reference if present, not a fresh
  parent's reference. A retained reference triggers admission even when the
  fresh parent's `personal_context_block` is empty; new repository cannot adopt
  old captured generation. Context-free retained children may use parent context.
- [x] Update actual nonempty-context provider tests with real disposable owners;
  keep pure preview tests usable and empty-context request bytes unchanged.

## Stage 25.3: Review, Qualify and Commit
**Goal:** Independent review and frozen scoped regression/static evidence.
**Success Criteria:** All unit ACs verified; parent gaps remain honestly open.
**Tests:** Project venv targeted pytest, Ruff/Bandit/compile/AST/range format.
**Status:** Complete

- [x] One independent scoped code review; reproduce and fix genuine findings.
- [x] Run affected agent personal-context, retry, fleet retention/continuation and
  Console composition/preview tests only, no full sweep. Join every owned worker.
- [x] Include affected shared watchdog/gateway cleanup, aggregate usage/capture
  tests and existing real-gateway voice worker-detach/blocking-close regressions
  in qualification. This tests changed hook consumers, not deferred non-agent
  purge integration; no full repository sweep.
- [x] Run baseline-relative Ruff/Bandit (B101 excluded only tests), compile/AST,
  format only new or changed ranges in inherited large files, whitespace checks.
- [x] Record exact tested hashes/evidence, update parent/unit tasks/ledger and
  make normal scoped local source/closeout commits. No push/PR/merge.

Commands use the existing Chatbook venv and PYTHONPATH including
`packages/tldw_profile_core/src`, disabled pytest plugin autoload plus explicit
pytest_asyncio/pytest_timeout, private cache/base-temp paths, and timeout90.
RED/GREEN: `python -m pytest -p pytest_asyncio.plugin -p pytest_timeout -o addopts=''
--timeout=90 -q Tests/Agents/test_personal_context_purge_dispatch.py
Tests/Chat/test_personal_context_purge_dispatch.py` (with that private setup).

Direct non-agent Console async stream/cancellation closure, current policy
freshness, control-only coordinator/ACK/Settings, genuine HTTP peer and concrete
native custody remain required parent gates. Existing uncooperative processes
must stop/upgrade; disposable custody is not native proof. Ongoing Sync staysv0.

Plan review round1 found two valid issues: async adapter cancellation/cut does
not prove cleanup, and unconditional locked-facade lookup breaks context-free
sends. The lifetime steps above and locked-owner mapping address those findings;
round2 reviews the whole revised plan before runtime edits.

Round2 confirms round1 fixes; requires bounded loop-start readiness before the
new non-running rejection, plus shared transport/hook-consumer regressions.
Both are included above; round3 reviews the complete corrected plan.

Round3 approved the complete plan before implementation. Scoped code review
found one P1: concurrent close of a generator executing next() was suppressed
and recorded as settled. Actual adapter/canonical direct+tools RED2(21.16s)
and GREEN2(12.60s) prove raw resource ownership and serialized worker retry
through a held finalizer. Standalone transcript retention erase/rebind RED2
and GREEN2 prove original reference preservation under the existing fleet lock.
Real persisted controller -> bridge -> AgentService -> real generic gateway
composition now reaches the SDK with captured context and live shared admission.
Remaining shared harness failures reproduce against immutable BASE; private
bootstrap setup, genuine HTTPX-shaped fallback responses, migrated hosted
Mistral fixtures, both local metadata probes and navigation-vs-disposal tests
are corrected without weakening production guards. Focused reviewer follow-up
confirms the generator-close P1 is fixed and finds no additional actionable
lifetime or retained-reference issues; the reviewer is closed.

Frozen affected qualification: 772 passed in 553.71s; all thirteen Python
source/test hashes unchanged and identical to final static qualification.
Touched executable-line coverage is 238/264 (90.2%), not whole-repository or
whole-file coverage. Ruff current/baseline 362/365, runtime Bandit 30/30 and
test Bandit 9/9 introduce zero findings; B101 is excluded only for tests.
All thirteen files compile/parse and new/changed formatting ranges are clean;
`git diff --check` is clean. Evidence is under
`/private/tmp/chatbook-agent-egress-qualified{.log,-report.json,-coverage.json}`
and `/private/tmp/chatbook-agent-egress-static-final.json`.

The inherited `patch_tool_impls.py` invalid-escape SyntaxWarning remains.
A descriptor sentinel warning (14 -> 248, growth234) is not suppressed:
read-only attribution of the shared726 scope passes in194.22s, shows growth152
unchanged by finalGC, principally retained disposable run/Workspace DBs in
fleet continuation and Console bridge/usage tests. The unchanged BASE repeats
14 -> 32 growth in three representative tests (3 passed/11.30s), also not
reclaimed by finalGC. Provider voice/watchdog/exchange scopes show zero growth.
TASK-33000.26 owns immediate explicit fixture/finite-worker retirement follow-up;
this checkpoint does not claim that descriptor cleanup or parent parity is done.

Normal source commit: `71056c66dc99aefabf84891a7fd6e683fd02fa08` (exact15files,
including this plan and task). TASK-33000.25 is Done/allfiveACs; the parent stays
In Progress. Tracking closeout changes only this plan, parent plan and two task
records; TASK-33000.26 remains active and is not folded into the source commit.
No push, PR, merge, full-suite or native-custody qualification is claimed.
