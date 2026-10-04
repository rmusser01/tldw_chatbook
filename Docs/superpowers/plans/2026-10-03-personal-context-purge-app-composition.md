# Personal Context App Recovery Composition

> **For agentic workers:** Use the accepted inline execution workflow for this
> tightly coupled unit, with independent plan/runtime/test reviews. No runtime
> edits until TASK-33000.37 qualification and source/tracking commits settle.

**Goal:** Open local recovery before ordinary app admission and compose the
receive-only coordinator without ordinary profile or Sync bootstrap.

**Architecture:** Open the existing installation registry before app Sync
services capture their shared state owner. Reuse that exact state object in the
existing parity bundle. Local discovery is independent of server selection;
an explicit action later composes keyless canonical/draft owners around the
same authenticated control proof. No private custody rebinding or late state
replacement.

**Tech Stack:** Existing Python 3.12, SQLite owner APIs, Textual app composition,
independent receipt custody and current purge coordinator. No dependency/schema.

Task: TASK-33000.38. Parent: TASK-33000. Dependency: TASK-33000.37.
Runtime BASE: `0f5651d629de646dd5063c84b9fc1444389e82b6`, the qualified
TASK-33000.37 tracking closeout. Source commit:
`4b0cb6c112089f1abe3c1e9fb22c466ed66be716`. Dependency Done/all five criteria
checked and clean tracked BASE read back before writing the first test.
ADR required: no; direct accepted parent Stage 3 and ADR-190 implementation.
Spec: `Docs/superpowers/specs/2026-08-28-unified-personal-context-profile-design.md`.
Parent plan: `Docs/superpowers/plans/2026-09-26-personal-context-purge-recovery.md`.

## Scope and Evidence

Read-only current wiring: `TldwCli._wire_server_parity_state_repositories` calls
`build_server_parity_state_repositories`, whose Sync owner has no receipt
protector. The later server service and local runtime capture this same object.
`open_purge_registry` independently constructs another same-path state owner.
TASK-33000.37 correctly requires exact object/custody identity, not path equality.
Do not attach a new protector to a live ordinary owner or swap an already-captured
runtime to work around this mismatch.

Existing comparable patterns: the parity bundle's injected notification owner;
the reviewed first-link app handler in `Tests/UI/test_personal_context_link_app_flow.py`;
and local-only fenced bootstrap in `Tests/Personal_Context/test_purge_bootstrap.py`.
Keep original unrelated notification/event/Notes/Chat behavior and fallback.
An in-memory parity fallback is never Personal Context recovery authority.

No F9 widgets, notification completion worker, new polling or native-store
adoption in this unit. The accepted panel IDs and next action/visit guards stay
in a subsequent unit. Unknown/native/legacy custody remains fail-closed; a
SecureKeyring double or original volatile fixture is not native qualification.

## File Ownership

- Create `tldw_chatbook/Personal_Context/purge_bootstrap.py`: installation-only
  discovery and control composition using existing genuine owners. No SQL here.
- Modify `tldw_chatbook/runtime_policy/server_parity_state.py`: optional original
  Sync owner injection, validated as durable and at the exact expected path.
  Preserve default lazy construction and unrelated event/notification owners.
- Modify `tldw_chatbook/app.py`: existing-only registry opening before parity
  services capture state; retain bounded local status and the captured registry;
  a small factory separate from `_load_personal_context_sync_runtime`.
- Create `Tests/UI/test_personal_context_purge_app_flow.py`: actual app methods
  with real temporary registry/canonical/draft owners and original transport.
- Create `Tests/UI/personal_context_purge_startup_support.py`: narrow complete
  unmounted startup harness retaining exact test-created native handles and
  original creator-thread retirement, with no global shutdown or GC evidence.
- Modify `Tests/RuntimePolicy/test_server_parity_state.py`: original owner reuse,
  wrong path/memory rejection and unchanged default bundle behavior.
- Correct the existing first-link app test's synthetic v7 fixture by removing
  the later canonical custody table; preserve production migration and assertions.
- Modify the existing lifecycle/SyncState discovery owner boundary only to add
  opt-in installation-only foreign-path refusal after whole-index authentication.
  Default path-scoped callers retain their existing behavior.
- Track this plan and task; update the parent checkpoint without completing it.

## Contracts

### Startup

Before constructing `ServerSyncService` and `LocalFirstSyncService`, try to open
the existing fixed registry at `get_user_data_dir()` and
`get_personal_context_db_path()`. Reuse existing `open_purge_registry` path and
custody validation; do not provision, migrate/repair control discovery, create
receipt material or open canonical/draft SQL. Keep imports lazy to avoid the
existing `purge_registry -> server_parity_state` constant import cycle.

Under original lifecycle admission, authenticate all installation-path entries
with independent existing receipt material. Pending/terminal status cannot be
hidden by active server or a caller-selected replacement profile ID. Any
ambiguous, foreign, corrupt, unavailable or partially verified control state
gives a bounded attention status and no ordinary Personal Context admission.
Local discovery does not resolve credentials or require an authenticated server.
Original per-operation admission remains authoritative; the app status is not a
substitute fence or permission capability.
The ordinary app getter must additionally recheck installation discovery/source
veto before cached returns and under its existing bootstrap lock. A discovery
refusal or committed journal returns a content-free locked facade even for an
explicit retry. Verified no-journal discovery does not bypass ordinary admission.

If verified opening succeeds, pass its original state object into the parity
bundle before any Sync services are constructed. Cache registry/lifecycle/
protector identities together, not merely the path. If opening fails, preserve
unrelated parity behavior, but never pass its ordinary or memory fallback into
the purge coordinator. Do not log exception text, receipt bytes, key references
or profile content in the new status path.

### Explicit Composition

The factory uses the captured app registry, server service and local runtime.
Require their current shared original state object, lifecycle and protector;
same-path clones and source replacements refuse. Work runs on a finite worker
when later used from the mounted UI; this unit's tests call the same app method.

First discover authenticated committed installation entries. Pending recovery
uses the original receipt binding, never current mutable-link reconstruction.
An explicit peer must match the original authenticated home/account before
network cleanup/ACK. A mismatched current server gives attention, not a new
decision. Terminal status is local-only and must be returned before content or
link protector construction, credentials or HTTP; it does not require a full
coordinator just to report an already authenticated acknowledged fence.

Only when no committed entry exists may the factory derive the binding from the
exact current live link. Use the original link fields, owner path and recorded
linked generation; authenticate independently sealed link-custody history under
original lifecycle admission. Do not choose a target using unauthenticated
caller fields, a content manifest from ordinary bootstrap, a synthetic receipt
or guessed generation. Full current peer/credentials remain outside SQL. The
coordinator still independently authenticates original state and integrity
material at its admission boundary; the factory's binding is not authority.

Compose canonical through `PersonalContextRepository.for_server_purge` and
`PersonalContextService`, and drafts through
`InterviewDraftRepository.for_server_purge` with actual original custody
collaborators. Both share one `PurgeJournalVerifier` created from the captured
registry lifecycle/protector. Never call `get_personal_context_service`,
`bootstrap_personal_context_service`, `_load_personal_context_sync_runtime`,
`sync_once`, first-link recovery, dispatcher building or profile/key creation.
Constructing a configured custodian is not authority to adopt legacy/native
keys. Genuine existing unsupported custody stays attention-required/no ACK.
If an original content custodian cannot be composed for unfinished cleanup,
return bounded attention and retain the original fence rather than substitute
volatile custody, receipt custody, a fresh key or an unrelated cached owner.

Recheck captured app registry/state/server/runtime/selected-peer revision after
local composition before handing the service to its action. Do not retain an
exclusive lifecycle guard or SQLite transaction across any later HTTP. The
existing coordinator owns receive/resume/cancellation/terminal publication.

## Stage 1: Establish the Composition Contract
**Goal**: Review the whole plan and reproduce absent app wiring with genuine
owners, after TASK-33000.37 has an immutable qualified closeout.
**Success Criteria**: Feature-absence RED is separate from environment/setup
failures; original registry and ordinary bundle positives already work.
**Tests**: New app module plus owner-injection controls in the existing parity
module. Preserve original fixture/FD/native/90-second guards.
**Status**: Complete

- [x] Whole-plan review before runtime changes.
- [x] Read back exact dependency tracking SHA and record clean scoped BASE.
- [x] Reuse real original registry/cleanup fixtures; no protocol shim that
      bypasses lifecycle, key custody or actual owner checks.
- [x] Add missing app API tests for startup pending/terminal/unavailable states,
      shared original state reuse and explicit control-only composition.
- [x] Run RED with project venv, explicit existing plugins, fresh task-owned
      basetemp and original timeout. Require intended missing API/order failures,
      not import cycles, wrong fixture setup, swallowed exceptions or timing.

Mill whole-plan read-only review Approved, no actionable defects, before any
TASK-33000.38 runtime/test changes. Reviewer closed. Dependency qualification
and immutable BASE readback are complete: TASK-33000.37 Done/all five criteria,
source/tracking commits above, and post-closeout custody equal to the qualified
precommit reports. Qualified startup RED: 7 failures/6 passes in 7.93s;
factory API RED: 10 failures/3 deselected in 84.52s; explicit Check API RED:
3 failures/13 deselected in 22.29s. Earlier fixture-close errors are preserved
and excluded. Candidate app/parity: 26 passed in 149.77s before formatting and
the independent review repairs; it is not final qualification.

## Stage 2: Wire Existing Control Owners
**Goal**: Authenticate local recovery before ordinary admission and give an
explicit caller the correctly bound coordinator without ordinary bootstrap.
**Success Criteria**: Exact shared object graph; offline pending/terminal
recovery; no content/key/bootstrap/network work during startup.
**Tests**: Restart, binding selection, source currentness and prohibited calls.
**Status**: Complete

- [x] Add optional original Sync owner to the existing parity builder. Reject
      memory, foreign path and non-owner inputs before reuse; do not replace
      default lazy construction or weaken trusted-directory checks.
- [x] Add existing-only installation discovery helper and bounded status.
      Test real acknowledged/pending/corrupt/missing-receipt cases before any
      fake server context or prohibited content owner is resolved.
- [x] Wire registry/state reuse before the app composes Sync services. Observe
      their actual captured objects, not merely source strings or path equality.
- [x] Add the separate app composition method using original receipt binding
      or exact live link/history only. Require foreign selection/no-journal
      Removed/unknown-native routes to withhold ACK and preserve data.
- [x] Add original-owner pending/keys-removed restart positives; terminal uses
      only local independent control proof with all content/key constructors
      and credentials forbidden. All factory setup mutations complete outside
      caught boundaries; zero network alone is not proof.
- [x] Add same-path registry/state/server/runtime replacement controls and
      exact post-composition peer-revision changes; no coordinator reaches HTTP.
- [x] Verify all native local callbacks settle on creator thread. Do not use GC,
      foreign handle closure, changed timeout or disabled sentinel as evidence.

## Stage 3: Qualify and Commit
**Goal**: Review and qualify app composition, not UI or native rollout.
**Success Criteria**: Passing targeted reports on frozen source/test/config
inputs; no new BASE-relative static/security findings; normal local commits.
**Tests**: New app module; existing parity, fenced bootstrap/registry and relevant
first-link app tests. Add targeted coordinator controls only if its contract is
affected. No full repository sweep without explicit opt-in.
**Status**: Complete

- [x] Independent runtime and focused test reviews; verify findings before one
      repair pass and narrow re-review, preserving earlier failed evidence.
      First runtime review requires foreign-path refusal and final callback/source
      revalidation. Test review requires actual constructor ordering, fresh
      keyless restart, genuine fallback/authentication and unsupported-native
      refusal. Repair RED: 6 expected failures in 36.29s. First repair candidate:
      7 passes/1 failure in 63.12s, exposing unavailable server AttributeError.
      Missing-source RED: 2 expected failures in 20.93s after an interrupted
      report was excluded. Repaired callback/source cases: 6 passed; two restart
      fixture errors from correctly fenced mutable-link rewrites are excluded
      and repaired to absent-link controls. None of these are final qualification.

Runtime and focused test reviews are now Approved, including final narrow
cache/credential-fixture deltas; both reviewers closed. Complete actual unmounted
constructor controls passed 2/19.37s with exact native retirement. Keyless restart
and genuine missing-integrity controls passed 3/56.49s. Installation-wide ordinary
getter veto RED 3/25.02s became GREEN 3/23.78s. The admission candidate's 77 passes
and 4 failures are excluded from final qualification: one cache-contract regression
was reproduced independently (RED 1/5.03s, GREEN 1/4.23s); three synthetic-v7 fixture
failures left schema10 custody in a purported v7 database. Only the fixture was
corrected. Final repaired migration, cache and credential-denial controls passed
8/54.43s. Final frozen qualification below remains pending.
- [x] Run targeted pytest with exact named groups and before/after input hashes.
      Suggested core command after adding tests:

```bash
source /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/activate
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH="$PWD:$PWD/packages/tldw_profile_core/src:/private/tmp" \
python -m pytest -o addopts='' -p pytest_asyncio.plugin -p pytest_timeout \
  -p hypothesis.extra.pytestplugin -p chatbook_agent_baseline_profile \
  --basetemp=/private/tmp/chatbook38-targeted-tmp --timeout=90 -q \
  Tests/UI/test_personal_context_purge_app_flow.py \
  Tests/RuntimePolicy/test_server_parity_state.py \
  Tests/Personal_Context/test_purge_bootstrap.py \
  Tests/Personal_Context/test_purge_registry.py \
  Tests/UI/test_personal_context_link_app_flow.py
```

- [x] Compare touched-scope Ruff/Bandit against immutable BASE, B101 exclusion
      only test assertions; compile/AST, touched-range format, whitespace and
      passing-only changed executable coverage. Report inherited and uncovered
      findings/ranges rather than whole-module/repository guarantees.

Final selected qualification is four runs, not one invocation: app 47/290.22s,
admission 81/102.83s, proof 81/55.69s, state 133/614.47s; 342 unique cases, zero
failures/errors/skips and no pytest/coverage warnings. All 71 named inputs match
before/after/current in `/private/tmp/chatbook38-evidence-final.json`.
Reports and logs use `/private/tmp/chatbook38-{app,admission,proof,state}-final`.
Only those passing reports contribute to changed executable coverage: 156/173
(90.2%), not whole-module coverage. Uncovered lines at the qualifying source:

- `purge_bootstrap.py`: 45, 55, 62, 74, 129, 141, 175, 177, 194, 195, 202, 214.
- `lifecycle.py`: 319.
- `app.py`: 11938, 13627, 13630, 13631.

Static `/private/tmp/chatbook38-static-final.json`: nine files compile/parse and
changed-range/new-file format clean; Ruff489/497 inherited, runtime Bandit32/32,
tests0/0 with assertion-only B101 exclusion; new0/errors0. BASE-relative whitespace
clean. No hashed source/test/config/driver edits after the final freeze.
Normal source commit `d8d06e712aca9f8be55229f04fe552b8f3e84805` contains the
13 explicitly staged source/test/plan/task files. Post-source input manifest is
byte-identical to precommit and qualifying evidence; static post-source report
equals final/precommit, and BASE-to-HEAD whitespace is clean. No runtime/test
edits in the tracking-only closeout. Child Done/all five criteria and parent
In Progress/open-gate readbacks accompany it; exact tracking SHA is recorded in
the ignored execution ledger after commit. Inherited shared Git gc/unreachable
object warnings were left untouched; no housekeeping or hook bypass.
- [x] Normal source commit with task/plan evidence, followed by tracking-only
      task completion and parent-open readbacks. Keep accepted historical plan.
- [x] Record exact source/tracking SHAs and post-commit input custody; no push,
      PR, merge, GC or deletion of foreign plans/worktrees.

## Remaining Gates

Canonical F9 Check/Finish actions, worker visit/server/principal identities and
stale-completion suppression; actual server HTTP/restart/interleaving canaries;
concrete native key-store custody and deletion confirmation; stop/upgrade old
uncooperating processes and honest rollout docs remain required. Parent Stages
2/3 stay In Progress and 4 Not Started. Ordinary ongoing Sync remains v0;
TASK-33000.31 direct Console path remains unsupported/To Do. This unit is not a
production native-store or complete multi-device parity claim.
