# Personal Context F9 Purge Recovery Implementation Plan

> **For agentic workers:** Use the approved inline executing-plans workflow,
> with independent plan and final source/test review. Follow TDD and the
> checkboxes below; preserve the accepted parent plan and qualified dependency.

**Goal:** Reach receive-only Check/Finish recovery through canonical F9 My Profile.

**Architecture:** Inject an app-owned purge launcher into the existing panel.
Load bounded control status independently of the profile snapshot, before early
returns or cached content. A finite app worker composes the qualified original
owners, executes the original coordinator, and publishes only to its original
mounted visit with unchanged source and peer observations.

**Tech Stack:** Existing Textual, asyncio/executor settlement, SQLite owner APIs,
sealed receipt custody and authenticated ServerSync transport; no dependency.

**Spec:** `Docs/superpowers/specs/2026-08-28-unified-personal-context-profile-design.md`.
Parent: `Docs/superpowers/plans/2026-09-26-personal-context-purge-recovery.md`, Stage3.
Task: TASK-33000.39. Dependency TASK-33000.38 Done/all five criteria.
BASE: `34284d056231f6372b3b636502992b6529daa27d`, clean tree read back.
ADR required: no. Existing `backlog/decisions/190-personal-context-purge-receipt-custody.md`
already governs explicit Settings recovery and its authority/cancellation limits;
this adds presentation and direct orchestration, not a new store or capability.

## Global Constraints

- Canonical `UI/Screens/settings_screen.py` only; no deprecated Settings additions.
- Startup and status never perform HTTP or ordinary Sync/profile bootstrap.
- Pending/terminal recovery never needs deleted content/integrity keys.
- Pre-journal Removed/missing integrity is attention-required, no ACK/new key.
- No delete-everywhere initiation, polling or ongoing Sync-v1 enablement.
- No native-custody adoption: configured constructors are not erasure proof.
- No SQL/exclusive lifecycle guard across HTTP; original owners remain authority.
- All HTTP, keyring and control SQL work runs off the UI thread where synchronous.
- Preserve token/component governance and incumbent terminal-native design; no CSS
  redesign, new visual literals or factual-copy changes outside recovery.
- Targeted tests only, original FD/native/90s guards; no GC or foreign handle close.

## Review Focus

- A Locked/Removed/error snapshot must not hide genuine pending Finish recovery.
- A stale Ready snapshot must not reveal old records or Start Fresh/link actions
  while pending, terminal or unverifiable control proof suppresses admission.
- A selected server/account change while native composition or HTTP is held must
  withhold stale result publication and later transport through original checks.
- Unmount/remount and repeated cancellation must settle native work, retain any
  committed fence, and not clear a successor's busy/visit identity.
- Duplicate clicks must not cancel an admitted destructive attempt; one app-owned
  action stays claimed until its actual coroutine/native work settles.

## File Ownership and Interfaces

- Create `Personal_Context/purge_settings.py`: frozen `PurgeSettingsControls`
  with bounded `PersonalContextPurgeResult` and optional `check`/`finish` action;
  `settle_purge_settings_call(operation)` copies context, shields finite executor
  work through repeated cancellation, consumes its settled outcome then raises.
- Modify `Personal_Context/purge_bootstrap.py`: retain the exact already-captured
  authenticated peer in the constructed coordinator. It is an intent-owned veto,
  not a credential in the presentation DTO or authority derived from a UI value.
- Modify `Personal_Context/purge_service.py`: synchronous
  `check_local_integrity() -> PersonalContextPurgeResult` reuses original discovery,
  peer/live-link and `_integrity_adapter` admission; no HTTP/key creation. Pending
  and terminal status return before integrity loads, exactly as existing recovery.
  Factory-composed actions retain that original peer through discovery/preflight,
  every transport call, cleanup and publication; never recapture a replacement as
  the action's authority. Async middle peer checks use the existing finite local
  executor, followed by a pure original-source/runtime/client observation veto.
- Modify `Sync_Interop/server_sync_service.py`: purge-only pull/committed ACK
  accept the coordinator's original peer veto, settle synchronous authentication,
  link SQL and proof checks off-loop through repeated cancellation, and recheck
  original sources/runtime/client observations after every new await. Keep HTTP
  on the existing client's owning event loop; never use thread-local asyncio.run.
- Modify `app.py`: `get_personal_context_purge_controls() -> PurgeSettingsControls`;
  `launch_personal_context_purge(panel, action)` for `status`/`check`/`finish`;
  async `_run_personal_context_purge_check(panel, action, intent)` with captured
  panel/visit, original app sources and runtime selection. Synchronous composition,
  preflight and final peer revalidation use the finite helper. The existing
  coordinator owns cleanup/ACK and checks authenticated peer after its awaits.
- Modify `UI/Screens/settings_screen.py`: inject this bound launcher at the existing
  canonical panel construction, alongside existing profile/link launchers.
- Modify `Widgets/Settings_Widgets/personal_context_panel.py`: independent controls,
  busy flag and original visit identity; `apply_purge_controls` and
  `apply_purge_result` bounded callbacks; cancel only its own workers on unmount.
- Create `Tests/UI/test_personal_context_purge_settings.py`: genuine-owner mounted
  controls/actions with original app factory/coordinator/HTTP transport and exact
  current-creator native retirement. Reuse dependency fixtures without changing them.
- Create `Tests/Personal_Context/test_purge_settings_peer.py`: retain factory peer
  during held discovery/pre-action/final publication credential replacement;
  assert cold credential/link SQL checks run off-loop throughout Check/Finish.
- Repair `Tests/UI/test_settings_personal_context.py` projection fixtures only:
  exact BASE already fails five selected named-state/error/removal cases because
  synthetic cached services cannot bypass original installation admission. Mount
  explicitly injected original panels for these four view tests, following the
  module's existing projection pattern. Do not alter production admission/factory.
- Repair `Tests/Personal_Context/test_purge_service.py` ACK race observation:
  record the original held HTTP response, not a successful wrapper return that
  the strengthened transport correctly refuses after source replacement.
- Track this plan/task and parent checkpoint; leave unrelated design metadata alone.

## Stage 1: Pin Controls and Worker Admission
**Goal**: Review the complete contract and qualify feature-absence RED.
**Success Criteria**: Tests fail at missing controls/APIs, not fixture mistakes or
swallowed setup errors. Existing real factory/coordinator positives stay intact.
**Tests**: Mounted Locked/Removed/Ready/error pending controls and real local
integrity preflight with missing-key/terminal/no-journal controls.
**Status**: Complete

- [x] Independent whole-plan review before source/test implementation.
- [x] Add intended API/actual-button RED cases using original installation,
      canonical/draft/state/custody owners; all setup finishes outside caught paths.
- [x] Observe original admitted setup and selected protocol calls. Privacy-negative
      results require the intended refusal, not merely zero HTTP.

## Stage 2: Implement Finite Recovery and Presentation
**Goal**: Wire the two explicit commands without activating ordinary content.
**Success Criteria**: Actual button/worker flow uses original control owners;
pending/terminal survive old-key loss and no stale completion reaches another visit.
**Tests**: Original barrier pull/cleanup/ACK, keyless Finish, source/peer races and
cancelled native/HTTP work with preserved journal/fence and unrelated Notes keys.
**Status**: Complete

- [x] Add bounded controls/finite executor helper and local integrity preflight.
      Validate action/status combinations; no unauthenticated UI value is authority.
- [x] Status discovers authentic committed journal first. Pending yields Finish
      and terminal no action, without peer/custodian/content construction. Only
      verified no-journal state may attempt exact current link/integrity preflight.
      Unlinked/unauthenticated no-journal installation offers no Check; unavailable
      proof or missing integrity offers bounded attention and no key substitution.
- [x] Capture original visit/app graph/runtime observation before the first await;
      recheck after finite setup, before action and final publication. Original
      service peer checks authenticate account/token, not just server ID. Final
      peer revalidation is off-loop; pure source/runtime/visit veto follows its await.
      The worker owns the exact factory-retained peer/account/client observation,
      never a fresh post-discovery substitute. Preserve terminal status as local
      and peer-independent. Original credential-store/client-cache identities and
      generation observations are vetoes only, not new authenticated authority.
- [x] Reject duplicate action admission rather than use exclusive cancellation.
      Unmount cancels its exact workers; native settlement cannot undo a committed
      fence. Finally clears only its own app intent and current panel state.
- [x] Render compact labelled controls before profile early returns. Pending,
      acknowledged or unverifiable proof suppresses stale content and conflicting
      mutations. Check result copy is not a permission to unlock/recreate content.
- [x] Add genuine-owner actual-button tests for exact GET pull/POST ACK, no HTTP
      on status/terminal, missing pre-journal integrity, foreign peer/source clones,
      server switch-back/replaced account, unmount/remount and repeated cancellation.
- [x] Retain creator-local native retirement, secret-free error copy and original
      unrelated Notes/Chat/dataset state. Snapshot verification at wide/narrow sizes
      is one batched pass and at most one repair/confirmation pass.

## Stage 3: Review, Qualify and Commit
**Goal**: Qualify the shipped local F9 path, not platform/actual-peer rollout.
**Success Criteria**: Independent narrow reviews; frozen targeted reports with
current custody, no new touched static/security findings and normal scoped commits.
**Tests**: New mounted module, existing Settings/first-link/app composition and
affected coordinator controls; no full-suite sweep.
**Status**: Complete

- [x] Independent final runtime/test review; verify findings then one focused
      RED/GREEN repair pass and narrow re-review, preserving failed reports.
- [x] Format changed ranges/new files; compile/AST and BASE-relative Ruff/Bandit
      (test assertion-only B101 exclusion), whitespace; fix new findings.
- [x] Freeze exact inputs, run named targeted groups with original plugins/90s
      timeout and task-owned basetemps; report terminal counts/warnings honestly.
- [x] Reconcile current input hashes and passing-only changed executable coverage,
      with explicit uncovered lines and inherited findings. No broad erasure claims.
- [x] Commit source/plan/task scope normally, verify post-commit custody, then
      tracking-only child/parent closeout; keep historical accepted plans/ignored ledger.

Suggested targeted setup (project venv first):

```bash
source /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/activate
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH="$PWD:$PWD/packages/tldw_profile_core/src:/private/tmp" \
python -m pytest -o addopts='' -p pytest_asyncio.plugin -p pytest_timeout \
  -p hypothesis.extra.pytestplugin -p chatbook_agent_baseline_profile \
  --timeout=90 --basetemp=/private/tmp/chatbook39-red-tmp -q \
  Tests/UI/test_personal_context_purge_settings.py
```

## Remaining Gates

Actual authenticated peer/restart/interleaving canaries, concrete native custody
and deletion proof, old-process stop/upgrade and honest rollout remain mandatory.
Parent Stages2/3 remain In Progress and4 Not Started until those broader gates
are met. TASK-33000.31 direct Console remains unsupported/To Do; ongoing Syncv0.
No push/PR/merge, global leak/fullsuite/native erasure or complete parity claim.

Read-only next-gate preparation: the recorded server reference remains clean.
Its existing authority harness substitutes activation and production HTTP helper
substitutes authentication, so neither alone qualifies actual-peer evidence.
Reuse the isolated AuthNZ/database fixture and real signed purge/relay/pull/ACK
owners for that later gate; do not fabricate home metadata or edit server files.

## Verified Plan Repair

Whole-plan reviewer Anscombe: NotApproved, P1 original peer discarded and P2
middle synchronous credential/link reads. Both verified against the factory,
coordinator and purge transport. Ruling: expand only purge factory/transport scope
to retain the already-authenticated observation and offload those synchronous
checks; this directly enforces ADR190's original action/UI responsiveness contract.
Cost if wrong: additional awaits can expose races, so every added await receives
pure source/runtime/client veto and held replacement/cancellation tests. No new
schema, adoption authority, ordinary Sync work or separate event loop is added.

Anscombe narrow amended-plan re-review Approved; closed. Stage1 RED evidence:
peer/thread3 failures plus original-peer continuity1; launcher/helper3; category,
cached shortcuts and unsupported snapshot each1. Peer GREEN4/36.02s, initial
mounted GREEN5/43.36s; edge16/17 excluded incorrect fixture (reason_code missing),
corrected early-return/unsupported-runtime GREEN2/18.75s. No final qualification.

Ruling: repair the inherited projection test fixtures after exact
BASE comparison (five failures/three passes vs candidate six failures/two passes).
Their synthetic cached stubs never constituted installation proof; explicit panel
injection tests the intended views without weakening admission. Cost if wrong:
these projection cases no longer imply app-factory/navigation qualification;
the new original-owner canonical-renderer/button tests provide that narrow path.

Execution candidate: new mounted UI/peer32 passed253.78s, no warnings/skips;
selected inherited projection8 passed8.81s. Typed credential refusal, status
reload/worker retirement, final integrity loss and first-peer credential stamp
each have retained RED/GREEN evidence. Cleanup cancellation commits keys_removed,
then keyless Finish completes without old-key recreation; unrelated Notes remain.
Wide/narrow Textual renders are readable and contained after one confirmation;
no further screenshot pass is selected for frozen qualification. Compile/AST,
changed-range/new-file format and BASE-relative Ruff/Bandit introduce no findings.
Pascal independent final source/test review is running. Final custody-qualified
named reports, changed executable coverage and normal commits remain open.

Frozen first UI report retained unqualified:38 passes/1 failure/1 deselected,
265.54s, unchanged inputs. Driver selected direct local-removal rather than the
prior selected Finish-removal view. Exact BASE also fails the direct removal
Ready-not-Removed assertion15.76s. Ruling: extend the same explicit component
injection repair to this fourth view fixture and include both removal cases;
production admission remains unchanged. Cost is projection-only removal evidence,
not full canonical shell authority. New frozen reports use final2, never overwrite
the failed first report. No source or guard relaxation to obtain a green fixture.

Final review Pascal NotApproved: verified five original-observation/retirement
gaps. One focused RED/GREEN repair pass retains factory app-source callback at
all coordinator/transport boundaries; stamps transport observations inside its
native capture and rechecks policy before HTTP; retains internal status peer proof
without exposing it in presentation; retires never-entered worker tasks and
same-visit busy state independently of top-screen publication. Tests hold each
actual interval, including peer generation/cache and mid-saga app replacement,
pre-entry cancellation, covered Settings and same-instance remount. Factory
callbacks remain vetoes, never new authority. Fixture-only successor-load waits
observe actual rendered/state completion, not an old worker-manager snapshot.

Review RED14:13 authentic failures/1 remount positive100.15s. Review GREEN3:
17 passing repairs/fixture controls105.86s, no warnings/skips, after preserving
two failed setup candidates. Textual rejects a synchronous wrapper lambda and
auto-describes a partial with repr(work); use its supported async partial plus
fixed content-free description, never a retained source/credential graph in logs.
Narrow worker3 passes20.11s. All touched static checks still introduce zero
findings; ten AST/compile/range-format paths clean. Pascal narrow re-review now
pending; frozen final2 named groups begin on this unchanged source/test candidate.

Pascal narrow re-review Approved/no actionable findings and closed. Final2 UI54,
app47 and admission81 passed; app/admission have an unused DTO coverage-selector
warning, retained unqualified. Coordinator90 passed/3 failed979.64s: only its ACK
source-race cases expected the successful wrapper return now refused inside the
strengthened transport. Move positive observation to the actual HTTP response
after source mutation, retaining attention, exact one HTTP and keys_removed.
No runtime correction or guard relaxation. Meitner narrow test-only review is
Approved/no actionable findings. All five named final3 groups now run on freshly
frozen current common inputs plus two supplemental driver/reconciler hashes, not
a stale hash exception. App/admission omit only DTO coverage neither imports;
warnings are not filtered. Eleven Python paths receive BASE-relative static
checks. Original final2 failure and warning reports remain, and no further
visual pass is performed.

Final3 qualification:419 unique targeted cases pass in five terminal reports,
UI54/343.62s, app47/211.31s, admission81/92.98s, coordinator93/872.13s,
transport144/16.38s. No failures/errors/skips/warnings; UI deliberately deselects
the already-inspected visual case. Every report reconciles before==after==current
161 common plus2 supplemental driver/reconciler hashes. Artifact:
`/private/tmp/chatbook39-evidence-qualified-final.json`.
Passing-only changed executable coverage340/366=92.9%, not repository coverage.
Uncovered: server_sync_service1255; app12012,12071,12074,12080,12092,12094,12099,
12169,12179,12191,12275,12283,12294,12306,12317,12320,12351,12352;
settings_screen30955 (existing positive shortcut action invocation);
personal_context_panel219,237,238,239,806,1304. Eleven-path static introduces
zero findings: Ruff622/627, runtimeBandit34/34, test nonassert0/0; all touched
AST/compile/new-file/range-format and whitespace checks pass. Source commit and
postcommit custody/tracking closeout remain; parent gates stay open.

Source closeout: normal thirteen-file commit
`bad18cbc5744bc05642954df5205b13959493ddc` verified. All163 current qualification
inputs still match every passing report; all11 Python hashes match the static
record, and BASE-to-HEAD whitespace is clean. Official child readback Done/all5;
parent remains In Progress with only criterion7 checked. This tracking-only
child/parent plan/task update contains no runtime or test changes and is carried
by a normal metadata closeout commit. No owned test/static sessions or reviewers
remain active; no manual Git housekeeping, hooks bypass, push, PR or merge.
