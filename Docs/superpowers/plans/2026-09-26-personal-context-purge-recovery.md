# Personal Context Purge Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans for approved inline execution, or superpowers:subagent-driven-development if the requester chooses that method. Track execution using the checkboxes below.

**Goal:** Let a linked Chatbook device consume an authenticated server purge barrier, erase its old local copies, and acknowledge only after restart-safe cleanup.

**Architecture:** A receive-only coordinator validates the raw barrier delivered by the exact authenticated home peer, durably journals the decision, and calls canonical, interview, Sync, and key owners through a shared fenced lifecycle. Recovery uses independently addressed control-only custody and binding-independent local discovery before profile admission. Settings invokes network recovery explicitly; ordinary sync is never used as the transport or enabled by this work.

**Tech Stack:** Python >=3.12, Textual 8.x, Pydantic, SQLite, existing `tldw-profile-core` canonical serialization, existing crypto/key-protector and HTTP client. No new dependency.

**Spec:** [Unified Personal Context design](../specs/2026-08-28-unified-personal-context-profile-design.md), especially Global purge, Encryption and key custody, and failure handling; [ADR-102](../../../backlog/decisions/102-personal-context-profile-authority-sync-and-encryption.md); [accepted ADR-190](../../../backlog/decisions/190-personal-context-purge-receipt-custody.md).

**Server reference:** Local committed `tldw_server2` revision `d47a545c4b`, branch `codex/personal-context-privacy-purge`, at `/Users/macbook-dev/.codex/worktrees/personal-context-privacy-purge/tldw_server2`. Read `Docs/superpowers/specs/2026-09-02-personal-context-ongoing-sync-design.md` and the Sync v2 schema/service/endpoint there. This commit is not pushed; do not claim it is available on server dev.

**Tracking:** TASK-33000. Worktree `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/personal-context-purge`, branch `codex/chatbook-personal-context-purge`, refreshed `origin/dev` base `c4225b5d38896adb99e992efebeaa206090cdcce`.

## Global Constraints

- Planning only until the requester reviews this plan and ADR-190 and authorizes execution.
- Schema 1, adapter 1, domain `personal_context.purge`, `server_trusted_v1`, HMAC-SHA-256, canonical payload limit 16,384 bytes. Do not invent adapter 2.
- Exact barrier body: `{"schema_version": 1, "profile_id": <linked profile>, "purge_generation": <positive integer>}`. Reject booleans/coercible non-integers and additional payload fields.
- Authorize the HTTP peer/account and exact stored link before treating its HMAC as integrity evidence. HMAC is not a user signature or authority grant.
- Generation is monotonic. A higher server generation may jump; never substitute local `generation + 1`. Only the same authenticated journal identity is an idempotent duplicate.
- One canonical mutation service; repositories own SQL and transactions. No direct table mutation in the coordinator, app, or UI.
- Freeze writes, context admission, linking/rebaseline, Start Fresh, staging, and outbound restore before cleanup. Persist fences before destruction and consult them before startup admission.
- Serialize custody activation/deletion across instances and cooperating processes, not just a service instance. Serialize destination fence reads with writes; SQLite `with connection` alone is not an admission transaction.
- Use checked SQLite `synchronous=FULL` for control journal/fence/phase commits before irreversible key deletion. No SQLite transaction spans keyring or network I/O. Guarantees assume the filesystem honors synchronization; coherent snapshot rollback remains out of scope.
- Cleanup includes all canonical content and retained Personal Context Sync artifacts, not merely pending outbox rows. Preserve unrelated profiles/accounts, Notes, Chat, credentials, and shared device wrapping material.
- Include independently encrypted interview drafts and their session keys. A missing ownership proof or failed cleanup keeps recovery pending, never silently excludes that owner.
- Removed/Locked recovery without old keys is supported only after an authenticated journal was durably admitted. Local removal before journal admission can destroy the integrity key; that case is attention-required with no ACK, not an automatic recovery promise.
- ACK only `personal_context.purge`, adapter 1, at the exact delivered barrier cursor. No blob ACKs and no advancement of ordinary transport/restore cursors.
- Ordinary Personal Context push/pull, delete-everywhere initiation, automatic polling, and new background egress remain disabled. Capability/progress documentation must still call ordinary ongoing sync v0.
- No automatic profile recreation, plaintext-key fallback, private-content diagnostics, new global shortcuts, or new UI styling system. Use canonical F9 Settings and existing tokens/components.
- Keep the dirty original checkout and the independent Personal Context memory worktree untouched. Coordinate overlapping service/repository changes before integrating; no merge/rebase of unrelated work during this task.

## ADR Check

ADR required: yes
ADR path: backlog/decisions/190-personal-context-purge-receipt-custody.md
Reason: ADR-102 already governs purge ownership; durable authenticated recovery after deleting all old content keys needs an explicit receipt-custody and retention decision. ADR-190 was accepted by the requester on 2026-09-26, with Stage 1 inline execution authorized.

## Review Focus

1. Correctly signed payload from the wrong account/device/authority or with altered transport identity must not erase data (Stage 1 validation matrix).
2. Crash after any SQLite or key-custody boundary, including missing/corrupt recovery material, must remain fenced and never ACK unfinished cleanup (Stages 2-3 crash matrix).
3. Stale dispatcher/editor/interview/key-activation/agent work released after the cleanup sweep must not resurrect or publish old content, including another connection/process (Stages 2-3 held-worker tests).
4. Activation loss, archived dataset, empty retryable pull page, duplicate delivery, or lost ACK must recover without ordinary sync or inflated cursors (Stages 1, 3-4 transport tests).
5. Profile-only deletion must preserve unrelated data and expose a usable retry action even when Settings reports Removed/Locked (Stages 2-4 isolation/canary/mounted UI tests).

## Baseline and Commands

Read the relevant lessons in `backlog/docs/lessons-testing-evidence.md` and `lessons-backlog-hygiene.md`, plus `design-language.md` and `component-patterns.md`, before execution. Their current guidance was read during planning.

The existing adapter/dispatcher baseline at the recorded dev base is **27 passed, 2 warnings, exit 0**. Output: `/private/tmp/chatbook-purge-plan-baseline.log`. No runtime code was edited to obtain this result.

Run all commands from the isolated worktree. Activate the existing environment first:

```bash
source /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/activate
export PYTHONPATH="$PWD:$PWD/packages/tldw_profile_core/src"
export PYTHONPYCACHEPREFIX=/private/tmp/chatbook-purge-pycache
export PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
```

Each pytest command below explicitly loads asyncio support and clears default addopts. Use a fresh task-owned `--basetemp` under the trusted temporary root if necessary; never clean another task's pytest directory. RED must fail for the intended missing behavior, not an import, fixture, or environment error. Record exit codes and skipped coverage honestly.

---

## Stage 1: Exact Barrier Validation and Control Transport

**Goal:** Preserve and validate the real server wire receipt and expose only narrow purge pull/ACK transport.
**Success Criteria:** Wrong identities cannot reach cleanup; real server barriers retain their envelope ID; ordinary Personal Context domain guards remain intact.
**Tests:** Strict identity/HMAC/version matrix, request serialization, real producer envelope fixture, pagination and context-switch rejection.
**Status:** Complete

**Files:**
- Create: `tldw_chatbook/Personal_Context/purge_models.py` (immutable control values only).
- Modify: `tldw_chatbook/Sync_Interop/personal_context_adapter.py` (validation without mutation).
- Modify: `tldw_chatbook/tldw_api/sync_schemas.py`, `tldw_chatbook/tldw_api/__init__.py`, `tldw_chatbook/tldw_api/client.py` (wire fields/ACK models and endpoint).
- Modify: `tldw_chatbook/Sync_Interop/server_sync_service.py` (private control-only methods).
- Test, create: `Tests/Sync_Interop/test_personal_context_purge_transport.py`.
- Test fixture, create: `Tests/Sync_Interop/fixtures/personal_context_purge_server_d47a545c4b.json` (disposable real-producer capture; not peer interoperability proof).
- Test, modify: `Tests/Sync_Interop/test_personal_context_adapter.py`, `Tests/Sync_Interop/test_server_sync_service.py`.

**Interfaces:**
- `purge_models.py` defines frozen `PersonalContextOwner`: resolved canonical DB path plus `profile_id`, identifying the local installation owner independently of the selected server. Frozen `PersonalContextPurgeBinding` includes that owner, `server_profile_id`, `authority_id`, `dataset_id`, `device_id`, `profile_id`, `integrity_key_id`, `key_record_id` (nonempty strings), `authenticated_principal_id` (`str | None`, preserving existing single-user owner normalization), and `linked_generation` (exact nonnegative int from the authenticated link). Require `owner.profile_id == profile_id`. This is not the counter incremented by local removal. Capture authenticated context independently and reject unproved account changes.
- It defines frozen `PersonalContextPurgeReceipt`: binding plus `envelope_id`, `client_envelope_id`, `server_cursor`, `purge_generation`, `publication_batch_id`, `profile_publication_sequence`, `batch_ordinal`, `batch_size`, `payload_hash`, `barrier_digest`, `ack_idempotency_key`. Only bounded control metadata; no key bytes or record bodies.
- `sync_schemas.py` defines purge-only `PersonalContextPurgeWireEnvelope` and `PersonalContextPurgePullResponse`, validating the raw JSON before coercion. Include the real envelope ID, authority, publication, apply-status, and cursor-alias fields. Ordinary `SyncV2Envelope` and pagination validation remain unchanged.
- Adapter produces `validate_purge_barrier(envelope: PersonalContextPurgeWireEnvelope, *, binding: PersonalContextPurgeBinding) -> PersonalContextPurgeReceipt`, using the existing integrity key. It validates but never applies/destructs; a receipt DTO or digest alone is not deletion authority.
- Client produces async `pull_sync_v2_personal_context_purge(request_data: SyncV2PullRequest) -> PersonalContextPurgePullResponse`; parse raw response directly into the strict purge model, never round-trip through permissive `SyncV2Envelope` first.
- Client produces `acknowledge_sync_v2_device_state(request_data: SyncDeviceAcknowledgmentsRequest) -> SyncDeviceAcknowledgmentsResponse` (async).
- Server service produces `_pull_v2_personal_context_purge(*, binding: PersonalContextPurgeBinding, cursor: str | None = None) -> dict[str, Any]` and `_ack_v2_personal_context_purge(*, receipt: PersonalContextPurgeReceipt, applied_at: str) -> dict[str, Any]` (async). They check immutable authenticated context before and after awaiting HTTP.

- [x] Write `test_real_home_barrier_survives_model_roundtrip`, `test_invalid_barrier_never_calls_owner` (parameterized), `test_purge_pull_is_control_only`, and `test_ack_serializes_exact_adapter_one_cursor`.
  Assert preservation of distinct `envelope_id`/`client_envelope_id`; exact binding; invalid role/source, missing ID/cursor, bad HMAC/key ID, malformed body, mismatched routing profile/generation, unsupported version, stale generation, and switched principal produce no journal/cleanup/ACK calls. Exercise actual HTTP deserialization of boolean/string/float versions and cursors and mismatched aliases, not already-coerced DTOs. Add `test_barrier_with_null_next_cursor_is_delivered`, `test_empty_has_more_with_null_cursor_is_retryable`, and `test_prejournal_local_removal_cannot_ack` (linked generation g, local generation g+1, server purge g+1).
- [x] Run RED: `python -m pytest -o addopts='' -p pytest_asyncio.plugin Tests/Sync_Interop/test_personal_context_purge_transport.py Tests/Sync_Interop/test_personal_context_adapter.py -q`. Expected: new tests fail on missing validator/control methods while existing adapter tests still pass.
- [x] Implement the purge-only wire models with before-validation of raw integer types, aliases, exact payload fields, and bounded control metadata. Validate top-level `authority` and `routing_metadata.personal_context_authority` consistently; require the server's `home_authority` role, source `server-origin` (distinct from the receiving device), complete publication metadata, and applied server response. Authenticate the exact configured home peer/account outside the body. The server verifies its private source/custody attestation before egress; the client must not pretend to recompute it.
- [x] Implement the validator using existing canonicalization/HMAC primitives, exact payload/routing equality, positive delivered cursor, and generation greater than `linked_generation`. `entity_version` is purge generation; `object_revision` is separate (a new barrier head starts at revision 1). Derive digest and stable ACK identity from the complete binding/envelope/cursor/generation. Locked without a journal may use the approved unlock of an existing integrity key; Removed without a journal cannot recover a deleted key and must return attention-required with no ACK. No credential rebootstrap or new-key substitution in this milestone.
- [x] Add ACK request/response schemas matching server `SyncDeviceDomainAckRequest` and `SyncDeviceAcknowledgmentsRequest/Response`. POST `/api/v1/sync/device-acknowledgments`; only one domain entry with `domain="personal_context.purge"`, exact `through_server_sequence`, fixed `applied_at`, `adapter_version=1`, and stable `idempotency_key`; empty blob lists. Validate response dataset/device/domain/cursor before treating it as success.
- [x] Implement hardcoded `domains=["personal_context.purge"]` pull with existing runtime-policy admission and captured exact link. Use purge-only pagination: the server fallback preserves the supplied cursor, so a delivered barrier may have `next_cursor=None`; an empty `has_more=True, next_cursor=None` page is a retryable budget result. The envelope's positive delivered cursor authorizes ACK, not `next_cursor`. Reject invalid cursor types/regressions and bound repeated/no-progress pages; do not call the ordinary envelope-count pagination validator or weaken it. Do not route through `sync_once`, bootstrap, registration, or completion; activation-required alone never authorizes destruction or ordinary cursor advancement.
- [x] Run GREEN: the RED command plus `python -m pytest -o addopts='' -p pytest_asyncio.plugin Tests/Sync_Interop/test_server_sync_service.py -q`. Expected: all selected cases pass; no ordinary Personal Context guard regression.
- [x] Review and commit this stage with TASK-33000 evidence, explicit staging only: `feat(personal-context): validate purge control receipts (TASK-33000)`. Update this stage status and Backlog notes after verification, not beforehand.

### Stage 1 Evidence and Scope Rulings

- Captured a real disposable barrier from server `d47a545c4b` via canonical purge, relay/store pull and API serialization. Top-level `authority=null` is the actual wire form; routing home-authority publication is mandatory, and any populated top-level alias must match. The fixture is not an HTTP peer test.
- Validation is pure. There is no journal, destructive owner call, unlock/removal UI or production ACK caller in Stage 1. Missing integrity material cannot admit a receipt. Attention-required recovery and committed cleanup-before-ACK authorization remain Stage 3 responsibilities.
- Each transport call fetches one page only. Null/unchanged cursors remain retryable; the four-page/no-progress coordinator budget remains in Stage 3. Numeric and current base64url payload/signature cursor syntax is checked without pretending to verify the server-only token signature.
- RED: 117 new failures / 18 existing adapter passes for missing interfaces. Further RED runs proved private-input error echo, malformed cursor acceptance, and timestamp normalization mismatch. Each received a focused GREEN run.
- Combined verification: **298 passed**, exit 0, no pytest warnings; **97%** coverage for `purge_models.py`. Scope: new transport plus existing adapter, dispatcher, server service, Sync client/M1/bootstrap schemas and lazy-import tests. Log: `/private/tmp/chatbook-purge-stage1-final-review.log`. Post-lint timestamp verification: 5 passed, exit 0.
- One existing real-config-provider test reproducibly failed alone under per-test config relocation; the repo's existing `bootstrap_profile` marker now keeps its admitted sandbox source. No production guard or test assertion disabled.
- Bandit on all touched runtime Python files: zero findings/errors, exit 0. New Python files are Ruff-clean; existing touched files retain the same **783** pre-existing findings as BASE. New ranges/files pass formatting; whitespace checks pass. No full sweep, native UI, cross-process cleanup or actual-peer interoperability claimed.
- Independent review found one P2: ACK timestamp normalization. Verified against server `normalize_sync_timestamp`, canonicalized aware timestamps before serialization, added retry/no-HTTP regressions, and passed the focused tests. Final reviewer re-check found no remaining actionable Stage 1 findings. Implementation committed locally as `d26d73add2`; no push or PR.
- Stage 1 is complete. TASK-33000 remains In Progress with full runtime criteria unchecked; Stages 2-4 are unstarted and require further authorization at this checkpoint. Ordinary ongoing sync remains v0.

## Stage 2: Durable Fences and Owner Cleanup

Ordinary custody/runtime publication checkpoint TASK-33000.12 is qualified from BASE `92f1fef0b222de30f2ed1313b7f1506318ac1fb0` (local commit evidence is tracked in the child task). Genuine canonical/fixed-registry admission covers synchronous stage/rebaseline, key loading and cache publication/cleanup; existing-only interrupted recovery checks exact current freeze/commit evidence before staged key access. Canonical key epoch and exact completed markers prevent obsolete links borrowing successors. Failed publication retires only the explicitly owned cache under serialization, and post-await failure preserves a newer publication. Pure secret-store backends and proof-checked purge deletion remain separate; no guard spans network awaits. One independent review/one fix pass, 45 new real-owner cases, 304 selected tests passed in 505.38s with no pytest warnings, followed by 15 passing post-format caller checks with identical ASTs. Final Ruff/Bandit/format comparisons introduce no findings against BASE; inherited diagnostics remain. Full binding/custody inventory and cleanup composition, Stage 3 provider/transport leases and ACK, and Stage 4 parity proof remain outstanding. Old direct custody/provider snapshots require stop/upgrade; memory zeroization, hostile-filesystem, real-keyring, native-Windows, power-loss and full-suite qualification are not claimed. Stage 2 stays In Progress and stages 3-4 stay Not Started.

**Goal:** Persist an authenticated purge decision and erase canonical, interview, retained Sync content and keys under owner-wide admission.
**Success Criteria:** Every interruption remains fenced; exact target generation survives restart; unrelated content remains intact; no old content-decrypting key is retained for recovery.
**Tests:** Transaction rollback/migration, generation jumps, retained-state isolation, missing/tampered receipt key, key-deletion failure and stale owner writes.
**Status:** In Progress

### Local Owner Composition Unit: TASK-33000.21

**BASE:** `7aa713af45577ff3a11a52bcc2a195956d654612`.
**ADR required:** No new ADR; direct accepted ADR-190 implementation through
existing owner/verifier/lifecycle/custody APIs. The planned purge service module
starts with a synchronous local cleanup boundary, not network/ACK composition.

**Stage 21.1: Prove Composition Requirements**
**Goal:** Real temporary canonical/draft/Sync/custody/runtime owners expose the
missing composition and cache-retirement contract.
**Success Criteria:** Intended RED failures precede runtime code/root fixes.
**Tests:** `Tests/Personal_Context/test_purge_owner_composition.py`.
**Status:** Complete (missing-module RED in 8.03s; retained key-cache RED in
17.21s; actual authenticated bound identity fixes the latter).

**Stage 21.2: Execute Existing Owners**
**Goal:** Preflight all custody before erasure; retire explicitly owned caches;
checkpoint owner success and exact key confirmations under lifecycle admission.
**Success Criteria:** Interrupted phases converge without key recreation or
unrelated losses; unknown/native custody remains unproved; terminal recovery
uses control-only proof.
**Tests:** Real-owner phases, failed/lost key checkpoints, native/legacy refusal,
unrelated keys/runtime and SQL-free serialized custody.
**Status:** Complete. Eight initial GREEN in 101.01s; seven controls in 78.47s.
Independent review's draft preflight/no-create and retained/ambiguous-cache gaps
were reproduced with real owners (two RED cases each), then fixed at shared
owner boundaries. Draft/passphrase GREEN: four in 52.34s; cache/terminal GREEN:
three in 44.69s; six further recovery/isolation controls in 99.71s.

**Stage 21.3: Qualify Local Boundary**
**Goal:** One independent review, targeted regression/security/static checks and
normal local scoped commits.
**Success Criteria:** No new touched-scope findings; parent remains incomplete.
**Tests:** Selected owner/inventory/Sync callers, Ruff, Bandit, compile/format.
**Status:** Complete. Source committed locally as `7ce32ce3f6`. One
independent review completed and closed; one fix pass, no second clean-review
claim. Four Python files compile/parse/format; Ruff 3/3, runtime Bandit 5/5 and
test Bandit 4/4 current/BASE (B101 tests only), no new findings/errors. Final
132 targeted passes: 27 composition in 416.24s, 105 draft-owner/custody/ordinary
draft regressions in 571.98s; both exit 0, no pytest warnings. The existing fault
opener double now forwards the already-supported `must_exist` flag; four fault
cases passed in 37.21s with original assertions retained. New cleanup function
coverage is 88%, not repository coverage; no full sweep.

Existing draft owner coverage is 84%. Four qualified source hashes and static
reports remain unchanged after the normal six-file source commit. Normal
tracking closeout committed as `ab48ad4bad`; no push/PR/merge. Shared lifecycle
read-lease task TASK-33000.22 is now in qualification; this does not wire actual
provider sends or prove current-canonical snapshot identity/generation.

Production app/control wiring, dispatch leases, recovery/ACK/Settings and actual
peer evidence remain required. This boundary cannot send ACK or perform Sync;
it is not a production native-route or complete purge/parity claim.

### Historical Inventory Consumption Unit: TASK-33000.20

**BASE:** `1b7979c694`. **ADR required:** No new ADR; implement accepted
ADR-190 through the existing Sync owner and inventory. Preserve exact source
descriptors and all retained bindings; unknown/native stores remain unproved.

**Stage 20.1: Reproduce Missing Coverage**
**Goal:** Show exact-source omission, retained history loss and foreign aliases.
**Success Criteria:** Real-owner failures identify the source-to-inventory gap.
**Tests:** `Tests/Personal_Context/test_purge_inventory.py`.
**Status:** Complete (seven intended failures in 55.69s).

**Stage 20.2: Consume Authenticated History**
**Goal:** Authenticate outside SQL, recheck the source snapshot inside owner
transactions, preserve exact descriptors and close foreign shared aliases.
**Success Criteria:** All historical owner bindings are covered before cleanup;
phase transitions cannot rebind sealed custody.
**Tests:** Inventory, source history and retained/destructive Sync boundaries.
**Status:** Complete (initial seven regressions pass in 49.92s; two additional
canonical RED cases reproduce the common-proof gap in 13.45s, and four
proof/snapshot GREEN cases pass in 33.37s). The existing derived-reference phase
guard already prevents descriptor substitution; corrected validated controls
retain that contract without an unnecessary runtime change.

**Stage 20.3: Qualify Checkpoint**
**Goal:** Focused regressions, one independent review and scoped static/security
checks, followed by normal local commits.
**Success Criteria:** No new touched-scope findings; parent gates remain honest.
**Tests:** Targeted pytest, Ruff, Bandit, format, compile and whitespace.
**Status:** Complete (source `7d7f9bf9b77070d288b95f9dcac90be022d23423`;
four qualified Python hashes/static checks identical before and after commit;
child Done/all four criteria checked).

Final candidate: five owner/source/verifier modules 206 passed in 924.29s;
four Sync/link callers 196 passed in 298.01s. Both exit 0, no pytest warnings,
no full suite. One independent review/one P1 reproduced and fixed in the common
verifier; no second clean review. Four touched Python files compile; Ruff 3/3,
runtime Bandit 4/4 and test Bandit 0/0 current/BASE introduce no findings/errors.
B101 excluded only tests. Inventory/journal/tests format clean; inherited Sync
formatting remains unchanged; whitespace passes. Artifacts:
`/private/tmp/chatbook-history-inventory-final-{owners,sync}.log`,
`-final-owners-coverage.json`, `-static-qualification.json`, `-precommit.json`.
Earlier 60/196 caller runs preceded the shared-verifier fix and are diagnostic,
not final qualification. Exact runtime bytes are frozen for the scoped commit.
Selected owner-run statement coverage: inventory 96%, journal 90%, Sync 54%,
not repository coverage. Separate TASK-33000.21 composition work is uncommitted
and excluded from this checkpoint. Shared Git housekeeping remains untouched.

Cleanup composition/runtime retirement, dispatch leases, recovery/ACK/Settings
and actual-peer qualification remain required. This unit is not rollout proof.

### Historical Link Custody Unit: TASK-33000.19

**BASE:** `40d66a7e18`. Record content-free ordinary integrity/storage custody in the existing fixed Sync registry before activation, using independently addressed receipt material and a separate source format/AAD. Preserve history across mutable link changes. Native origins remain explicitly unbound; legacy links are not retrospectively adopted. Inventory consumption and owner cleanup composition are not included in this checkpoint.

**Stage 19.1: Prove Source Requirements**
**Goal:** Real-owner RED source, ordering, history and migration cases.
**Success Criteria:** Tests fail on absent producer/history or reproduced provenance gaps.
**Tests:** `Tests/Personal_Context/test_link_custody_history.py`.
**Status:** Complete (18 initial RED failures on missing source behavior; one later fixture-call correction).

**Stage 19.2: Record Historical Custody**
**Goal:** Domain-separated sealing, immutable schema 11 history and existing link-admission producer.
**Success Criteria:** Durable source precedes key I/O; retries cannot rebind or recreate missing receipt custody; safe schema 10 discovery is read-only.
**Tests:** Source module and affected schema/custody/first-link callers.
**Status:** Complete (18 focused GREEN, three interruption/SQL/fence checks and review REPLACE regression qualified; duplicate-insert guard preserves history).

**Stage 19.3: Qualify Checkpoint**
**Goal:** One independent review, focused regression/security/static checks and local scoped commits.
**Success Criteria:** Targeted checks pass with no new touched-scope findings; parent Stage 2 remains In Progress.
**Tests:** Selected pytest modules, baseline-relative Bandit/Ruff, format/compile/whitespace.
**Status:** Complete (normal local source commit `a760d3a5491256e5dfd973c3cced18e8972fa01a`; all eight Python hashes/checks unchanged after commit, child Done; tracking closeout pending).

Final qualification: **444 targeted tests passed** in three successful, disjoint runs: six owner/first-link modules 253 passed in 642.37s; Sync state/inventory 79 passed in 223.71s; general Sync state and retained/exact link cleanup 112 passed in 231.37s. All exit 0, no pytest warnings, no full suite. Runtime bytes remained unchanged through fixture-only corrections: actual native class/backend injection and matching receipt callback on app reopen, genuinely future schema values, and a faithful schema 9 concurrency fixture without the schema 11 table. No assertion, timeout or production guard was disabled. Earlier interrupted/failed runs are diagnostic evidence, not qualification.

One independent review/one verified fix rejected SQLite REPLACE through a duplicate-insert guard; no second clean-review claim. Eight touched Python files compile and retain their frozen hashes. Ruff 9/9, Bandit runtime 4/4 and tests 8/8 introduce no diagnostics/errors against BASE; B101 excluded only for tests. Six full files format cleanly; inherited Link/Sync formatting differences are unchanged. Whitespace checks pass. Eight new source methods/helpers have 91/107 statements covered (85%); selected module coverage is Link 88%, journal 90%, Sync 62%, combined 71%, not repository coverage. Reports/logs: `/private/tmp/chatbook-link-history-*`, including `static-qualification.json`, owner/state2/extra-final logs and combined qualified coverage.

This is an ordinary custody-history producer, not a shipped purge/parity path. Production inventory still needs to consume authenticated historical sources and close shared aliases before cleanup composition/runtime retirement. Native origins remain unbound; legacy history cannot be guessed from a selected store. Provider/transport leases, recovery/ACK/Settings and actual-peer proof remain required. Parent Stage 2 stays In Progress, Stages 3-4 Not Started. No live data, native OS keyring/Windows, power-loss, physical erasure, hostile-filesystem, performance or full-suite qualification is claimed; old uncooperative custody/provider processes require stop/upgrade.

Requester authorized Stage 2 on 2026-09-26. Execute its custody/durability foundation as reviewable child TASK-33000.1 before journal/lifecycle/cleanup integration. This child does not satisfy Stage 2's owner-cleanup or journal ordering gates; all remaining checks below stay outstanding until exercised end to end.

### Inventory Admission Unit: TASK-33000.13

**BASE:** `4075ab82a2acfc39e285c1e8e78b765b6850e1af`. Non-destructive inventory is a separate reviewable unit before cleanup execution. Authenticated committed journals prove retained bindings; raw link/outbox/head/review/projection metadata may close incomplete coverage, never manufacture custody targets. Unproved retained bindings require explicit resolution. No new content keys, owner deletion, journal phase advancement, network, ACK or provider leases are supplied here.

**Stage 13.1: Prove Requirements**
**Goal:** Real-owner RED tests for exact committed authority and inventory coverage.
**Success Criteria:** New composition is absent and the regressions fail for that absence.
**Tests:** `Tests/Personal_Context/test_purge_inventory.py` initial 12 cases.
**Status:** Complete (12 missing-entry-point failures, then 12 passed).

**Stage 13.2: Compose Inventory**
**Goal:** Shared installation admission across authenticated Sync binding resolution, canonical marker/identity checks, draft authentication, sealing outside SQL and existing FULL inventory CAS.
**Success Criteria:** References survive interruption, retry reuses complete proof, ambiguity refuses before destruction.
**Tests:** Five interruption/serialization/coverage cases passed; three uncovered owner-provenance cases failed then passed after the shared coverage fix.
**Status:** Complete.

**Stage 13.3: Qualify Checkpoint**
**Goal:** One independent review/fix pass, affected-owner regressions, baseline-relative static/security checks and scoped normal commit.
**Success Criteria:** All selected tests pass, no new touched-scope diagnostics; parent Stage 2 remains In Progress until cleanup execution is composed and proved.
**Tests:** Pre-review: inventory, journal, lifecycle, canonical cleanup, draft cleanup, Sync purge state and Sync cleanup (276 passed in 659.77s). Post-fix: inventory, retained Sync cleanup and exact link-key cleanup (95 passed in 208.45s). No full-suite run.
**Status:** Complete.

One independent review/one fix pass addressed non-manifest canonical-copy coverage and shared storage-key alias ownership before inventory admission (4 RED refusals plus a positive control, then 5 passed). Canonical current/historical object, head, outbox and quarantine identifiers only close uncovered namespaces; they never derive retained bindings or key authority. Malformed legacy review provenance also refuses instead of silently disappearing (2 RED cases, covered by the final run). Final 27 new inventory cases and affected owner regressions preserve sources/keys on refusal or interruption. Complete proof is reused after source loss, without rebuilding references or creating keys/stores. Frozen final Python hashes match the qualification; composition statement coverage is 95%, not whole-module/repository coverage. Ruff 7/7 and Bandit 17/17 current/BASE introduce no findings; named production scan has 17 inherited findings, tests have none, and inherited nosec warnings remain. Compilation, touched formatting and whitespace checks pass. Exact logs/reports are in `/private/tmp/chatbook-inventory-*` and the child task. No second clean review was requested.

This unit is not destructive owner execution or a shipped purge/parity path. Remaining Stage 2 work: compose cleanup owners, deletion confirmations and owner-scoped runtime retirement. Stage 3 provider/transport read leases, recovery/ACK and Settings integration, then Stage 4 parity proof, remain required. Parent runtime criteria stay unchecked; Stage 2 stays In Progress, Stages 3-4 Not Started. Native Windows, real keyring, power-loss, stronger erasure, hostile-filesystem and full-suite qualification are not claimed; old uncooperative custody/provider processes still require stop/upgrade.

**Files:** `Personal_Context/purge_inventory.py`, `purge_journal.py`, `repository.py`, `Sync_Interop/sync_state_repository.py`, `Tests/Personal_Context/test_purge_inventory.py`; this plan and Backlog records carry qualification evidence.

### Canonical Custody Unit: TASK-33000.15

**BASE:** `4de8aa3252933afaafb6c16de7aac1d981e36c0d`. Use one immutable content-free canonical custody record in schema 10, not another key store. Newly addressed keys use the resolved owner path. Active legacy upgrades authenticate the existing manifest before binding custody in a checked FULL commit; unknown aliases/removed owners cannot be guessed. Seal reference/protector identifiers in the inventory. Existing-only recovery requires matching complete committed proof and an already-swept exact owner before SQL-free, serialized key deletion. Passphrase custody is only the dedicated owned `.keys` sibling; explicit memory custody is instance-bound and test-only, never a production fallback.

Ruling after independent review: logical keyring settings cannot establish concrete native/default-store identity. All canonical keyring targets are refused by shared recovery custody admission before inventory, fence or sweep, including already committed inventories; ordinary keyring use remains available. Future support requires a verified concrete route, not a caller-asserted namespace. Bootstrap rechecks the selected route after key I/O and before binding/publication.

**Stage 15.1: Prove Canonical Custody Requirements**
**Goal:** Real-owner RED alias, migration, inventory and key-deletion checks.
**Success Criteria:** Regressions fail on the reproduced gap or missing owner boundary, not fixture/import errors.
**Tests:** `Tests/Personal_Context/test_purge_canonical_key_custody.py`.
**Status:** Complete (corrected initial 19 RED; review/drift RED added nine missing refusals, one unsupported race double; FULL rollback and SQL-free lifecycle controls already passed).

**Stage 15.2: Bind Proven Custody**
**Goal:** Normalize future addressing and atomically record authenticated existing custody with immutable SQL guards.
**Success Criteria:** Unknown/changed/missing custody refuses without key creation or schema repair; migration failure rolls back.
**Tests:** Alias, active/removed legacy, wrong-material/backend, fixed passphrase route and immutable-binding tests.
**Status:** Complete (36 new custody cases and the final affected-schema/caller qualification passed).

**Stage 15.3: Authenticate Canonical Key Retirement**
**Goal:** Include exact custody in sealed inventory and reuse repository/service committed-proof boundaries for keyless deletion.
**Success Criteria:** Canonical source/fence/sweep and protector match before deletion; independent receipt and unrelated keys survive; failures retry without rebuilding inventory.
**Tests:** Inventory, memory/real-passphrase deletion, simulated uncertain-keyring refusal, forged/incomplete proof, retry and lifecycle/SQL exclusion.
**Status:** Complete (same qualified scope; uncertain keyring routes remain refused, not qualified).

**Stage 15.4: Qualify Checkpoint**
**Goal:** Affected schema/caller checks, review and scoped security/static qualification, then local commits.
**Success Criteria:** Selected tests pass, no new touched-scope findings; parent Stage 2 remains In Progress until full owner composition and later stages are proved.
**Tests:** Targeted pytest; Bandit/Ruff/format/compile/whitespace.
**Status:** Complete (local implementation `e1a663955f9eef1393f4c29f8d99b010ee3a0561`; no source edits after qualification).

Final qualification: 645 targeted tests passed in 1602.56s, exit 0, no pytest warnings. Scope: 19 custody, migration, canonical admission, journal/lifecycle and direct-caller modules; not a full suite. All 10 Python byte hashes match the frozen candidate. Compilation, touched formatting and whitespace checks pass. Ruff 8/8 and Bandit 27/27 current/BASE introduce no findings; named runtime/test scans have 15/12 inherited findings and no errors, with B101 excluded only for tests. Fixed-identifier nosec-node warnings remain recorded separately. Statement coverage: repository 81%, service 72%, key protector 86%, models 93%, inventory 95%, combined 80%; changed executable lines 116/125 (93%), not whole-repository coverage. Logs, hashes and reports: `/private/tmp/chatbook-canonical-custody-*` and `/private/tmp/bandit_chatbook_canonical_custody_*`.

One independent review/one fix pass addressed unproved keyring routing and the incompatible opener double; no second clean-review claim. Ordinary keyring use remains available but its logical fingerprint is not a concrete-store erasure guarantee. Native custody across all owners remains an end-to-end rollout gate. Cleanup-owner composition/runtime retirement, provider/transport leases and recovery/ACK/UI/parity proof remain mandatory. Parent runtime criteria stay unchecked; Stage 2 stays In Progress and Stages 3-4 Not Started. No live-data, native-keyring/Windows, power-loss, physical-erasure, hostile-filesystem, performance or full-suite qualification is claimed.

### Remaining Native Custody Refusal: TASK-33000.16

**BASE:** `204faf30c2477e78c699ba50ee53d1e05f35d6d4`. Apply the existing canonical native-store ruling to interview recovery and proof-checked link-key deletion. Same logical backend settings or default aliases cannot prove the original concrete store. Ordinary native operations remain unchanged. No new backend, schema, phase, ACK or UI.

**Stage 16.1: Reproduce Unproved Native Cleanup**
**Goal:** Real-owner regressions for original, same-config replacement and default-alias stores, including old committed inventories and source-row loss.
**Success Criteria:** RED names the missing refusal, not an import or fixture failure.
**Tests:** Interview and link purge cleanup modules, with only external secret stores faked.
**Status:** Complete (21 intended missing-refusal/custody-I/O RED failures, 66 deselected, 49.29s).

**Stage 16.2: Refuse Native Recovery**
**Goal:** Reject native interview inventory/fence/destruction and committed link deletion before custody I/O or source loss.
**Success Criteria:** Sources, original keys and sealed proof survive; ordinary native use and explicit memory/real-passphrase controls still work.
**Tests:** RED cases plus existing owner/caller regressions; update fake-native success expectations without disabling tests.
**Status:** Complete (87 owner/custodian checks passed in 213.91s, no pytest warnings; ordinary-native control and final formatting/caller qualification follow).

**Stage 16.3: Qualify Checkpoint**
**Goal:** Targeted verification, baseline-relative Ruff/format/Bandit, compile/whitespace and scoped local commit evidence.
**Success Criteria:** No new findings; Stage 2 remains In Progress until owner composition and runtime retirement are proved.
**Tests:** Affected owner/custodian/inventory callers only; no full suite or actual native keyring changes.
**Status:** Complete (local implementation `7458e7c6f6`; child Done/all four criteria checked, parent runtime criteria unchanged).

Ruling: close the reproduced native-store confirmation gap before cleanup composition, using the existing ADR-190 refusal policy rather than a speculative routing adapter. This does not prove memory/passphrase interview/link provenance or qualify native erasure; those remain composition/rollout gates.

Qualification: 238 affected tests passed in 481.38s across eight selected modules, exit 0, no pytest warnings. Self-review moved the existing no-op link-keyring deletion assertion to its ordinary backend boundary so the new purge refusal cannot mask it; the final link module then passed 39 checks in 37.19s. A signature-only format wrap retained identical ASTs and its two backend checks passed again in 1.63s. Runtime/interview hashes and ASTs are unchanged from the eight-module run; the final link-test AST matches the post-review run. Final four-file hashes match the static freeze. Ruff 3/3 and Bandit 9/9 current/BASE introduce no findings; named production/test scans retain five/four inherited findings and zero errors, excluding B101 only for tests. Compilation, touched formatting and whitespace checks pass. Runtime statement coverage is interview 87%, link 70%, combined 82%, not whole-repository coverage. Logs/reports: `/private/tmp/chatbook-native-custody-*`, `/private/tmp/bandit_chatbook_native_custody_*`.

This is a selected-native-backend refusal checkpoint, not proof that a substituted memory/passphrase backend owned historical keys. Bind remaining interview/link custody provenance before composing deletion confirmations/runtime retirement. Native routing support, provider/transport leases, recovery/ACK/Settings and actual-peer parity evidence remain required. Stage 2 remains In Progress; Stages 3-4 remain Not Started. Only self-review is claimed for this small checkpoint; whole-branch review remains the later gate. No actual native keyring/Windows, power-loss, stronger-erasure, hostile-filesystem, performance or full-suite qualification.

TASK-33000.16 implementation committed as `7458e7c6f6`; ordinary native operations remain unchanged. No new runtime or test edits after qualification; tracking-only closeout follows. Existing Git GC warnings were left untouched. Plan and ignored execution ledger remain for the incomplete parent work.

### Interview Custody Unit: TASK-33000.17

**BASE:** `e5fe44ca0592a5ae2d42f366c5a88585ff848688`.
**ADR required:** no new ADR; direct implementation of ADR-190.
New durable draft reservations record the exact derived session reference and
original protector identity before key activation, authenticated with ciphertext.
Forward migration leaves historical custody unknown, never assigns the selected
backend. Seal those identifiers in the existing inventory; recovery must match
every session before fencing or deleting, including rowless retries. Native
keyring remains refused even after backend substitution. No new key store,
automatic legacy rebinding, native route adapter or cleanup coordinator.

**Stage 17.1: Reproduce Custody Substitution**
**Goal:** Genuine-owner RED tests for copied keys, replacement routes and old proof.
**Success Criteria:** Failures reproduce missing source custody, not fixture errors.
**Tests:** `Tests/Personal_Context/test_purge_interview_key_custody.py`.
**Status:** Complete (source-binding/substitution, valid legacy and ordinary-delete
RED recorded; two passphrase setup failures excluded and corrected fixtures
reproduced against the unchanged BASE interview owner).

**Stage 17.2: Bind Session Custody**
**Goal:** Versioned nullable historical metadata, authenticated new reservations,
and exact committed-proof recovery using existing owners and protectors.
**Success Criteria:** Unknown or mismatched custody refuses before source/key loss;
original memory and dedicated passphrase routes still support idempotent cleanup.
**Tests:** Source binding, migration, route drift and recovery boundary cases.
**Status:** Complete (32 custody cases, including the review regressions,
covered by the fixed seven-module qualification; one review/one fix pass).

**Stage 17.3: Qualify Checkpoint**
**Goal:** Targeted owner/caller tests, self-review, baseline-relative static/security
checks and scoped normal local commits.
**Success Criteria:** No new findings; parent Stage 2 remains In Progress.
**Tests:** Affected draft, custody, journal and inventory modules; no full sweep.
**Status:** Complete (implementation `b3c6f6d377`; child Done/all four criteria,
parent Stage 2 still In Progress, Stages 3-4 Not Started).

One independent review found ordinary load/deletion could lose a source after
custody metadata tampering. Review RED: four missing protections and one passing
inventory control (48.05s); valid legacy copied-store deletion also failed
(14.91s). The fix authenticates ordinary deletion and makes authentication failure
non-destructive/locked. Legacy reads/edits remain usable, but unknown custody and
keyless ordinary retries retain their rows for explicit recovery. Independent
committed purge proof still permits keyless cleanup. Six focused review controls
passed (50.33s); an affected draft/custody candidate passed 52 checks (234.86s).
The pre-fix final run was interrupted and is not qualification. The fixed final
seven-module run passed 231 tests in 721.95s, exit 0, no pytest warnings. All six
Python byte hashes match the frozen candidate. No second clean-review claim.

Final static/security qualification: Ruff 3/3, runtime Bandit 5/5 and test Bandit
4/4 current/BASE, no new findings and zero errors; B101 excluded only for tests.
All six files compile and format; whitespace passes. Runtime statement coverage:
interview 87%, protector 82%, models 93%, combined 87%, not repository coverage.
Logs/reports: `/private/tmp/chatbook-interview-custody-final2.log`,
`-final2-coverage.json`, `-static2.json`, `-static-final.json` and
`/private/tmp/bandit_chatbook_interview_custody_*`. Implementation committed as
`b3c6f6d377d1c4984082e30605b6c1a907dccabc`; all six qualified Python hashes remain
unchanged. Tracking-only closeout follows. Plan/ignored ledger remain for the
incomplete parent work; unrelated checkouts and Git housekeeping are untouched.

Link custody provenance, cleanup-owner composition/runtime retirement, leases,
recovery/ACK/Settings and actual-peer parity remain required. Legacy ambiguous
custody is attention-required, not an automatic erasure confirmation.

### Link Custody Admission Unit: TASK-33000.18

**BASE:** `08172e178670525adf763c4588e438ab9d663bcc`.
**ADR required:** No new ADR; implement accepted ADR-190 exact-custody admission.
Derived link names and a complete binding inventory do not prove the historical
secret store. Reject unbound inventories at destruction for every selected
custodian, including memory. Extend the existing sealed target fields for exact
staged/storage references and instance-bound explicit memory custody. Native
routes remain unqualified. Ordinary source-backed link recording/inventory
production is separate work; this checkpoint must not imply it is implemented.

**Stage 18.1: Reproduce Custody Substitution**
**Goal:** Show unbound original/replacement memory incorrectly confirms cleanup.
**Success Criteria:** Real-owner failures before/after source loss.
**Tests:** `test_purge_link_custody_provenance.py`.
**Status:** Complete (12 intended failures in 11.54s).

**Stage 18.2: Require Exact Sealed Custody**
**Goal:** Reuse sealed target metadata and shared link destruction admission.
**Success Criteria:** Unknown/native/mismatched stores refuse before secret I/O;
explicit bound memory supports exact missing-safe retry without unrelated loss.
**Tests:** Substitution, derived references, sealed authentication and SQL/guard controls.
**Status:** Complete (31 initial cases passed in 30.85s; expanded review
qualification passed 73 cases in 71.32s, including legacy decoder and supplied
binding/owner/kind mutation before and after source loss).

**Stage 18.3: Qualify Checkpoint**
**Goal:** Focused regressions, independent review, scoped security/static checks
and normal local commits; parent remains incomplete.
**Success Criteria:** Selected checks pass with no new touched-scope findings.
**Tests:** Link custody, Sync cleanup, model/journal and direct caller modules.
**Status:** Complete (local implementation `bd3b59edbe`; all four child criteria
met, parent Stage 2 remains In Progress).

One independent review found two retained-provenance tests could pass on the new
unbound-custody refusal instead of their own alias guards. Bind the actual memory
custodian and assert surviving keys so those guards remain independently tested.
No runtime defect was reported by static review; no second clean-review claim.
The first selected seven-module run passed 244 cases and failed the existing
baseline-writer startup handshake (383.38s). An isolated run also timed out.
Capturing its child stderr to a temporary file rather than an undrained pipe
passed the unchanged assertions/deadlines (5.97s, 4218 log bytes). The fixture now
uses that capture without the diagnostic plugin in the final qualification below.
No test, guard or timeout is disabled or relaxed. Seven post-format exact-target,
SQL-exclusion/lifecycle cases also passed (11.19s); Sync's formatting-only guard
change preserved its complete AST.

Final2 qualification: 268 tests passed in 294.89s, exit 0, no pytest warnings,
across seven explicitly selected modules. All seven Python byte hashes match
the frozen candidate (`/private/tmp/chatbook-link-provenance-static3.json` and
`-static-final.json`). Ruff 3/3, runtime Bandit 4/4 and test Bandit 10/10
current/BASE introduce no findings/errors; B101 excluded only for tests. Six
whole-file formats and the touched Sync guard pass; the same four inherited
Sync formatting differences remain untouched. Compilation/whitespace pass.
Selected statement coverage: link 74%, models 93%, Sync 59%, combined 65%, not
repository coverage; both new custody helpers cover all their statements.
Logs: `/private/tmp/chatbook-link-provenance-final2.log`, `-final2-coverage.json`
and `/private/tmp/bandit_chatbook_link_provenance_*`. No source edits after
final2 qualification, no second review or full sweep. Local implementation
`bd3b59edbeb1c6f1c23a2671861aa28f65a265ab` committed exactly nine scoped files;
all seven qualified Python hashes remain unchanged after commit.

Source-backed ordinary link recording/inventory production remains mandatory;
these descriptors are destruction admission, not a substitute for that source.
Unbound historical/native/unknown custody stays attention-required. Cleanup
composition/runtime retirement and later leases/recovery/ACK/Settings/peer gates
remain open. Stage 2 stays In Progress and Stages 3-4 Not Started. No live-user
data, native keyring/Windows, power-loss, physical-erasure, hostile-filesystem,
performance or full-repository qualification is claimed.

### Key Deletion Confirmation Unit: TASK-33000.14

**BASE:** `c146a1ff746e50fcfc7f14624e8aea691902f7aa`. Confirm keyring deletion in the existing shared protector before owner cleanup can rely on its result. No new custodian, owner execution, phase advancement or ACK.

**Stage 14.1: Prove Failure**
**Goal:** Reproduce silent deletion and unavailable confirmation reads.
**Success Criteria:** Both fail to raise before the fix; existing error, retry and unrelated-reference checks remain passing.
**Tests:** Six new cases in `Tests/Personal_Context/test_key_protector.py`.
**Status:** Complete (2 intended missing-refusal failures, 4 passing controls in 1.19s).

**Stage 14.2: Confirm Custody**
**Goal:** Reuse the existing link-key confirmation pattern in `KeyringProfileKeyProtector.delete`.
**Success Criteria:** Success requires observed absence; no key loading, creation or decoding during deletion.
**Tests:** Profile protector, purge key durability and affected interview cleanup tests.
**Status:** Complete (87 selected tests passed in 157.50s; post-format protector module: 18 passed in 2.15s).

**Stage 14.3: Qualify Checkpoint**
**Goal:** Review, targeted regression and baseline-relative static/security qualification, then normal scoped commit.
**Success Criteria:** No new findings, parent Stage 2 remains In Progress, and canonical custody provenance/composition remains an explicit gate.
**Tests:** Targeted pytest, Bandit, Ruff, formatting, compilation and whitespace checks.
**Status:** Complete (local implementation commit `4a5b33519981f135d6fce194d4be1326a30e964f`; no source edits after qualification).

Canonical bootstrap currently hashes a lexical absolute path for its key reference while recovery resolves the owner path. Before recovery can claim canonical key deletion, provenance for that exact custody address/backend must be established; absence under a guessed resolved-path reference is not proof. This unit does not resolve that gate. No full-suite, real-keyring, provider/ACK or purge/parity completion claim.

The two-line guard is identical to the existing link-key deletion pattern. Self-review traced all protector implementations and the canonical/draft deletion callers; no new lifecycle, SQL, key parsing or key creation is introduced. Whole-branch integration review remains a later gate, not an independent clean-review claim for this child. Both touched files compile and format cleanly, with Ruff and Bandit 0/0 current/BASE (test assertion B101 excluded only in the test security scan); named production Bandit has zero findings/errors. Frozen hashes and reports are in `/private/tmp/chatbook-key-confirm-*` and the child task. A separate disposable-installation probe confirms alias creation succeeds but normalized reopening cannot locate the same content key; real keyring was disabled, no live deletion occurred. Canonical custody provenance, owner execution, runtime retirement, provider/transport leases and recovery/ACK remain required; parent Stage 2 remains In Progress and Stages 3-4 Not Started.

Custody checkpoint complete in local commit `25e599c2ed` (TASK-33000.1): independently addressed receipt keys, checked native private-file publication/durable unlink, and fail-closed metadata validation. Final core verification: 200 passed, 4 native-Windows skips on macOS, 85% key-protector coverage; three independent review findings fixed and rechecked. No new Ruff/Bandit findings against BASE. Untouched BASE reproduces the same 20 broader combined-suite failures; standalone raw backup tests pass. Journal admission, durable directory provisioning, lifecycle/owner fences, authenticated inventory and destruction/ACK phase gates remain outstanding.

Control-state checkpoint complete in local commit `3c71058394` (TASK-33000.2): bounded sealed journals, independent receipt recovery, atomic FULL journal/Sync-fence admission, exact retained-key inventory and phase CAS, path-first pending/terminal discovery, and checked version-10 guards for current/baseline writers. Four independent review findings were reproduced, fixed and rechecked. Final selected suite: 373 passed; journal/model/Sync coverage 93%/96%/89%; no new Ruff/Bandit findings against BASE. Current heads now carry exact account provenance; unknown legacy head provenance conservatively closes ambiguous matches, requiring upgrade or explicit resolution, never granting deletion authority. Commit evidence is tracked in the child task. Stage 2 remains In Progress: durable directory provisioning, shared lifecycle and committed-journal verifier, canonical/draft fences and cleanup, key deletion and end-to-end recovery still remain. No destruction or production ACK/UI composition is supplied by this child.

Lifecycle/verifier checkpoint TASK-33000.3 is complete in local commit `d12c9c23ac` from BASE `b46b6ae7f8`. The serialization-only guard uses a persistent private lock beside the resolved canonical DB, keyed solely by installation path, with same-thread/task exclusive reentry and fork-safe teardown. It consumes the caller's fixed durable registry, requiring an existing normalized schema-10 snapshot with pinned expected identity, checked query-only SQL and no lazy creation, migration or repair. Pending/terminal path-first entries close ordinary admission regardless of profile or peer selection; missing/unverifiable registry or custody fails closed. The verifier reloads exact complete committed proof and checks full retained-binding inventory and uncovered retained scopes under that guard. Three independent review findings were reproduced and fixed; final ten-module suite: 454 passed, no pytest warnings, lifecycle/journal/Sync coverage 91%/95%/90%, no new Ruff/Bandit findings against BASE. Existing private-SQLite final-stat-to-pathname-open race remains documented; the expected-identity boundary closes the reproduced earlier replacement/restoration schedule, not a descriptor-anchored hostile-filesystem guarantee. This checkpoint does not compose production constructors, trusted canonical identity/generation admission, custody activation, dispatch read leases or destructive owners. Mandatory production composition, durable registry/directory provisioning and owner cleanup remain subsequent Stage 2 work; stages 3-4 are unchanged.

Registry checkpoint TASK-33000.4 is complete from BASE `f54f5bd338` (implementation commit recorded in the child task). The fixed SyncState/receipt namespace is resolved independently of selected peers and app memory fallbacks. Fresh provisioning is explicit and refuses canonical/registry/custody remnants including SQLite sidecars; existing-only recovery never creates, migrates or repairs state. The canonical parent must match the verified installation data root. Checked directory publication, FULL control initialization and native identity rechecks close alternate-root and reviewed custody-replacement schedules. Two independent review findings were reproduced and fixed in one pass; final 13-module suite: 608 passed, no pytest warnings, registry/Sync/private-path coverage 96%/90%/76% (combined 83%), no new Ruff/Bandit findings against BASE. Partial/legacy/external-path setups remain locked for explicit resolution; native Windows, real keyring, physical power loss and full-repository qualification are outstanding. Identity is a checked snapshot, not descriptor-anchored hostile-filesystem proof; the existing SQLite pathname-open race remains. This child does not wire production constructors, trusted canonical generation admission, custody activation/deletion, drafts or cleanup/ACK/UI. Those remain subsequent Stage 2 integration, and stages 3-4 stay Not Started.

Constructor checkpoint TASK-33000.5, from BASE `1cc23f8b2e`, integrates direct repository construction and app/standalone bootstrap with that fixed existing-only registry before canonical SQL or content-key access. Pending/terminal records and missing/corrupt/legacy/partial installations remain locked; ordinary startup never provisions, repairs or upgrades them. Constructor load/create and interrupted-link replacement now run outside SQL while retaining lifecycle serialization through metadata rechecks, schema commit and post-commit activation. Failed key loading cannot commit a schema upgrade. A reviewed presence-probe defect and a cold-import dependency cycle were reproduced and fixed. Real SQLite, paused thread and native spawned-process schedules cover activation/fence ordering and the app's invalid memory fallback. The selected 25-module run passed 623 tests with one descriptor-session warning also reproduced on BASE (355 vs 357 descriptor growth); runtime/combined coverage is repository 86%, bootstrap 96%, lifecycle 91%, registry 96%, combined 87%. No new Ruff/Bandit findings against BASE. Three preexisting Settings test races reproduce on BASE and now wait for actual reloaded snapshots, without a runtime UI change. Exact verification, final affected-module style recheck and implementation commit evidence are tracked in the child task. This is not a deployable end-to-end purge path: cached-owner reads/writes, creation/Start Fresh/rebaseline/local removal, custody deletion, drafts, dispatch/provider leases and cleanup/ACK remain incomplete. Fresh/legacy setup still requires explicit provisioning or resolution, with no new setup UI. Stage 2 remains In Progress and stages 3-4 stay Not Started; native Windows, real keyring, power-loss, full-suite and hostile-filesystem qualifications are unchanged.

Canonical/local-custody checkpoint TASK-33000.6, from BASE `5bfa068f1d`, guards cached canonical operations through SQL, logical reads/decryption, and post-commit key deletion or reviewed-link activation. Local removal, secure-removal retry, and the full Start Fresh sequence share installation serialization across instances/processes; key I/O is outside canonical transactions, with destroyed metadata rechecked before fresh persistence. Partial key publication and failed rollback cleanup remain explicit and retryable. Standalone presence/freeze recovery also requires existing registry admission, preserving independent receipt-passphrase custody. A fresh independent review found copied process-local admission depth; PID invalidation and real pending/terminal regression cases fix that bypass. Native spawned-process tests prove custody lock retention; native fork proves bounded refusal only, not successful authenticated post-fork recovery. Final core verification: 451 passed, repository/service/bootstrap coverage 84%/83%/96% (combined 84%); existing Settings/link-app workflows: 64 passed with the preexisting descriptor-session warning (growth 352; prior BASE qualification recorded 357). No new Ruff/Bandit findings against this checkpoint's BASE; existing full-file formatting differences are unchanged. Exact logs and local commit evidence are in the child task. Trusted canonical identity/key-epoch ownership after another local generation replacement, schema-9 server-purge fencing/destruction, draft owners, dispatch/provider leases, committed-journal cleanup and ACK remain incomplete. Stage 2 stays In Progress and stages 3-4 stay Not Started; ordinary ongoing sync remains v0. Native Windows, real keyring, power-loss, full-suite and hostile-filesystem qualifications remain outstanding.

Trusted canonical-ownership checkpoint TASK-33000.7 is complete from BASE `7ce0de2c7b` (local implementation commit recorded in the child task). Cached active/removed owners are bound to canonical profile/generation/removal state and authenticate the current manifest/key epoch before ordinary reads, writes or custody; initial empty owners attach only through their authenticated winning key epoch. Destination transactions recheck after BEGIN IMMEDIATE, successful own commits publish the resulting binding, and failures invalidate superseded keys without adopting successors. Same-holder nested reentry is checked outside canonical SQL, preserving the receipt/custody-I/O exclusion inside SQL. The independent review's nested-key defect was reproduced and fixed in one pass. Final selected 20-module suite: 561 passed in 758.40s, no pytest warnings, repository/service coverage 86%/86% (combined 86%), including 53 new ownership cases. Three existing race deadlines were made bounded and an export test corrected to release admission before cooperating mutation; unchanged business assertions pass against both current and BASE runtime. Fresh Ruff/Bandit comparisons introduce no findings (9/10 and 13/13 current/BASE respectively); compilation and whitespace checks pass, with preexisting full-file formatter differences unchanged. Exact logs, source hashes and local commit evidence are in the child task. Schema-9 server-purge fences/destruction, draft owners, dispatch/provider leases, committed-journal cleanup and ACK remain subsequent Stage 2 work, not completed behavior. Stage 2 stays In Progress and stages 3-4 stay Not Started; ordinary ongoing sync remains v0. Authentication adds owner reads on logical reentry; no performance, native Windows, real-keyring, power-loss, full-repository or hostile-filesystem qualification is claimed by this checkpoint.

Canonical server-purge checkpoint TASK-33000.8 is qualified from BASE `c06c12268a` (local commit evidence is tracked in the child task). Schema-8-to-9 migration installs persistent baseline SQL guards, including INSERT refusal against SQLite replacement of an existing fence. An explicitly injected keyless recovery service reloads complete committed journal proof under the shared lifecycle before each checked-FULL, separately committed fence/sweep transaction. Exact source and full receipt identity are checked inside destination BEGIN IMMEDIATE; cleanup uses the authenticated target generation, including jumps, and removes all 11 canonical/first-link content tables without key loading/creation/deletion, journal phase changes or ACK. First-link recovery key references must be covered by the sealed inventory before their source rows disappear; unknown or legacy NULL references stay locked for explicit resolution. One independent P2 replacement finding was reproduced and fixed in one pass. Final selected 24-module suite: 734 passed in 899.43s, exit 0, no pytest warnings; repository/service/combined coverage 87%. Legacy migration and private-opener spy fixtures were corrected without weakening business assertions; nine caller cases pass against both current and exact BASE runtime. Fresh Ruff/Bandit comparisons introduce no findings (8/9 and 15/15 current/BASE); three Bandit nosec-node warnings remain recorded. All five touched source/test files compile and match qualifying hashes, and existing production/reconciliation formatter deltas are unchanged. This qualifies canonical rows only, not old process/provider custody, memory zeroization, physical erasure, hostile filesystems, native Windows, real keyring, power loss, performance or the full repository. Draft and retained Sync cleanup, key custodians, dispatch/provider leases and coordinator/ACK/UI remain subsequent work. Stage 2 stays In Progress and stages 3-4 remain Not Started; ordinary ongoing sync remains v0.

Draft/session checkpoint TASK-33000.9 is qualified from BASE `fa272a9cc897801ec179d92ac71756207ec5a21d` (local commit evidence is tracked in the child task). New durable sessions require captured canonical owner/generation and shared lifecycle admission; owner, generation and key reference are authenticated with ciphertext. A complete pending row commits before session-key publication outside SQL. Recovery verifies the committed complete journal, installs an immutable FULL draft fence, retries keys from the sealed inventory even after a row is gone, preserves other-profile rows, and clears bound current-process memory. Ambiguous legacy rows, altered ownership, missing current-schema guards and absent-store sidecars fail closed. Partial publication without an authenticating key remains attention-required, not guessed cleanup success. Launch holds admission through custody probing and bound memory fallback. The independent review found two P1 defects, addressed in one fix pass: recovery derives its fixed path from the trusted owner, and existing-row save authenticates the previous envelope before key reuse or replacement. Both have local RED/GREEN regressions; ordinary draft cleanup also checks FULL before key deletion. Final selected 14-module suite: 386 passed in 590.01s, exit 0, no pytest warnings; draft/coordinator/launch/key coverage 87%/92%/80%/86%, combined 87%. Final Ruff/Bandit comparisons introduce no findings (15/22 and 7/7 current/BASE); all nine Python files compile, format cleanly and match qualifying hashes, with whitespace checks clean. There was one independent review and one fix pass, not a second clean review. This checkpoint supplies no coordinator phase/ACK or provider dispatch lease and does not fence old uncooperative custody or provider snapshots. Stage 2 remains In Progress and stages 3-4 remain Not Started; ordinary ongoing sync remains v0. Native Windows, actual keyring, power loss, physical erasure, hostile-filesystem, performance and full-repository qualifications remain outstanding.

Retained Sync/link-custody checkpoint TASK-33000.10 is qualified from BASE `42ded9c8dcce6dbfa02e2c3dc4663c7727b68664` (local commit evidence is tracked in the child task). The existing Sync owner requires shared lifecycle admission and complete committed proof, rechecks exact journal/fence/link/scope coverage inside checked-FULL SQL, and removes all retained outbox/head/review/projection/link states across inventoried bindings/workspaces. Control proof/fences and ordinary transport cursors remain. Legacy-ambiguous or shared profile scopes refuse destruction. Exact missing-safe link deletion verifies sealed references, retains serialization through SQL-free custody, confirms keyring removal and preserves wrapping/unrelated keys. Cross-account shared storage remains protected after another link row disappears. One independent review found two P1 defects: missing older-device storage inventory and surviving foreign manifest provenance. Both were reproduced and fixed in one pass; there was no second clean review. Retained envelope device metadata only closes incomplete proof, never creates custody targets or proves actual key ownership; full binding/custody resolution remains pre-inventory responsibility. Conflicting, malformed or unproved manifest-review provenance stays attention-required. Final selected 11-module suite: 338 passed in 555.76s, exit 0, no pytest warnings, including 68 new cleanup cases. Sync/link coverage is 89%/74%, combined 87%; inherited wrapping/backend gaps remain. All four qualifying Python hashes stayed unchanged, compilation/new-test formatting/whitespace checks passed, and final Ruff/Bandit comparisons introduce no findings (3/5 and 4/4 current/BASE). No coordinator phase/ACK, ordinary custody/dispatcher/cache admission retrofit, provider leases, native Windows/actual keyring, power-loss, physical-erasure, hostile-filesystem, performance or full-repository qualification is claimed. Old uncooperative custody/provider snapshots still require stop/upgrade. Stage 2 remains In Progress and stages 3-4 remain Not Started; ordinary ongoing sync remains v0.

Cached dispatcher staging checkpoint TASK-33000.11 is qualified from BASE `fcf7cabb30ad60299b4b7790214bfbce3b4ba27d` (local implementation identity is recorded in the child task). Existing canonical `_operation` pins the authenticated manifest owner/generation and current adapter key epoch/fixed registry, then admits the complete synchronous source read, encryption/replay, destination commit and source receipt/quarantine batch without nesting SQL transactions or spanning network. Ordinary and first-link entry points recheck genuine collaborators and exact link identity before cached-key/body use. Deterministic tests distinguish rejected stale work from admitted work that must drain, including separate owners and a native process. Two independent review findings were reproduced and fixed in one pass: cached forwarding-outbox acceptance and a vacuous plaintext-canary filename scan. Final selected run: 373 passed in 963.81s, no pytest warnings, 98% dispatcher statement coverage; comment-only test Bandit annotation retained all five parsed-source fingerprints and its native-process recheck passed. No new touched-scope Ruff/Bandit findings against BASE. Ordinary link custody activation, runtime cache invalidation, full binding/custody inventory/composition and Stage 3 transport/provider leases/coordinator/ACK remain later work; Stage 2 stays In Progress and stages 3-4 Not Started. No full-suite, live-peer, UI, Windows, real-keyring, power-loss, stronger-erasure, complete purge/parity or ongoing-sync enablement claim.

**Files:**
- Create: `tldw_chatbook/Personal_Context/purge_journal.py` (receipt sealing through existing protector; not SQL ownership).
- Create: `tldw_chatbook/Personal_Context/lifecycle.py` (local owner admission/custody guard using existing portalocker dependency).
- Create: `tldw_chatbook/Personal_Context/purge_registry.py` (fixed installation composition, explicit fresh provisioning and existing-only recovery; no app fallback).
- Modify: `tldw_chatbook/Personal_Context/purge_models.py` (journal/result types).
- Modify: `tldw_chatbook/Personal_Context/repository.py`, `service.py`, `bootstrap.py` (canonical lifecycle admission/fence/destruction).
- Modify: `tldw_chatbook/Personal_Context/link_key_custody.py` (exact-binding storage-key deletion).
- Modify: `tldw_chatbook/Personal_Context/key_protector.py` (independently addressed receipt-protector factory).
- Modify: `tldw_chatbook/Utils/private_paths.py` (checked durable private-file unlink, preserving existing callers' default contract).
- Modify: `tldw_chatbook/Personal_Context/interview_draft_repository.py`, `interview_coordinator.py`, `interview_launch.py` (draft ownership, admission, cleanup and session keys).
- Modify: `tldw_chatbook/Sync_Interop/sync_state_repository.py`, `personal_context_dispatcher.py` (journal transaction owner and staging fences).
- Test, create: `Tests/Personal_Context/test_purge_cleanup.py`, `Tests/Sync_Interop/test_personal_context_purge_state.py`.
- Test, create: `Tests/Personal_Context/test_purge_bootstrap.py` (real direct/app bootstrap, key I/O and cross-process activation schedules).
- Test, create: `Tests/Personal_Context/test_purge_lifecycle.py`, `Tests/Personal_Context/test_purge_interview_cleanup.py`.
- Test, create: `Tests/Personal_Context/test_purge_registry.py` (missing/corrupt state, sidecars, alternate roots, durable directory identity and pending/terminal discovery).
- Test, create: `Tests/Personal_Context/test_purge_key_durability.py` (real passphrase publication/unlink ordering and failures).
- Test, modify: `Tests/Personal_Context/test_profile_link_key_custody.py`, `Tests/Personal_Context/test_repository.py`, `Tests/Sync_Interop/test_personal_context_dispatcher.py`.
- Test, modify: `Tests/Personal_Context/test_key_protector.py`, `Tests/Utils/test_private_paths.py` (existing backend/private-path behavior and default unlink compatibility).

**Interfaces:**
- Consumes Stage 1's immutable binding/receipt.
- `purge_models.py` defines `PersonalContextPurgeJournal` with receipt, stable `applied_at`, monotonic phase (`received`, `canonical_removed`, `drafts_removed`, `sync_removed`, `keys_removed`, `acknowledged`), `inventory_complete`, authenticated `custody_targets`, and content-free `attention_code`; plus `PersonalContextPurgeResult` with state (`no_barrier`, `retry_required`, `acknowledged`, `attention_required`) and optional generation/reason. Frozen `PersonalContextPurgeCustodyTarget` contains owner kind (`canonical`, `interview`, `link_integrity`, `link_storage`), exact local owner, optional retained binding/session ID, derived opaque custody reference and deletion confirmation. No key bytes, arbitrary user-supplied paths or record bodies. Each custodian validates target ownership/reference derivation before deletion.
- `key_protector.py` produces `build_purge_receipt_key_protector(*, private_directory: Path, passphrase_provider: Callable[[], str | None] | None) -> ProfileKeyProtector` using existing backend selection. Keyring is reference-addressed; passphrase uses a separate hashed receipt file per reference, following the existing interview factory pattern. Never pass the canonical single-file passphrase protector as receipt custody.
- `PurgeReceiptProtector` in `purge_journal.py` produces `seal(journal: PersonalContextPurgeJournal, *, create: bool = False) -> bytes` and `open(sealed: bytes, *, binding: PersonalContextPurgeBinding) -> PersonalContextPurgeJournal`. It consumes the independently addressed protector above; only first admission may use `create=True`.
- `private_paths.py` extends `unlink_private_file(path: PathInput, *, application_owned_directory: PathInput | None = None, synchronize_parent: bool = False) -> bool`. The opt-in durable mode pins/verifies the parent, unlinks the exact private file and synchronizes the parent even on a missing-file retry; unsupported guards or sync failure raise, not an unverified fallback. Key protectors use this mode and existing `atomic_private_write_bytes` for publication, rejecting unverified platform results.
- `secure_private_directory` and `verify_trusted_directory` support opt-in `synchronize_parents=True`, synchronizing each traversed child then pinned parent even on existing-entry retries. Unsupported durability fails closed. The checked native directory identity is returned as a snapshot, not a retained descriptor or authority; registry construction/discovery rechecks it. Existing callers retain their default behavior. Recovery uses the verifying helper, not mkdir/chmod.
- `purge_registry.py` returns a `PersonalContextPurgeRegistry` containing independent receipt custody, durable SyncState and the shared lifecycle. `open_purge_registry` authenticates an existing normalized schema-10 registry before ordinary bootstrap, never creating/migrating/repairing it or consuming the app's optional memory fallback. `provision_purge_registry` is explicit fresh-install setup only: canonical DB, SyncState DB, receipt directory and both databases' WAL/shm/journal sidecars must be absent. The canonical parent must equal the verified installation data root, so another selected root cannot hide a fence. Partial/legacy/external-path setup requires explicit resolution before production composition. Directory publication precedes checked FULL owner initialization, with namespace synchronization and identity rechecks before returning. Pending/terminal records remain available for authenticated recovery, not ordinary content admission.
- `purge_models.py` defines frozen `PersonalContextPurgeJournalRecord(binding: PersonalContextPurgeBinding, sealed_journal: bytes)` for discovery. The indexed binding selects custody/AAD but is untrusted until authenticated against the sealed journal; malformed records block admission.
- SyncState produces `begin_personal_context_purge(receipt: PersonalContextPurgeReceipt, *, sealed_journal: bytes) -> None`, `get_personal_context_purge_journal(*, binding: PersonalContextPurgeBinding) -> bytes | None`, `list_personal_context_purge_journals(*, owner: PersonalContextOwner) -> tuple[PersonalContextPurgeJournalRecord, ...]`, `complete_personal_context_purge_inventory(*, receipt: PersonalContextPurgeReceipt, sealed_journal: bytes) -> None`, `advance_personal_context_purge(*, receipt: PersonalContextPurgeReceipt, expected_phase: str, phase: str, sealed_journal: bytes) -> None`, and `remove_personal_context_sync_content(*, receipt: PersonalContextPurgeReceipt) -> None`. Discovery queries the resolved installation DB path FIRST and includes every pending/terminal profile/binding at that path; a caller's new/stale profile ID must not hide an older fence. Verify profile identity against trusted canonical metadata, not the selected server. SQL stays here.
- `PersonalContextLifecycle` in `lifecycle.py` produces `mutation(owner: PersonalContextOwner) -> ContextManager[None]` (serialization only) and `assert_admissible(owner: PersonalContextOwner, *, generation: int | None = None) -> None` (ordinary content admission). A private, path-scoped thread guard plus persistent OS lock coordinates instances/processes; never unlink the lock file while owners may hold it. Ordinary writes call admission inside the guard; fenced recovery instead requires committed-journal verification. Reentrant calls reuse an already-held exclusive guard only within the same thread/task; do not upgrade a dispatch read lease to exclusive. Lock order: owner lifecycle guard, then one owner's `BEGIN IMMEDIATE` transaction; never nest databases or take the lifecycle guard from inside an existing transaction. Unavailable discovery is locked, not an empty safe ledger.
- `PurgeJournalVerifier.require_committed(receipt: PersonalContextPurgeReceipt, *, allowed_phases: tuple[str, ...]) -> PersonalContextPurgeJournal` in `purge_journal.py` reloads and authenticates the committed sealed journal under the lifecycle guard, checking full binding, identity, phase, complete custody inventory and atomic SyncState owner fence. It permits verified `received` recovery before the canonical fence exists, but never destruction with an incomplete inventory. DTO construction or a SHA-256 digest is insufficient proof.
- Canonical repository produces `fence_server_purge(*, journal: PersonalContextPurgeJournal) -> None` and `destroy_server_purge_content(*, journal: PersonalContextPurgeJournal) -> None`; these private owner operations require the service's authenticated committed-journal boundary, not a new public bare-receipt deletion API.
- Canonical service produces `apply_confirmed_server_purge(receipt: PersonalContextPurgeReceipt) -> None`, mandatorily injected with the lifecycle owner and journal verifier. It holds the shared mutation guard, invokes `require_committed`, then the repository methods. Bootstrap and direct repository production construction require the same durable admission owner, not an optional bypass. This does not expand ordinary `apply_sync_object`.
- Draft repository produces `fence_server_purge(*, journal: PersonalContextPurgeJournal) -> None` and `destroy_server_purge_drafts(*, journal: PersonalContextPurgeJournal) -> None`, enumerating exact owner/session keys and cleanup-pending rows. Draft `save`/`load` receive the captured owner and generation; coordinator/launch bind them at creation, and fence checks occur under the destination transaction.
- Both link custodians produce `delete_storage_key(**binding: str) -> None`, idempotently missing-safe, alongside existing staged-integrity-key `delete`.

- [ ] Write `test_target_generation_jump_is_not_local_increment`, `test_crash_after_journal_before_canonical_fence_blocks_restart_writes`, `test_tampered_or_missing_receipt_custody_fails_closed`, `test_all_retained_personal_context_states_removed_only_for_bound_profile`, and `test_held_dispatcher_cannot_commit_after_purge`.
  Seed pending/accepted/conflict/retry outbox rows, heads, conflict reviews, projection receipts, link artifacts, canonical proposals/Undo/quarantine, plus other account/dataset Notes/Chat sentinels. Test schema upgrade from version 9, repeat cleanup, keyring deletion failures, and a transaction rollback before the fence is durable.
- [ ] Write `test_delayed_rebaseline_replace_cannot_restore_purged_keys`, `test_delayed_bootstrap_replace_cannot_restore_purged_keys`, `test_cross_process_activation_observes_purge`, and `test_separate_connection_enqueue_cannot_commit_after_fence`. Purge-first schedule: pause the stale worker BEFORE lifecycle/transaction admission, finish purge elsewhere, release and require rejection before `replace`/INSERT. Worker-first schedule: pause INSIDE the held lifecycle guard immediately before `replace`, or inside BEGIN IMMEDIATE after fence SELECT; assert purge waits, release the worker, then finish purge and verify its final sweep/deletion. Never wait for purge to finish while intentionally holding its required lock.
- [ ] Write `test_offline_bootstrap_discovers_pending_journal`, `test_other_selected_server_does_not_hide_terminal_fence`, `test_direct_repository_cannot_bypass_admission`, and `test_unavailable_sync_store_does_not_use_memory_fallback`. Cover a crash after journal but before canonical fence with no server connection and with a different selected account.
- [ ] Write `test_passphrase_receipts_survive_canonical_key_deletion` with the real passphrase backend, canonical bundle and two independent receipt references; delete each in both orders and reopen. Write `test_fabricated_uncommitted_or_mismatched_receipt_cannot_destroy` and `test_control_commit_is_full_before_key_deletion`, inspecting fresh/reused connection configuration before BEGIN and faulting the commit.
- [ ] Write `test_receipt_rename_directory_sync_precedes_journal_commit`, `test_content_key_unlink_directory_sync_precedes_keys_removed`, `test_missing_file_retry_still_syncs_parent`, and `test_key_directory_sync_failure_blocks_destruction_or_ack`. Fault file fsync, rename, directory fsync and unlink independently with the real passphrase path; a failed deletion confirmation cannot advance keys_removed. Add `test_two_retained_bindings_recover_key_cleanup_after_link_sweep` with a crash after source references are gone but before every key deletion; recovery uses the sealed inventory, never guesses or regenerates keys.
- [ ] Write `test_held_interview_save_cannot_recreate_draft`, `test_interview_session_keys_deleted_before_ack`, `test_legacy_draft_without_owner_proof_blocks_ack`, and `test_other_profile_drafts_survive_purge`. Include durable and in-memory drafts, cleanup-pending sessions and key-deletion failure.
- [ ] Run RED: `python -m pytest -o addopts='' -p pytest_asyncio.plugin Tests/Personal_Context/test_purge_cleanup.py Tests/Personal_Context/test_purge_lifecycle.py Tests/Personal_Context/test_purge_interview_cleanup.py Tests/Personal_Context/test_purge_key_durability.py Tests/Sync_Interop/test_personal_context_purge_state.py -q`. Expected: fail for absent owner admission/journal/fence/cleanup methods.
- [ ] Implement the sealed control receipt specified in ADR-190 using domain-separated protector references and existing crypto serialization. Protect custody, commit journal, then durably fence canonical metadata before deleting anything. Never recover with `load_or_create`. A failed custody/journal admission leaves content intact and emits no ACK. An existing journal that cannot authenticate closes admission without interpreting it as deletion authority.
- [ ] Replace passphrase publication with existing checked atomic private-file publication (file fsync, rename, pinned parent fsync); make canonical, receipt and draft file-key deletion use checked durable unlink. A missing-file retry still fsyncs its parent before confirmation. If custody directories are newly created, synchronize their publication in their parents before using them. Reject unsupported/unverified platform durability and surface attention-required; do not claim SQLite FULL covers secret-file persistence. Do not mark deletion confirmed on sync failure.
- [ ] After initial journal/fence admission, enumerate canonical/draft/retained-binding custody targets under exclusive admission, authenticate ownership and commit the complete sealed inventory before any destructive sweep. `complete_personal_context_purge_inventory` only transitions received/incomplete to received/complete for the exact receipt. Once complete, target identities cannot change; `advance_personal_context_purge` allows same-phase authenticated updates only for monotonic false-to-true deletion confirmations or bounded attention codes. Keep those content-free references through cleanup/restart and terminal retention; remove no owner's last recovery reference before its durable inventory exists. Ambiguous ownership stays fenced/pending, with no destruction or ACK.
- [ ] Add a forward SyncState migration (version 9 to 10) for sealed journal plus minimal owner/exact-binding fence/index metadata; first admission commits journal and Sync fence atomically. CAS phase changes against full identity. Before each control BEGIN on every participating connection, set and read back `PRAGMA synchronous=FULL` outside a transaction; failure blocks admission/phase advancement. Apply the same durability requirement to canonical fences/destructive commits. Retain terminal fences and sealed receipts, not link payloads. Canonical schema gains its versioned fence using the existing version 8 to 9 migration.
- [ ] Add database-level INSERT/UPDATE guards for profile-bound Sync content/link/outbox/head/review/projection rows once fenced, including destination changes and all retained workspaces. Fence check and content write use an explicit `BEGIN IMMEDIATE` before any SELECT; do not rely on `with connection`. Keep exact-owner cleanup deletes possible. New code rejects unknown newer schemas; version 9 code does not, so a version bump alone is not downgrade protection. Run actual baseline code against migrated databases, including an already-open connection, and prove triggers block resurrection. Rollout requires stopping/upgrading old processes; old in-memory/provider/key-custody owners that do not cooperate cannot be fenced retroactively.
- [ ] Implement canonical cleanup of `_PROFILE_CONTENT_TABLES`: `encrypted_outbox`, `local_runtime_policy`, `local_scope_bindings`, `local_unlinked_scopes`, `local_undo`, `local_record_links`, `object_heads`, `encrypted_objects`, `quarantine`. Include first-link recovery artifacts through their existing owner. Set destroyed state and exact authenticated target generation, not local-removal increment. Re-verify the committed journal at the destructive service boundary; corrupt/missing/uncommitted decisions cannot authorize deletion.
- [ ] Add versioned draft owner/profile/generation metadata and a persistent draft fence; enumerate all bound draft rows and session key references, delete each via its owner, retry cleanup-pending keys, and clear bound in-memory drafts. Legacy rows currently lack profile metadata: bind only with authoritative installation/profile provenance, never infer ownership from ciphertext or a filename alone. An ambiguous legacy row keeps admission fenced and ACK pending for explicit resolution. No unscoped filesystem glob or deletion of another profile's drafts.
- [ ] Implement Sync cleanup across all states/workspaces for the exact bound profile/Personal Context dataset and any authenticated retained bindings for that same purged profile. If another binding/custody cannot be proven or cleared, leave cleanup pending and do not ACK. Sweep relevant `sync_v2_local_outbox`, `sync_v2_remote_heads`, `sync_v2_conflict_reviews`, `sync_v2_source_projection_receipts`, and content-bearing Personal Context link/retry artifacts; leave general cursors and unrelated domain data unchanged.
- [ ] Route `_mutation`, reads/context admission, creation/Start Fresh, first-link/rebaseline, canonical bootstrap recovery, draft save/load, custodian activation/deletion and dispatcher staging through shared owner admission. Hold the guard through each key activation (`replace`/`load_or_create`) and its fence recheck, including writes performed after a SQLite commit. Purge acquires the same guard; no stale activation can run after cleanup. Resolve the fixed durable registry before lazy bootstrap, across every binding for the owner; the app's `:memory:` SyncState fallback is not valid privacy-admission evidence. Missing/inaccessible registry fails closed in app and standalone production bootstrap, with no network and no fresh profile.
- [ ] Add idempotent deletion of staged integrity and dataset storage keys, canonical protector material, and binding-local cached key/dispatcher references. Retry deletion failures without reopening/recreating content. Control-only journal material and unrelated global wrapping/account keys remain. Checkpoint/secure-delete through existing private SQLite owners; do not promise memory zeroization or physical erasure of external backups.
- [ ] Run GREEN: RED command plus `python -m pytest -o addopts='' -p pytest_asyncio.plugin Tests/Personal_Context/test_key_protector.py Tests/Utils/test_private_paths.py Tests/Personal_Context/test_profile_link_key_custody.py Tests/Personal_Context/test_repository.py Tests/Sync_Interop/test_personal_context_dispatcher.py -q`. Expected: selected tests pass, no stale enqueue, private-path regression or unrelated-data loss.
- [ ] Review and commit explicit verified scope: `feat(personal-context): journal and fence local purge cleanup (TASK-33000)`; update plan/Backlog evidence.

## Stage 3: Cleanup-before-ACK Recovery and Settings Action

**Goal:** Compose the control path and actual provider-send fences, with explicit post-journal recovery after key/activation loss.
**Success Criteria:** Authenticated journal recovery needs no refetch; ACK follows every cleanup owner and key deletion; startup is local-only; Removed/Locked recovery does not claim missing pre-journal keys can be restored.
**Tests:** Per-boundary restart injection, lost/mismatched ACK, empty has-more pagination, held context/dispatch completion, mounted worker lifetime tests.
**Status:** In Progress

TASK-33000.22 implements the existing lifecycle's real pinned shared OS lease,
without a new store/dependency or SQL across the caller body. Initial lease
and existing lifecycle qualification: 66 passed in 38.11s, 96% scoped lifecycle
coverage; 11 existing actual-owner/cold-import checks passed in 51.66s. Additional
terminal/public shared-recheck tests are now included in the frozen final run.
One independent review found two cancellation settlement gaps; both reproduced
in RED and fixed with context-copied executor Futures and cancellation precedence.
The task-specific plan records qualification and native fixture limits.
This is not yet actual root/retry/child/Console/interview dispatch integration.
Current-canonical snapshot authority, complete transport/stream closure,
control-only coordinator/ACK, Settings and peer/rollout gates remain open;
Stage 2 concrete native custody provenance is still unproved.

TASK-33000.22 source `6e07cac1de`, tracking closeout `f3cdc6ee79`.
TASK-33000.23 now qualifies immutable owner/generation references emitted by
actual authorized canonical views and copied into snapshots. Genuine repository
sync/async dispatch checks current active metadata, manifest and recorded custody
under the shared lifecycle lease, with existing-only read-only SQL closed before
the caller body. A reviewed schema-downgrade gap is reproduced and refuses exact
non-current schemas without migration. Canceled identity workers settle before
lease release. Frozen 116 targeted passes in 240.32s; no new touched-scope
Ruff/Bandit findings. Actual provider/root/retry/child/Console/interview wiring,
current policy freshness, transport closure and coordinator/ACK/UI remain open.

TASK-33000.24 now qualifies actual adaptive interview egress. Production launch
injects its genuine canonical repository, and the coordinator captures the
already-pinned draft owner/generation with turns/eligible records. The configured
provider refuses unbound, untyped, foreign, stale and fenced requests before its
direct synchronous call. The existing shared dispatch lease encloses call,
parsing/validation and returned-response closure, with canonical/control SQL
closed first. Fixed questionnaires remain local. An adapter-error passthrough
privacy gap is reproduced and bounded at this external-call boundary. One scoped
review found no runtime blocker; its answered-request suggestion is qualified
through genuine local removal without rebinding or a second provider call.
The six-module regression suite passes 136 tests in 198.67s, followed by all
twenty dispatch cases in 60.38s after the test-only addition; runtime hashes are
unchanged. No new touched-scope Ruff/Bandit findings. Root/retry/child/Console
integration, policy freshness, their transport closure, control-only recovery/
ACK, Settings, genuine HTTP peer and native custody/rollout gates remain open.
Stage 2 and Stage 3 stay In Progress; ordinary ongoing Sync stays v0.

TASK-33000.25 source `71056c66dc99aefabf84891a7fd6e683fd02fa08` now qualifies
actual AgentService root/retry/child attempts and production Console agent
composition. Captured typed references travel beside blocks; original retained
child identity cannot be overwritten by standalone retention or a new parent.
Genuine canonical shared admission spans SDK invocation, parsing and physical
stream/HTTP/generic worker/response-close settlement. No SQL/exclusive guard
spans I/O, and admission releases before tools/nested dispatch. A scoped review
found concurrent generator-close failure recorded as complete; direct/tools
real-owner RED/GREEN proves worker-unwind retry through actual finalization.
Frozen affected qualification: 772 passed/553.71s; touched executable coverage
238/264 (90.2%), thirteen Python hashes match final static evidence. No new
Ruff/Bandit findings; compile/AST/range formatting and whitespace clean.
The inherited invalid-escape warning remains. Descriptor sentinel growth234
is attributed, not suppressed: shared726 scope shows growth152, principally
retained disposable AgentRuns/Workspace DBs; unchanged BASE repeats growth18
in three representative tests, unreclaimed by GC. TASK-33000.26 qualifies that
explicit fixture/finite-worker retirement in the checkpoint below.
Direct non-agent Console/prebuilt request admission and physical cancellation,
current policy freshness, control-only recovery/cleanup-before-ACK, Settings,
concrete native custody and actual HTTP peer/rollout proof remain open.

TASK-33000.26 source `0dad722a5fda850f2a5525c464388a17e2f666e1` closes the actual
finite Console ledger create/snapshot and personal-context preview handle gaps
through existing owning APIs. Preview workers remain retained across waiter
cancellation. Explicit test owners observe original constructors and exact
cross-turn fleet threads, join before safe creator retirement, preserve native
borrowers/foreign/failed-join owners, and report all cleanup failures. Review
reproduced both cleanup short-circuit and callback-return/native-retirement
races; genuine controls now cover them and Workspace preservation. Additional
caller/Notes fixtures and native observers close/capture at actual boundaries.
Frozen current qualification:852 passed/654.29s, no native teardown errors,
22 Python hashes unchanged and matching final/pre/post-commit static reports.
Default descriptor sentinel unchanged:14 -> 20,growth6 versus234; no warning
filter, forced foreign close or GC workaround. Changed controller executable
coverage4/4 (100%), not repository coverage. Fourteen-file Ruff236/236,
runtimeBandit16/16 and testBandit0/0 (B101 tests only),new0/errors0; compile/AST,
new-file/changed-range formatting and whitespace clean. Review cleared/closed;
child Done/all four ACs checked. No push/PR/merge or full-parity claim.
TASK-33000.27 source `e27120363e` closes accepted-before-provider cancellation:
retain the actual ledger worker/native retirement, authenticate exact-task Stop,
keep unexpected cancellation recoverable with the same durable IDs, and use
guarded Discard without resuming later queue work. Unknown CAS/dispatch outcomes
remain conservative; committed Discard releases activity before view callbacks.
TASK-33000.29 source `15219ffdc6` captures original serialized settings/roleplay
writer database owners and retires newly operation-owned handles on that worker,
preserving borrowed/custom/memory and frozen-old-source contracts. TASK-33000.28
source `862030aba7` adopts exact opt-in test creator/controller ownership and
attempts all started test joins before reporting cleanup failures. No foreign
close or descriptor/GC workaround. TASK-33000.30 source `92ca134a9b` restores
the exact structural census: staged reconstruction remains canonically visible;
immutable tuple evidence pins the actual sink and scope-aware binding, not only
producer spelling. Implicit import/function/exception/pattern rebinding refuses.

Final frozen split qualification: structural116 passed/777.23s, runtime/native
1,116 passed/765.11s; both exit0, inherited syntax warnings3 and1. Seventeen
changed Python hashes match both frozen and pre/post-commit static reports.
Native teardown errors0; unchanged FD sentinel14 to23/growth9 versus285.
Changed executable runtime coverage132/144 (91.7%), not repository coverage.
Ruff374/374, runtime Bandit29/29, tests8/8 (B101 tests only), new0/errors0;
AST/compile, scoped formatting and whitespace clean. Reviewed units close via
official Backlog records; ordinary local commits only, no push/PR/merge.

TASK-33000.31 prerequisite correction on immutable `53b69077625d5bdb4b13d49a1fd194fc94186d30`:
independent whole-package caller review finds no automatic non-agent direct or
prebuilt producer. Disposable Context snapshot consumers render/export/estimate;
live automatic injection enters the first-request AgentConfig and existing
AgentService canonical lease. Absence of a typed prepared field is not evidence
of lost authority. Six existing producer controls pass (38.61s, one inherited
warning); no copied-preview or missing-API RED, runtime changes, or direct-path
qualification. .31 stays To Do with original ACs open pending a genuine producer.
Separately issued HTTP fallback still shares one outer agent lease; its exact
per-request admission contract remains open, not proven post-purge stale egress.
Preserve context-free preview/auxiliary flows and do not add automatic injection.
TASK-33000.32 now tracks actual captured local policy/binding freshness under
the existing canonical admission; its focused plan is
`2026-10-03-personal-context-dispatch-policy.md`. Record privacy/expiry,
control-only Removed/Locked recovery, cleanup-before-
ACK, canonical F9 Settings, actual HTTP peer and native custody/rollout evidence
remain required. Parent Stages2/3 stay In Progress, Stage4 Not Started; ordinary
ongoing Sync stays v0. No full parity/purge/erasure/platform guarantee.

TASK-33000.32 Done/all4ACs officially verified; source commit
`c88f22a99dce43bd4c11ebdc6ac42eeb3394ba72`. Capture exact local
global/scope policy and selected workspace binding revisions in the original
dispatch reference, authenticate current pointers/heads/envelopes and selected
Scope under the existing read admission, and close SQL before provider work.
Owner-only automatic sends refuse; explicit interview owner-only consent and
context-free sends remain separate. Split targeted proof covers174 unique cases:
final changed three modules56 passed351.73s,118 other cases retain unchanged
passing inputs from the earlier run. Initial170-pass/one-failure run is preserved;
its interview startup deadline was repaired with an event/future handshake, not
a runtime or FD-threshold workaround. Four runtime hashes and other seven test
modules never changed between these runs. Final14-file custody, AST/compile,
scoped formatting and whitespace match; Ruff57/65, runtimeBandit21/21,
tests0/0 B101-excluded, new0/errors0, changedexec68/73 (93.15%). Independent
runtime and final test-only reviews found no narrow blockers. These numbers do
not qualify record privacy/expiry, separate HTTP fallback, recovery/ACK/UI/peer,
native rollout, whole-project coverage or global leak freedom. Parent stays open.

Postcommit14-file qualification custody and ten touched-Python static report
match final tested bytes; ordinary local source and tracking commits only,
no hook bypass/push/PR/merge. No required test/reviewer remains running. Next
actual send-boundary gate is captured record privacy/expiry freshness; separate
HTTP fallback admission and the recorded recovery/ACK/Settings/peer/native
rollout gates remain mandatory. Do not revive the unsupported .31 ingress.

TASK-33000.33 qualifies automatic selected-record freshness against immutable
BASE `2ec045354701e5bdf224485ccfd625e305be4276`. Original serializer captures
exact record/version/scope/expiry only on actual whole-record selection; current
heads, encrypted typed eligibility and final sync/async expiry are rechecked
under original admission. Unselected edits/expiry do not invalidate the block.
Frozen eleven-module run194 passed1177.14s, one inherited SyntaxWarning; separate
reviewer controls2 passed33.41s,196 unique cases across two passing runs.
Main changedexec59/61=96.72%; eight touched Python files compile/AST/format clean,
Ruff8/11 and runtimeBandit13/13 current/BASE, tests0/0 B101-excluded, new0/errors0.
Runtime review no blocker; both final test gaps resolved, reviewers closed.
Source/task commit `fd71211f7d9e307d19ca3b93edb2f7a1b4faa56a`; postcommit
nineteen-input custody and eight-file static equality verified. Automatic
record unit closes with official Done/readback; parent stays open.

Original adaptive interview coordinator/configured-provider probe separately
proved provider contact after its captured record became USER_ONLY (one actual
negative failed, unchanged explicit-consent positive passed). This is not fixed
by automatic record authority and must not be gated on automatic enablement.
Separate HTTP fallback, recovery, cleanup-before-ACK, F9 Settings, actual peer
and native rollout remain required; .31 remains unsupported/To Do, Sync v0.
No complete purge/parity/erasure/platform/global-leak or full-suite guarantee.

TASK-33000.34 closes that original adaptive interview stale-record gate against
BASE `844643770aac6df28f647cf6b656afd8d13cf677`. Original coordinator pins exact
selected scope/version/binding and record/version/scope/expiry to the original
draft owner/generation. Configured provider rejects incomplete or mismatched
source authority before serialization/contact; same original canonical read
authenticates current scope/binding/typed selected records, with final expiry
and existing SQL-free dispatch lifetime. Explicit consent remains independent
of automatic enablement; automatic device-only semantics are unchanged.
Corrected genuine BASE RED10failed/3positivepassed140.33s; qualified252unique
cases across preserved split runs, not one252pass run. Final reviewed7cases
53.62s; current30-input custody verified. Five runtime bytes unchanged between
runs; passing changedexec56/58=96.55%, two defensive scope refusal branches
unexercised. Ten-file compile/AST/scopedformat clean; Ruff16/19,
runtimeBandit17/17, tests2/2 B101assertion-only, new0/errors0. Independent
plan/runtime/test reviews complete; test ordering/held/source-selection gaps
repaired and verified. Source `acf5e5661b369ac344a768e75af223bb73e636f4` committed
normally; postcommit custody/static equality confirmed. Child Done/all5ACs;
parent stays In Progress and Stages2/3 In Progress, Stage4 Not Started.
Preserve bulk preparation and native SQLite readiness/lifecycle setup failures;
later isolated passing cases are not proof those availability incidents fixed.
No native guard/deadline/backend relaxation or numerical FD/global-leak claim.
Next genuine gate: per-physical llama HTTP fallback freshness/admission under
the original AgentService/gateway. Existing outer lease protects cooperating
purge drain; fresh trace admission alone does not prove canonical fallback
freshness. Do not infer a postpurge escape or manufacture unsupported .31
ingress. Recovery/ACK/F9/actual-peer/native rollout and full parity remain open.

TASK-33000.35 qualifies the original AgentService -> adapter -> gateway actual
llama HTTP freshness boundary against BASE `83231983b7d76db6c2b41ccc76e18158af844b9c`.
The accepted per-request contract is preserved: original sync preparation
ownership hands off once to a fresh canonical async lease per explicit physical
stream/completion attempt, retained through actual response close and released
before fallback. Original references are not resampled; dead/foreign/unknown
copied context refuses. Identity work settles off-loop on its SQL creator and
the final automatic-work check follows awaited admission. Ordinary completion
now attaches existing owned cleanup before body consumption, preserving client
auth/cookies/hooks/redirects; sensitive logging behavior is unchanged.
Original expiry RED2failed1positivepassed30.71s and ordinary first/fallback EOF
cancellation RED2failed20.50s are preserved. Frozen fresh31passed245.30s,
consumers102passed629.78s and gateway75passed13.54s qualify208 unique scoped
cases across three runs, not one run; current35-input hashes match all reports.
Passing-only changedexec111/125=88.8%: repository65/65, gateway46/60; fourteen
reindented legacy usage/thinking lines remain uncovered. Five-file static
Ruff62/63, runtimeBandit17/17, tests0/0 B101assertion-only, new0/errors0, AST/
compile/scopedformat/whitespace clean. Whole-plan and scoped runtime reviews
approved; four test-review gaps were repaired and ten controls passed before
final frozen qualification. Volta final evidence/custody Approved with no
actionable discrepancy; all reviewers closed. Normal nine-file source commit
`7f9dc4adbeacb2cd77fd6edf2c24ad966652c5dd`; postcommit35-input custody/five-file
static exactly match qualifying evidence, BASE..HEAD whitespace clean. Child
completion and parent-open readback accompany the tracking-only closeout.
Preserve24passed+2teardownerrors,27passed+1snapshot setup error (historical
swallowed cause unavailable) and interrupted exit130 as unqualified artifacts.
No production deadline/native guard relaxed; no global availability/leak,
hidden SDK/internal HTTP-hop, full-suite, actual-peer or full-parity claim.
Parent Stages2/3 stay In Progress,4 Not Started; .31 unsupported/To Do, Syncv0.
Next required gate is authenticated control-only recovery composition and
cleanup-before-ACK, followed by actual F9 worker/action and peer/native rollout.

TASK-33000.36 qualifies the explicit post-cleanup ACK transport from the original
committed journal rather than deleted mutable links. Genuine lifecycle/receipt
protector/fixed-registry custodian admission and captured source identities are
required before worker proof reads and after each await. Original exact cursor,
adapter1, idempotency key and journal applied_at use the existing wire/echo checks;
no content-key access, refetch, bootstrap, ordinary Sync, mutable-link recreation
or local acknowledged-phase publication. Creator-owned native verification
settles repeated cancellation; no SQL/exclusive purge guard spans HTTP.
Original cleanup-to-raw-ACK missing-link RED is retained separately from feature
absence and synthetic unsupported-construction/source-binding conformance RED.
The latter six negatives reproduced a construction gap missed in the initial
runtime review, then the narrow typed/custodian repair and actual positives
passed. Whole-plan/runtime/test repair scopes are independently approved.
Final49fresh644.27s,144transport25.34s,27originalowners290.59s and163proof47.16s
qualify383 unique cases across four runs, all38 input hashes frozen/current,
no pytest warnings/errors/failures/skips. Passing-only changed executable
coverage67/69=97.1%; mid-sync peer-capture revision failure and defensive
post-proof applied_at mismatch raises are uncovered, not exercised claims.
Ruff13/13 inherited, runtime Bandit0/0, tests0/0 B101assertion-only, new0/errors0,
AST/compile/touched-format/whitespace clean. Erdos final evidence/custody Approved
with no actionable discrepancies; normal six-file source commit
`a0719048f810ad5b9f99f159bea64ea761839c9c`, postcommit38-input custody/static
equality and BASE..HEAD whitespace verified. Official child Done/all5AC and
parent In Progress/AC1-6open7checked readbacks accompany the tracking closeout.
Earlier43/144 partial reports and
interrupted15-owner exit1/tmpstash setup failure remain unqualified for closeout.
This is not production recovery composition or complete purge/parity: parent
Stages2/3 In Progress,4 Not Started; coordinator/ACK-phase persistence, F9,
actual peer and concrete native custody/rollout gates remain required. Syncv0,
.31 unsupported/To Do, no full suite/global leak/hidden-hop/native adoption claim.

TASK-33000.37 composes the receive-only coordinator around the original cleanup
and committed ACK owners, including local-only authenticated status discovery
and original FULL acknowledged-phase publication. Exact original collaborator
identities and peer selection are rechecked around every await and destructive
boundary; finite native work settles repeated cancellation. A genuine
selection-revision race after receipt sealing/opening/native write acquisition
was reproduced and repaired with an optional pure original-state write veto,
without resolving credentials/custody/other SQL under that write transaction.
Whole-plan, amendment, runtime and focused test repair reviews are approved.
Final selected 44/49/27/144/163/84 cases qualify 511 unique tests across six runs,
not one invocation. Common 47 input hashes match before/after/current, with a
separate 48th scoped-driver hash for transport/proof/state; their earlier
unimported-module coverage warnings remain unqualified diagnostic reports.
Passing-only changed executable coverage 186/199 (93.5%); thirteen uncovered
lines are enumerated in the child plan, not blanket exercised claims. Static
Ruff3/5 inherited, runtime Bandit4/4, tests0/0 assertion-only B101 exclusion,
new0/errors0; compile/AST/touched-format/whitespace clean. Tesla final evidence/
custody review Approved with no discrepancies; normal seven-file source commit
`4b0cb6c112089f1abe3c1e9fb22c466ed66be716` completed. Post-source common/
supplemental input custody and static reports exactly match qualification;
BASE-to-HEAD whitespace clean. Child completion and parent-open official
readbacks accompany the tracking-only closeout. No production app
factory, canonical F9 action, native custody or actual-peer rollout proof is
implied; Stages2/3 remain In Progress and4 Not Started, Syncv0/.31 unchanged.
Next app composition has its own reviewed plan TASK-33000.38 and remains
planning-only until this dependency closes.

TASK-33000.38 has now executed that reviewed plan on dependency tracking BASE
`0f5651d629de646dd5063c84b9fc1444389e82b6`. Installation-first discovery shares
the original protected durable state before real Sync constructors; a separate
keyless control factory checks authenticated receipt/live-custody binding and
original source currentness. Foreign/corrupt discovery additionally vetoes the
ordinary getter, including cached and explicit-retry paths. Complete unmounted
constructor tests observe actual ordering and creator-native retirement, with
credential/content/client attempts ledgered. Runtime and focused test reviews
Approved after reproduced repairs. Four named frozen targeted runs qualify 342
unique cases (47/81/81/133), no errors/failures/skips/warnings; all 71 input hashes
match before/after/current. Passing-only changed executable coverage156/173
(90.2%); 17 uncovered lines are enumerated in the child plan. Nine-file static
checks introduce no BASE-relative Ruff/Bandit findings; changed format and
whitespace clean. Normal 13-file source commit
`d8d06e712aca9f8be55229f04fe552b8f3e84805` is verified with unchanged post-source
input custody/static and BASE-to-HEAD whitespace. Tracking-only child Done/all
five criteria and parent-open readbacks accompany the closeout; no runtime/test
changes there. The next unit is canonical F9 Check/Finish integration and finite
worker visit/server/account guards, not ordinary runtime restoration.
Canonical F9 actions, actual-peer/native custody and rollout gates remain open.

TASK-33000.39 now qualifies the local canonical F9 Check/Finish unit on BASE
`34284d056231f6372b3b636502992b6529daa27d`. Journal-first bounded recovery controls
precede profile early returns and suppress stale content/mutations. Existing
independent link integrity is required for pre-journal Check; pending/terminal
receipt recovery does not need deleted content keys. Finite app-owned workers
retain original peer/app-source vetoes throughout native and HTTP boundaries,
suppress stale publication and retire exact cancelled/covered/remounted visits.
Independent source/test review Approved after five reproduced repairs; narrow
test-only review Approved the actual HTTP boundary observation correction.
Five fresh named groups419 unique passes (54/47/81/93/144), no failures/errors/
skips/warnings, one prior-visual deselection; all163 frozen inputs match current
bytes after normal thirteen-file source commit
`bad18cbc5744bc05642954df5205b13959493ddc`. Eleven static source/test hashes match;
new Ruff/Bandit findings0, changed executable coverage340/366=92.9%,26 explicit
gaps in the child plan/task. Earlier failed/interrupted/warning reports retained.
Child Done/all5 officially confirmed; this parent checkpoint is metadata only.
Stages2/3 remain In Progress and4 Not Started, parent criteria1-6 open,7 checked.
Concrete native custody, real authenticated HTTP peer, old-process stop/upgrade,
retained canaries and honest rollout remain mandatory; .31 unsupported/ToDo and
ordinary Syncv0 unchanged. The clean recorded server reference is local/unpushed,
not server dev. Its existing unit harness replaces activation and HTTP helper
replaces auth; neither is actual-peer proof. Reuse isolated AuthNZ/database
fixtures and original signed purge/relay/pull/ACK owners for the next gate.
No native live F9/OS keyring/Windows, physical erasure, global/fullsuite/full
parity, push/PR/merge or manual Git housekeeping claim.

**Files:**
- Create: `tldw_chatbook/Personal_Context/purge_service.py` (receive/recovery orchestration).
- Modify: `tldw_chatbook/app.py`, `tldw_chatbook/Sync_Interop/local_first_sync_service.py` (composition and ordinary runtime fence checks only).
- Modify: `tldw_chatbook/Widgets/Settings_Widgets/personal_context_panel.py` (existing Settings actions/states).
- Modify: `tldw_chatbook/Personal_Context/context_service.py`, `tldw_chatbook/Personal_Context/lifecycle.py` (the lifecycle module is created in Stage 2; captured snapshot owner/generation).
- Modify: `tldw_chatbook/Personal_Context/interview_provider.py`, `tldw_chatbook/Personal_Context/interview_coordinator.py`, `tldw_chatbook/Personal_Context/interview_launch.py` (adaptive interview owner/generation and direct synchronous provider admission).
- Modify: `tldw_chatbook/Agents/agent_models.py`, `tldw_chatbook/Agents/agent_service.py` (root/retry/child actual dispatch admission).
- Modify: `tldw_chatbook/Chat/console_agent_bridge.py`, `tldw_chatbook/Chat/console_chat_controller.py`, `tldw_chatbook/Chat/console_provider_gateway.py` (prebuilt snapshots and actual Console dispatch).
- Test, create: `Tests/Personal_Context/test_purge_service.py`, `Tests/UI/test_personal_context_purge_app_flow.py`.
- Test, create: `Tests/Agents/test_personal_context_purge_dispatch.py`, `Tests/Chat/test_personal_context_purge_dispatch.py`.
- Test, create: `Tests/Personal_Context/test_purge_interview_dispatch.py`.
- Test, modify: `Tests/UI/test_settings_personal_context.py`.

**Interfaces:**
- Consumes Stages 1-2 owner APIs. `PersonalContextPurgeService` receives canonical service, draft owner, ServerSyncService, durable SyncState repository, lifecycle owner, journal verifier, link custodian, receipt protector, immutable binding, and an owner-scoped app runtime invalidator covering retained bindings.
- Produces async `check_server_deletion() -> PersonalContextPurgeResult`, async `resume() -> PersonalContextPurgeResult`, and local-only `recover_local_fence() -> PersonalContextPurgeResult`. `resume` uses the authenticated journal and never needs deleted canonical keys or a new barrier fetch.
- App produces `_run_personal_context_purge_check() -> None` (async) and a small composition factory separate from `_load_personal_context_sync_runtime`. Panel button IDs: `personal-context-check-server-deletion` and `personal-context-finish-server-deletion`.
- Context snapshots and agent configs carry an immutable owner/generation dispatch reference alongside the serialized block; child configs copy both. `PersonalContextLifecycle.dispatch(owner: PersonalContextOwner, *, generation: int) -> AsyncContextManager[None]` acquires a cross-process read lease off the event loop, authenticates admission, and retains it through the actual provider attempt/stream lifetime (finally releases on error/cancellation after transport closure). Purge's exclusive mutation guard waits for these admitted requests to drain before durable admission/cleanup; a bounded timeout returns retry-required, no ACK. Prove shared/exclusive semantics on each supported locking backend; unavailable semantics fail closed, not a process-local fallback. Never hold a SQLite transaction or the exclusive mutation guard across network awaits. New requests/retries/children must acquire fresh leases; already-sent provider context cannot be recalled.
- `PersonalContextLifecycle.dispatch_sync(owner: PersonalContextOwner, *, generation: int) -> ContextManager[None]` implements the same read-lease/admission contract for the existing synchronous interview worker. `InterviewProviderRequest` carries captured owner/generation with turns/records; `ConfiguredModelQuestionProvider.next_question` requires this lease around its direct `_call`, and coordinator/launch inject the same lifecycle owner. No conversion to async solely for this change. Release provider leases before tools, retries, nested dispatch or profile mutation; never upgrade them.

- [ ] Write `test_ack_only_after_all_owners_and_key_deletions`, `test_restart_at_every_phase_recovers_without_refetch`, `test_lost_ack_retries_original_cursor_and_parameters`, `test_empty_has_more_page_remains_retryable`, `test_no_barrier_does_not_delete_local_profile`, and `test_stale_context_cannot_send_after_purge`.
  Inject faults before/after journal, canonical fence/removal, Sync removal, each key deletion, keys-removed journal, network ACK, and acknowledged commit. Assert zero ACK until successful cleanup, stable `applied_at`/idempotency/cursor on retry, and no ordinary push, bootstrap, fresh-profile creation, or cursor advance.
- [ ] Write `test_held_root_retry_and_child_requests_reject_purged_snapshot`, `test_console_provider_send_rechecks_captured_generation`, `test_purge_waits_for_admitted_provider_lease`, and `test_cancelled_stream_releases_dispatch_lease`. Pause the real dispatch path before lease acquisition, purge, then release; require zero provider calls. Separately hold an admitted request and assert purge cannot declare cleanup/ACK until it drains. Exercise cross-instance/process lease behavior and timeout, not only app cache invalidation. Reject a nonempty profile block without its owner/generation reference.
- [ ] Write `test_held_adaptive_interview_send_rejects_purged_request`, `test_purge_waits_for_admitted_adaptive_interview`, and `test_adaptive_provider_failure_releases_read_lease`. Capture turns/records and pause before direct provider admission, purge, release and assert no `_call`; worker-first admission must drain before purge succeeds. Draft save/load fences alone do not prove interview egress safety.
- [ ] Run RED: `python -m pytest -o addopts='' -p pytest_asyncio.plugin Tests/Personal_Context/test_purge_service.py -q`. Expected: fail on absent coordinator.
- [ ] Implement bounded control pull (at most four pages per explicit action; empty `has_more=True` or no progress is `retry_required`). Validate before journal admission. Acquire exclusive owner admission before journal/fence creation; resume phases idempotently, including independent draft cleanup. Repeat key cleanup after interrupted phase commits; persist `keys_removed` only after all owners succeed, release the exclusive guard, then send the exact ACK. Mismatched ACK contents are not success. Terminal fences stay closed.
- [ ] Compose recovery without ordinary runtime loading, active continuity proof, first-link repair, or `sync_once`. Startup discovers and authenticates pending/terminal local entries by installation path before profile/agent/dispatcher admission; no network. Update actual repeated `AgentService` calls, retries, child configs, Console gateway/prebuilt snapshots AND adaptive interview direct `_call` to enforce dispatch leases, not just snapshot building or cache invalidation. Invalidate bound caches without deleting unrelated Notes/Chat history.
- [x] Write mounted tests `test_ready_removed_locked_states_expose_control_action`, `test_removed_without_journal_reports_missing_integrity_key_without_ack`, `test_pending_purge_disables_start_fresh_and_link`, `test_server_switch_drops_stale_completion`, and `test_unmounted_panel_drops_stale_completion`. Drive actual buttons/worker completion, not source-string assertions. Distinguish post-journal Finish from unsupported pre-journal Removed recovery.
- [x] Implement token-backed Settings actions before Locked/Removed early returns. Show "Check server deletion" only with an exact link and an available existing integrity key (or approved unlock); show "Finish server deletion" for authenticated pending recovery. Pre-journal Removed shows bounded attention-required status, no ACK and no automatic key recreation. Run HTTP/keyring work in existing workers, capture visit/server/principal identity, suppress stale callbacks; cancellation cannot undo a durable fence.
- [ ] Run GREEN: RED command plus `python -m pytest -o addopts='' -p pytest_asyncio.plugin Tests/Personal_Context/test_purge_interview_dispatch.py Tests/Agents/test_personal_context_purge_dispatch.py Tests/Chat/test_personal_context_purge_dispatch.py Tests/UI/test_personal_context_purge_app_flow.py Tests/UI/test_settings_personal_context.py -q`. Expected: selected coordinator/dispatch/UI tests pass, including the actual post-journal action after profile-key deletion.
- [ ] Review and commit explicit scope: `feat(personal-context): recover purge through Settings before ack (TASK-33000)`; update plan/Backlog evidence.

## Stage 4: Cross-Peer Evidence and Honest Rollout

**Goal:** Prove the actual server/client control contract and retained-content cleanup, and document the limited milestone.
**Success Criteria:** Real authenticated HTTP transport succeeds against the recorded server commit; privacy/isolation tests pass; ongoing sync is still documented/gated as v0; residual coverage is stated.
**Tests:** Server-generated barrier/ACK over HTTP, archived/activation-loss paths, retained encrypted canaries, mounted Settings at narrow/normal widths, focused regressions and security checks.
**Status:** In Progress

TASK-33000.40 qualifies the bounded authenticated HTTP checkpoint: actual14 has
13 passing tests in 133.49s (three HTTP cases and ten harness controls), no skips
or teardown errors, against original server `d47a545c4be1d282cab3d0fcb9f64380ace0d0d0`
and Chatbook `311de5b6b95e65da596df8e31f0c871301e73819`. Original AuthNZ startup,
peer provenance, private expanded imports, reference tracked/ignored isolation,
and owned process/database/container teardown pass. The real normal, archived
v0/no-activation, and duplicate/lost-ACK paths assert cleanup before exact durable
adapter-1 purge ACK, no key/profile recreation and unchanged seeded ordinary
cursors. Approved TASK-33000.43's independent account-auth probe is committed
as `55c4c3c06c` and closed at `311de5b6b9`; 42 focused tests and four original
provider-guard controls pass. Actual non-admin authentication now succeeds,
without granting diagnostic privileges or bypassing cached provider guards.
Separately approved TASK-33000.41/.42 restore existing v0 readiness and null-only
bootstrap compatibility, not ongoing sync. This is partial genuine link/custody
setup, not full/failed convergence or prior-v1 activation-loss. Five focused
modules pass 231 cases with three named absent-peer skips in 470.20s; the final
identity assertion in that skipped case is qualified by actual14 and the fresh
final harness run (10 passed, three named skips, 2.00s), not by those skips.
Scoped Ruff/format/compile/Bandit introduce no findings; independent reviews
closed the bounded harness findings. Final test/host SHA256 values:
`1471404cd0f7810f1cfebea24178c5948efb1839188129723522d00385cd24ac` and
`40ed303ca138fa54d897bd93b2b5abda41b38b2980f02d67e145c36ace1a66f0`.
Logs: `/private/tmp/chatbook-purge-interop-real-14.log` and
`/private/tmp/chatbook-purge-interop-focused-02.log`.
TASK-33000.40's three bounded stages are complete and committed normally as
`593de72e21956b9e46e9a8c1ef34e2da3c9d899e`. Its owned completed implementation
plan is removed; this historical parent plan and Stage 4 remain open.
At that checkpoint, native custody, operational old-process stop/upgrade,
retained canaries, and whole-branch rollout remained open.

Stage 4 reuses the existing Stage 2 baseline-writer proof rather than adding a
duplicate test. At Chatbook `052c40608bfd028ffe071b1e7f86c638e8ae2dd1`, the full
`test_personal_context_purge_state.py` module passes 52 tests in 24.44s, without
skips or warnings (`/private/tmp/chatbook-purge-baseline-20261006-01.log`). Its
subprocess loads the original Sync owner at `36024a5289ab4e126a67d80194b24447e0da8694`;
that file and plan baseline `c4225b5d38896adb99e992efebeaa206090cdcce` have the
identical Git blob `7295e980bcb84dfc06e97981ad03fed9aefd2ce2`. The old owner creates
schema 9, then both its reopened and already-open connection reject writes with
the exact SQLite fence error after current admission migrates to schema 11.
The Notes sentinel survives. This is baseline owner code with current imported
dependencies, not an entire old application binary. The supplemental existing
schema-8 canonical-owner control passes separately (1 test, 7.63s).
Independent review finds no blocker for this bounded Sync gate. It does not
qualify an already-active transaction, every historical writer, completed
cleanup, or retained canaries. As required by accepted ADR-190, stop/upgrade old
processes before rollout: SQLite guards cannot revoke their cached keys,
in-memory content, or unfenced provider sends. No runtime or test changes were
needed for this qualification.

On 2026-12-04, TASK-33000.44 restored the standalone Chatbook branch at
`07703f22cc` and verified both upstream tips against GitHub. A trial merge
with Chatbook `dev` at `c76059880306c0ef9fc755837405984f8267b7da` reported
36 conflicting paths, including the canonical repository, Sync state,
provider dispatch, and Settings. The tests for this checkpoint target the
restored branch.

Server `dev` at `98f5f922f6b135b34eef807030124d3c057ac9a3` does not contain
the qualified October peer revision `d47a545c4b`. Its signed versioned purge
route returns HTTP 409 `personal_context_ongoing_sync_unavailable`. Source
comparison also confirms that the archived or activation-loss purge-only pull
fallback and archived purge ACK access from the October peer are absent.
These are concrete compatibility blockers for rerunning that HTTP scenario
against current `dev`.

The retained-artifact canary uses encrypted record, proposal, Undo,
quarantined content, canonical outbox, draft, and staged/retry payloads.
Sync heads, conflict reviews and links carry only routing metadata. The test
reads each ciphertext class before cleanup, scans the owned database, WAL,
log and recovery files for its plaintext markers, and verifies deletion,
retirement of cached target keys, and preservation of unrelated Notes, Chat,
account, draft, and link-key state. The installation fence still applies to
ordinary reads of the preserved draft.

The restart tests exit a fresh worker after receipt admission, after each
canonical/draft/Sync owner commits before its phase checkpoint, after the
canonical key file is unlinked before its deletion is confirmed, and before
the final `keys_removed` checkpoint. Fresh recovery owners authenticate the
same journal, preserve unrelated Sync rows, and converge to an idempotent
`keys_removed`. The receipt, canonical and draft stores use real passphrase
bundles. The test restores only the identity of the volatile link custodian
after its process exits. Separate fault tests check SQLite FULL, rollback and
key-file directory synchronization. This evidence covers process exit on
macOS. Native keyring behavior, physical power loss, external backup and
provider copies, and coherent rollback of databases and keys remain outside
the tested scope.

The two canary/restart modules passed 8 cases in 277.43s. After adding an
explicit no-key-creation assertion to the unlink case, that case passed
again in 27.85s (5 cases deselected). The selected existing durability and
isolation regressions passed 15 cases in 76.32s. Logs are
`/private/tmp/chatbook-purge-canary-20261204-06.log`,
`/private/tmp/chatbook-purge-canary-no-recreation-20261204.log`, and
`/private/tmp/chatbook-purge-durability-20261204.log`. The non-audio test
runner excluded the optional `sounddevice` import after the inherited audio
fixture stalled inside CoreAudio initialization. Ruff, format, AST, and
whitespace checks pass. Bandit reports zero findings or errors on the two
test modules with only pytest assertions excluded. Independent review's
four test gaps were addressed and rechecked. Stage 4 remains In Progress.

**Files:**
- Create: `Tests/Sync_Interop/test_personal_context_purge_interop.py` (actual peer test, opt-in external dependency).
- Modify: `Tests/Sync_Interop/test_personal_context_purge_state.py` (created in Stage 2; baseline-writer test is local and never inherits a missing-peer skip).
- Modify: `Tests/Personal_Context/test_repository_plaintext_canary.py` (retained artifacts and unreadability).
- Create: `Tests/Personal_Context/test_purge_process_restart.py` (abrupt exit at committed-owner boundaries).
- Modify: `Docs/User_Guide/settings/personal-context-profile.md`, `Docs/Development/personal-context-profile.md`, `Docs/superpowers/plans/2026-08-28-personal-context-implementation-index.md` (milestone/evidence, not a broad parity claim).
- Update: this plan, proposed ADR-190 after explicit human acceptance, and TASK-33000 through official Backlog tooling.

**Interfaces:** Consumes the production coordinator/action and wire models from Stages 1-3; produces reproducible verification evidence, not a new runtime feature.

- [ ] Write `test_server_generated_purge_cleanup_ack_round_trip`, `test_archived_dataset_and_activation_loss_deliver_only_purge`, and `test_duplicate_delivery_and_lost_ack_do_not_recreate_profile`. Use the real `TLDWAPIClient` HTTP serializer/deserializer against an isolated test server at `d47a545c4b`, seeded through server owners and its signed-purge contract. Do not fabricate home-authority metadata or stub the ACK response. Reuse existing server AuthNZ/database fixtures; do not hand-roll production databases or edit server files. A disposable fixture process may have provider calls mocked; the purge/pull/ACK owners are real.
- [x] Run the peer RED/diagnostic command: `python -m pytest -o addopts='' -p pytest_asyncio.plugin Tests/Sync_Interop/test_personal_context_purge_interop.py -q`. Configure fixture URL/credentials/expected revision through environment. Without a real peer, report a named skip and leave Stage 4/rollout acceptance outstanding; a skipped interoperability suite never satisfies the gate. With the peer, failures identify the real wire boundary.
- [x] Reuse and run the existing equivalent `test_actual_baseline_reopen_and_already_open_connection_are_guarded` rather than add `test_baseline_sync_writer_is_blocked_by_migrated_fence`. The read-only Sync baseline has identical source to `c4225b5`; its isolated subprocess tests reopening and an already-open idle connection against task-owned migrated databases without altering the dirty checkout. Pair this bounded database-trigger proof with ADR-190's stop/upgrade requirement; no schema-bump, cached-key, provider-send or whole-old-binary guarantee.
- [x] Qualify the retained-content canaries and process restart locally in TASK-33000.44. Scan owned DB/WAL/log/recovery files before and after cleanup, require positive pre-purge reads and loss of access through the original content owners, and preserve unrelated rows and keys. Check FULL ordering with scoped regressions and abrupt worker exit at the journal, owner, and key-confirmation boundaries. Scope and exclusions are recorded above.
- [ ] Run GREEN against the configured peer, then all new tests and focused existing Personal Context/Sync/UI/private-path tests from earlier stages. Run lint on touched scope with available project tooling, `git diff --check`, and `python -m bandit -r tldw_chatbook/Personal_Context tldw_chatbook/Sync_Interop -f json -o /private/tmp/bandit_chatbook_purge.json`; also scan individually touched client/app/panel/Agents/Chat/Utils Python modules in a second scoped report. Fix new findings; distinguish pre-existing findings. Do not run a whole-repository test/lint sweep without asking.
- [ ] Mount the actual F9 Settings action at normal and narrow terminal widths; record screenshots/action evidence and status after forced cleanup/ACK failure and retry. Do not describe unit tests as native/live UI verification or claim production keyring/platform coverage from in-memory tests.
- [ ] Update user/developer docs: receive-only explicit check/retry, cleanup-before-ACK, local-only owner-wide startup fencing, server commit prerequisite, old-process stop/upgrade, post-journal versus pre-journal Removed limitations, and ordinary ongoing sync v0. Paused devices require the existing explicit server resume path. Global deletion may await other non-revoked devices; this ACK is not global completion. No erase guarantee for offline/stolen devices or external/provider copies.
- [ ] Self-review the full diff for all five Review Focus classes; request one independent whole-branch review if that capability is available. If unavailable, report that limitation rather than simulating review. Record exact commands/results/skips in Backlog, check only proven criteria, and leave unavailable coverage outstanding. No push/PR/merge without requester authorization; any eventual AI-authored PR must satisfy the server/project human change-summary gate where applicable.
- [ ] Commit verified evidence/docs with explicit staging: `docs(personal-context): record receive-only purge evidence (TASK-33000)`. Keep this approved historical plan with completed stage statuses; do not delete another agent's plans or claim full multi-device parity.

## Planning Self-Review and Handoff

- Scope: receive-only server-confirmed deletion and local recovery; no ordinary sync coordinator, signed initiation UI, or new-profile lifecycle.
- Interfaces: the immutable receipt identifies validation/journal/ACK; destruction additionally requires authenticated committed-journal verification under owner admission. SQL/custody remain owner-held. Linked generation, local-removal counter, object revision, delivered cursor, and device identity remain distinct.
- Review Focus: identity (Stage 1), crash/custody (Stages 2-3), held workers (Stages 2-3), recovery transport (Stages 1/3/4), isolation/Removed/Locked UI (Stages 2-4) each has named tests.
- Baseline is recorded, not extrapolated into proof of planned behavior. Every runtime stage is Not Started; ADR-190 awaits human review.
- Recommended execution: inline/native because the four stages share one tightly coupled deletion lifecycle, followed by one independent whole-branch review. Wait for requester review and execution authorization before starting Stage 1.

## Review Resolution Map

The 2026-09-26 review corrections below are specifications, not runtime verification. All stage statuses and implementation checkboxes remain unchanged.

| Finding | Required correction and evidence |
| --- | --- |
| Delayed key reactivation | Stage 2 shared guard around bootstrap/first-link/rebaseline protector writes; held-replace and cross-process tests. |
| Non-atomic Sync fence | Stage 2 explicit BEGIN IMMEDIATE before reads plus database guards; separate-connection held-SELECT test. |
| Offline startup discovery | Stage 2 owner-only discovery across pending/terminal bindings; direct bootstrap and unavailable-registry tests. |
| Single-file passphrase custody | ADR-190 and Stage 2 independent per-reference receipt factory; real two-receipt/canonical deletion-restart test. |
| Interview draft leakage | Stage 2 explicit draft owner/session-key cleanup and fences; ambiguous legacy rows block ACK. |
| Retained provider blocks | Stage 3 actual root/retry/child/Console dispatch leases and captured owner/generation; held-send/drain tests. |
| Older binary ignores schema bump | Stage 2 database guards, Stage 4 actual baseline subprocess test and stop/upgrade prerequisite. |
| Control pagination/coercion | Stage 1 raw strict purge-only models and null-cursor fallback tests; ordinary validation unchanged. |
| Power-loss ordering | ADR-190 and Stage 2 checked FULL control commits; Stage 4 fault/process tests with honest limits. |
| Removed before receipt admission | Stages 1/3 explicit attention-required/no ACK/no key recreation; linked-vs-local generation test. |
| Receipt DTO is not authority | Stage 2 injected committed-journal verifier at destruction; fabricated/uncommitted/mismatched receipt test. |

Follow-up review: Stage 3 additionally fences adaptive interview egress; Stage 2 checks secret-file publication/deletion durability and preserves every retained binding's custody reference in an authenticated inventory; held-worker tests distinguish pre-admission rejection from inside-admission draining. Discovery starts with installation path, so a caller-selected new profile ID cannot hide an older fence. These corrections also await runtime evidence.

Actual-server interoperability remains a required rollout gate, even if the opt-in suite reports an environment skip. ADR-190 remains Proposed pending requester review; documentation correction approval does not authorize runtime work.

**Planning review evidence (2026-09-26):** Self-review and an independent read-only review/re-check completed; the final focused re-check reported no remaining actionable findings and readiness for requester review only. Documentation checks verified five local links, 43 modification paths (including earlier-stage creates), four Not Started stages and Proposed ADR status. New-document whitespace checks emitted no diagnostics. No runtime tests, platform durability proof, native UI test or cross-peer verification were performed for these corrections.

**Execution authorization (2026-09-26):** Requester accepted the corrected plan and ADR-190 and authorized Stage 1 inline. Historical planning-only statements above describe the earlier review checkpoint; they are superseded only for Stage 1. Stages 2-4 remain Not Started.
