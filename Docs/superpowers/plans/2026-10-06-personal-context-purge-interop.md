# Authenticated Personal Context Purge Interoperability

Task: TASK-33000.40, dependency TASK-33000.39. Execute the accepted parent
`2026-09-26-personal-context-purge-recovery.md` Stage 4, not a new feature.

ADR required: no
ADR path: backlog/decisions/190-personal-context-purge-receipt-custody.md
Reason: Test-only proof of accepted ADR-190; no runtime contract change.

Server: local, unpushed revision `d47a545c4be1d282cab3d0fcb9f64380ace0d0d0`.
Chatbook BASE: `6fdc2eb462a1b757780b410d437d0b3ae3aafe6e`.
No server edits, dependency additions, ordinary-sync enablement, push/PR/merge.

## Stage 1: Isolated Real HTTP Peer
**Goal**: Host the original server on loopback using its existing AuthNZ
`isolated_test_environment` fixture, not replacement authentication.
**Success Criteria**: Explicit opt-in; absent configuration has a named skip;
invalid configuration/provenance fails. Actual app lifecycle and HTTP share the
fixture's owning event loop. Own process, socket, database and uniquely named
fixture-created PostgreSQL container settle on teardown.
**Tests**: Revision/path checks, real register/login and unauthenticated refusal;
bounded readiness/teardown. No peer setup error can qualify as a privacy result.
Sanitize environment before fixture import (including import-time DSNs); exclusive
empty dotenv and private HOME/config/data/cwd. Verify actual source paths. Use a
fresh UUID container name and unused PostgreSQL port, never the fixture defaults.
Pin Jobs/audit/system-log paths under the fixture root. Probe interpreter prefix
and module specs before app import; compare ignored reference artifacts as well
as tracked status after teardown. Terminate/kill/reap and attempt container removal
independently on timeout; do not close native handles before HTTP settlement.
Only audit/logger dependency overrides remain; remove its legacy personalization
DB override. Middleware substitutions are inherited fixture limitations, not
production-middleware qualification. TestClient alone owns lifespan; Uvicorn uses
`lifespan=off` on `client.portal`. Stop/join before fixture teardown, attempt owned
container removal even after startup/teardown failure.
**Status**: Complete

## Stage 2: Server Barrier, Cleanup and ACK
**Goal**: Use real `RuntimeServerContextProvider`, `TLDWAPIClient`, first-link
bootstrap/rebaseline and original purge coordinator/owners over HTTP.
**Success Criteria**: Signed registered-device global purge generates the real
relay barrier. ACK follows durable cleanup, covers only adapter-1 purge at its
exact delivered cursor, and leaves ordinary cursors unchanged. Recovery works
without activation, with archived datasets, and after duplicate/lost ACK.
**Tests**: Three parent-plan interoperability scenarios. Setup uses authentic
unwrap/rebaseline then owner-persisted attention-required state, retaining the
real staged key. It is NOT the original failed-convergence workflow, which deletes
that key. Assert independent setup/binding/custody success; assert the real server
completion HTTP succeeds before claiming its receipt. Do not claim full first-link
convergence or fabricate complete state, home authority, keys, or ACK responses.
**Status**: Complete

## Stage 3: Qualify the Narrow Checkpoint
**Goal**: Focused regressions, independent review, scoped static/security checks
and normal local commits of owned test/plan/task scope.
**Success Criteria**: Evidence names exact inputs, revisions, counts and limits.
Native keyring custody, old-process upgrade, retained canaries, power-loss and
whole-branch rollout remain separate open gates. Ordinary sync remains v0.
**Tests**: New opt-in tests plus impacted existing transport/coordinator callers;
Ruff/format, compile, Bandit on new test files, `git diff --check`.
**Status**: In Progress

Opt-in: `TLDW_PURGE_INTEROP_SERVER_ROOT` and
`TLDW_PURGE_INTEROP_SERVER_PYTHON` point at the recorded server checkout and its
existing virtual environment. Activate Chatbook's existing venv and pin
`PYTHONPATH=$PWD:$PWD/packages/tldw_profile_core/src`, then run only
`Tests/Sync_Interop/test_personal_context_purge_interop.py` with explicit asyncio
plugin and cleared default addopts. Docker is required by the reused fixture.
Memory test custodians prove protocol interoperability, not native custody.

Diagnostic04 reached authenticated original capabilities but failed before
bootstrap: Chatbook requires both operations on all domains, unlike the server's
domain-specific contract. TASK-33000.41 records the bounded runtime correction,
approved by the human and committed as `7349d33f53`. The isolation check also caught
default system-log writes
to the reference checkout; original ignored data is preserved, and its log path
is now pinned privately. No diagnostic so far qualifies this checkpoint.

Diagnostic05 at Chatbook `7715c9377d` passed authentic capability negotiation and
raw bootstrap HTTP, but the typed client rejected the server's v0 `activation:null`
and `personal_context_exchange:null` placeholders before unwrap/rebaseline. The
original peer fixture and reference-file isolation checks passed teardown.
TASK-33000.42's human-approved null-only compatibility fix is committed as
`3de95f6fbd` and closed at `fcaa3b65e8`: 151 focused tests pass, populated v1
fields and unknown fields still fail. No privacy-proof qualification follows
from this setup correction alone. Diagnostic06 uses the same original server
and Chatbook `fcaa3b65e8`, with all isolation and ordinary-sync controls retained.

Diagnostics06-08 independently qualified peer provenance, original authentication
and settled teardown, but not purge recovery: fixture checks omitted required
scope IDs, a random password violated the original sequence policy, and runtime
auth observation remained unknown. Corrected only test setup and reused the
original capability-refresh owner to publish state from actual server probes.
Review also exposed four assertion gaps; their negative controls failed before
independent raw HTTP cursor observation, all-version ACK inspection and populated
ordinary cursor snapshots were added. Ten harness controls now pass; Diagnostic09
is the fresh physical HTTP run. Native custody and all parent rollout gates remain
open regardless of this narrow checkpoint's eventual result.

Diagnostic09 returned six passing assertion controls and two errors, not privacy
qualification. Original discovery hit the server's admin-only health permission
and left a valid non-admin session unknown. TASK-33000.43 proposes independent
session discovery via the existing authenticated account endpoint, awaiting human
approval; no such runtime edits are made. Expanded discovery also created an
ignored reference `Databases/system_ops.json.lock`, detected by the snapshot.
Stage 1 is reopened: redirect that original admin-data store into private fixture
storage before the next peer run. Preserve the reference artifact and original
server code/permissions. Peer process, original database and owned container
settled, but expanded-path isolation and all positive purge cases remain unproven.

Approved TASK-33000.43 verifies the account independently through the existing
typed `users/me/profile` client and discards profile data. Code `55c4c3c06c`,
task closeout `311de5b6b9`: 42 focused cases and four original provider-guard
negatives pass, no new lint/security findings, independent review no new issues.
Existing production-provider cached-invalid/unreachable re-probe refusal remains
unchanged and is not claimed as recovered; this checkpoint starts unknown.

Diagnostic10 at `311de5b6b9` passes actual account verification and original link
bootstrap/completion and signed purge initiation, but returns attention-required
instead of ACK: one failure, six passing assertion controls, one teardown error
in 59.75s. Private admin-store redirection fixed the prior lock write; expanded
imports changed reference circuit-breaker DB and MediaWiki log metadata. Existing
pre-import circuit DB path and MediaWiki file-log-disable controls are now set;
preserve historical reference artifacts and the original server code. Child host
passed with three inherited warnings; own database/process/container settled.
Diagnostic11 debugger stopped at collection before peer launch; Diagnostic12
observes the original coordinator failure boundary without replacing its owners.
Diagnostic12 failed the positive case, but expanded-path reference isolation and
owned teardown passed. The debugger identified the original custody veto:
fixture setup omitted storage-key custody after staging integrity custody. The
original inventory therefore retained an unproved storage target and refused ACK.
Setup now uses the same original `link_custody_operation` and custodian storage-key
creation as link completion, before real server completion and fixture attention
state. No direct descriptor writes, replacement owner, or runtime guard changes.
This remains partial genuine setup, not full convergence or failed-convergence
proof. Diagnostic13 reruns all three cases; all stages remain In Progress.

Diagnostic13 completed cleanup and ACK but failed a test-only post-ACK identity
comparison: purge-init barrier UUID is `client_envelope_id`, not the separately
assigned relay `envelope_id`. Existing producer and transport tests preserve both.
The corrected assertion checks their distinct meanings; independent review finds
no new issues. This failed run remains evidence, not a qualified checkpoint.

Qualification14: Chatbook `311de5b6b95e65da596df8e31f0c871301e73819`, original
server `d47a545c4be1d282cab3d0fcb9f64380ace0d0d0`; 13 passed in 133.49s, no
skips or teardown errors. Three actual HTTP scenarios and ten harness controls,
not thirteen physical cases. Original child fixture: one passed, three inherited
warnings, 125.34s. Database/process/container settlement and tracked/ignored
reference snapshots pass. Stages 1-2 are complete; Stage 3 regressions/commits
are pending. Actual round trip, archived v0/no-activation and duplicate/lost-ACK
cases assert both genuine key stores removed before every ACK, raw-delivered
exact cursor, durable adapter-1 purge-only ACK and unchanged seeded ordinary
cursor owners. No prior-v1 activation-loss, native keyring, full convergence,
retained-canary, old-process or broader rollout qualification.

Frozen main test SHA256:
`1471404cd0f7810f1cfebea24178c5948efb1839188129723522d00385cd24ac`.
Frozen child host SHA256:
`40ed303ca138fa54d897bd93b2b5abda41b38b2980f02d67e145c36ace1a66f0`.
Log: `/private/tmp/chatbook-purge-interop-real-14.log`.

Focused qualification02: 231 passed, three named absent-peer skips, 470.20s,
exit 0. Five modules above; no whole-repository sweep. This run collected before
the final identity assertion edit in its skipped HTTP case. Actual14 qualifies
that final physical assertion; a fresh final harness run has ten passed and
three named skips in 2.00s. Executed unit/regression bodies are unchanged; these
are separate overlapping runs, not one combined/frozen physical count.
Final scoped Ruff/format/compile/whitespace checks pass; Bandit has no findings
or errors (only pytest B101 assertions excluded). Independent reviews closed
the harness and final isolation/custody/identity deltas. All owned runners and
reviewers settled. Stage 3 remains In Progress only for normal local commits;
remove this owned implementation plan after that stage completes, preserving
the historical parent plan and its outstanding rollout gates.
