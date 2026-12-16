---
id: TASK-32530
title: Qualify native reasoning prefill and Console recovery end to end
status: Done
assignee:
- '@codex'
created_date: 2026-09-13 03:22
updated_date: 2026-12-16 03:02
labels: []
dependencies:
- TASK-32521
- TASK-32526
- TASK-32527
- TASK-32528
- TASK-32529
documentation:
- Docs/superpowers/specs/2026-09-12-console-native-reasoning-prefill-design.md
- Docs/superpowers/plans/2026-09-12-console-native-reasoning-prefill.md
- backlog/decisions/159-console-native-reasoning-prefill.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Establish release evidence for actual native continuation and the complete Console lifecycle across the supported target inventory.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every Console provider family and API mode has an evidence-backed support classification; at least one native target is live-qualified before enabled execution ships.
- [x] #2 Advertised tool support has live multi-round evidence; wire and available rendered-boundary evidence, echo attribution, streaming and fallback outcomes identify exact tested constraints.
- [x] #3 Targeted Console lifecycle, queue, recovery, persistence, exchange, privacy, existing-prefill, and UI checks pass or document unrelated baseline failures; no full sweep runs without user opt-in.
- [x] #4 Final Console qualification revalidates the earlier feasibility target and does not treat the standalone probe as release evidence; attempt-safe recovery and mixed thinking-envelope versions pass production-path checks.
- [x] #5 A pin staged before the first durable Console send survives atomic conversation creation and cold reopening, without losing concurrent edits, sibling metadata or failure recovery; next-send input remains ephemeral.
- [x] #6 Normal durable acceptance preserves an exact live queue drain through two waiting entries; lost-chain, stale-owner and dispatch-recovery cases remain paused without implicit resumption.
- [x] #7 Stopping an accepted native agent run before its first provider dispatch releases its reservation and preserves the seed; post-dispatch Stop retains the existing consume behavior.
- [x] #8 After a durable pin save conflict, explicit Refresh reloads the current optimistic-lock baseline while retaining independent drafts and permits a valid subsequent save.
- [x] #9 Persistent native reasoning sends require lossless thinking-v2 backend support before HTTP; older backends retain ordinary non-native functionality without partial native result persistence.
- [x] #10 Required native DeepSeek tool continuation retains the exact prepared endpoint, thinking settings and redirect refusal on every round; ordinary hosted requests retain their established behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no (qualification and direct implementation of ADR-159).
ADR path: backlog/decisions/159-console-native-reasoning-prefill.md
Reason: Provider qualification uses the already accepted exact-target evidence boundary; no new provider contract or storage owner is planned.

1. Read Task32530, ADR159, Task8 brief and completed Task6/7 reports. Inventory every offered Console provider/API family and its explicit support classification.
2. Add hermetic production ConsoleRuntime/editor/controller/bridge + real SQLite/HTTP responder release checks for native first injection, multi-round protected replay, settlement, queue/rearm/retry and cold reopen/privacy. Reuse prior evidence without claiming standalone feasibility proves release.
3. Implement explicit --live qualification helper with existing configured provider resolution and temporary credential-free bootstrap. Candidate-only injected capability is confined to exactly the test target; ordinary production remains Unverified until reviewed evidence.
4. Refresh exact configured llama_cpp localhost9099 identity before bounded live tests. Record stream/nonstream, native boundary/echo/generated answer, tool multi-rounds when claimed, stop/retry and answer-prefix coexistence when claimed. No endpoint/model substitution, unrequested paid probe, stored credentials or automatic startup discovery.
5. Add only proven exact-target support records and honest inventory/limitations; if no eligible target is available retain InProgress and report concrete missing target. Run targeted release slice, exchange/version/lifecycle/privacy/UI and static/token checks, not full suite. Independent spec and quality reviews, then whole-branch final review with deferred minors.
6. Address the final whole-branch review in one focused fix wave: actual-dispatch Stop settlement, explicit durable CAS refresh, backend thinking-v2 admission and actionable helper/readiness improvements. Add regressions at real boundaries, preserve ordinary behavior, run targeted checks, then one scoped independent rereview.
Repair the four verified regressions in pin freshness, failed-owner release, tool-round metadata expiry and whitespace echo. Rebase onto fetched dev and rerun targeted checks. ADR required: no. ADR path: backlog/decisions/159-console-native-reasoning-prefill.md. Reason: restores its existing ownership, freshness and literal-input contracts.
Follow-up review: reproduce expiry during continuation-v4 history selection and queued dispatch, plus trace-provenance retirement and Save & Send promotion. Restore fresh identity and exact reservation ownership at those boundaries. Rebase onto current dev, rerun the targeted suites and all four repros, then open a draft PR. No new ADR is required because these are corrections to ADR-159's existing contracts.

Local review follow-up for PR #4103
ADR required: no
ADR path: backlog/decisions/159-console-native-reasoning-prefill.md
Reason: Restore the existing replay, recovery, pin publication and Sync guarantees. Record only the need for exact retry in existing message metadata.
Reproduce all six findings with focused tests. Count engine replay once, refuse unrecoverable retries, protect pending and conflicted pin edits, serialize first-save admission, settle cancelled writes and honor explicit clears during Sync. Repeat the checks after rebasing and run an independent local review.
Verify the independent review findings against the Console runtime, including an ordinary one-shot answer prefix following a completed v4 tool turn. Preserve the current-turn thinking policy and historical replay.
Recheck peer compatibility at Sync dispatch, preserving queued encrypted records and rejecting incompatible direct sends before network activity.
Exercise warm Retry refusal at the capture boundary, and verify exact recovery after reopening.
Check for a superseding durable clear before the initial identity is published. Require explicit refresh on a mismatch without acknowledging a later draft.
Align the extended Sync regression fixtures with the committed-intent adapter and the existing guarded corruption helper before rerunning the Sync checks.
Wait for the mounted Next send editor in the preview regression before driving its controls. Verify all three preview transitions after the latest dev rebase.
Repair the Watchlists UI Fast Lane failure from job 152956145367 using the existing snapshot wait. Check the same delayed-load reproduction and tab-order assertions. This test-only timing correction follows TASK-45542 and requires no ADR.

Second recovery review of PR #4103
ADR required: no
ADR path: backlog/decisions/159-console-native-reasoning-prefill.md
Reason: Restore the existing echo, ownership and compatibility rules.
Reproduce missing and short echoes, automatic follow-ups, undoable deletion, agent routing without native tools and managed plugin compatibility. Check the provider echo before display, separate follow-up ownership, hold failed input until deletion is final and share the native eligibility checks between admission and the editor. Verify all five cases after rebasing, run the related suites and request a local Superpowers review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented and independently reviewed Console native reasoning prefill qualification and release coverage under ADR-159 (backlog/decisions/159-console-native-reasoning-prefill.md); no new ADR required. The QA helper drives the real editor, ConsoleRuntime/controller/bridge/gateway, HTTP boundary and SQLite, with explicit live opt-in, isolated profiles, bounded synthetic output and credential-free evidence. The complete provider/API inventory and user guide document supported and gated combinations.

Only the exact tested localhost llama.cpp deployment is Supported: captured endpoint/model/build/template/model-path hashes, thinking unset, answer prefill disabled, tools off/on. Both streaming modes prove native boundary, exact generated-only Thinking, final answer, retry and Stop; tools use two real calculator rounds. Answer coexistence fails its rendered boundary and stays gated. The model hash identifies the reported path, not file bytes; nonstream Stop proves settlement after response bytes; retry failures are injected before real retry generation. Other targets, including hosted DeepSeek, remain gated pending live proof.

Production repairs include atomic persistence of staged pins on first durable acceptance; exact live queue drain preservation; separate actual-primary dispatch notification so pre-HTTP Stop releases rather than consumes; thinking-v2 backend refusal before native acceptance/dispatch with ordinary-v1 and ephemeral behavior retained; explicit asynchronous pin CAS refresh with origin/revision/save guards and draft-preserving recovery controls; and exact endpoint/settings/redirect protection on DeepSeek required continuation, preserving standard-endpoint ordinary replay. UI readiness uses structured state, and QA verifies exact full generated wire suffixes and per-API serializer availability.

Validation used targeted release, exchange, privacy, ordinary-prefill, queue, owner, backend, transport/tamper and mounted UI checks. Task8 release functionality/exchange47 passed, CLI/inventory/token9 passed and exact records2 passed. Final fixes included ownership99 passed and focused dispatch/compatibility/refresh/ordinary/ephemeral controls; bounded final correction25 passed plus dismissal1 passed and modal companions7 passed. New/small-file Ruff and changed-range formatting/compilation/whitespace pass, with zero diagnostics on amended lines. No full sweep. Existing RequestsDependencyWarning, unrelated static diagnostics and previously proved UI/size-ratchet baseline failures remain disclosed; no whole-repository green claim.

Independent task spec/quality review and whole-branch review completed. Every final finding is addressed, including two fix-introduced regressions corrected in a bounded additional pass; final scoped review found no remaining or newly introduced issue. Tests exercise failed commit/concurrent pin revisions, zero-POST cancellation, exact post-dispatch consumption, cold disabled-pin restoration, stale/asynchronous refresh and removed-modal guards, old-backend refusal, ordinary standard-endpoint replay and tampering/redirect refusal.

Main files: Helper_Scripts/QA/reasoning_prefill.py; Tests/integration/test_reasoning_prefill_end_to_end.py and test_reasoning_prefill_final_fixes.py; Console store/controller/bridge/gateway/queue modules; DeepSeek common adapter; reasoning prefill editor/host; qualification inventory/guide/evidence. Reproduction and retained live evidence: backlog/docs/console-native-reasoning-prefill-qualification.md. Updated lessons-testing-evidence.md with the observed durable-checkpoint versus actual-dispatch distinction and Textual removed-modal membership trap. Plan and all ten acceptance criteria complete.
Rebased the feature onto dev at 4d58c6e4b7. Fixed stale pins after incoming Sync, failed-response reservation retirement, bounded local identity refresh between tool rounds, and the qualified llama.cpp whitespace echo. ADR-159 records protected local continuation v4 alongside managed v2 and v3. Acceptance and recovery checks passed 93 cases. Provider, local replay and Sync checks passed 149 cases with one skip. Token governance, output and state checks passed 43 cases. Ordinary queue custody passed three checks. Live provider qualification was not repeated.
The mounted editor and Context follow-up passed 24 checks. Verified the rebased ancestor against the current remote dev ref and ran targeted Ruff, Python compilation and Git whitespace checks. No full-suite sweep was run.
Follow-up review fixed completed v4 history replay and queued dispatch after metadata expiry, released the undispatched seed after a terminal queued trace-provenance failure, and preserved the exact seed through temporary chat promotion and capture recovery. Four production-path cases in Tests/integration/test_reasoning_prefill_rebased_recovery.py reproduced the bugs and passed after the fixes.
Rebased PR #4103 onto dev at 82280a724f and enabled full CI. Kept the source-size and startup budgets by moving provider payloads, prefill persistence and preflight work behind lazy helpers. Updated compaction and wire-budget fixtures to supply the required owner row and exercise local continuation v4. The editor checks that it still owns its mounted screen after async save and refresh. No new ADR is required for these corrections to ADR-159.

Reviewed the diagnostic inventory changes against the source. The controller still has 69 diagnostic calls; one existing warning changed indentation. The store's fixed-text continuation restore warning moved unchanged to the reasoning store helper. No fields, user content, levels, or persistent sinks changed.

Full CI follow-up for PR #4103 preserves ordinary previews, cold first sends and queue recovery. The editor protects unsaved work during quit and keeps in-memory SQLite saves and refreshes on the conversation connection. File-backed writes still run on workers. The gateway preserves scoped provider validation and refuses redirects for native calls. Updated the provider boundary, startup imports and ownership inventories without raising any budgets. The separate Library lookup overrun on dev is tracked by PR #4205.

Targeted preview, first-send, provider, continuation v4, queue recovery, modal, Library and architecture checks passed, including all four rebased recovery cases. No new ADR is required for these fixes under ADR-159.

The recovered-suites timeout exposed three additional failures. Context now detaches immutable memory rows before copying a preview. A native preview regression verifies the prepared system row matches the display and the internal owner key stays private. The route inventory follows the extracted retry handler. Citation tests persist each durable session through the store before reading conversation metadata. All 105 citation cases and all 74 tests after that file passed locally with storage lease checks enabled. The 136-case native preview, summary, route and recovery run also passed.

The first-send recorder on d8f9f4ee90 showed that ordinary and automatic sends both load console_reasoning_prefill_controller to check saved continuation ownership. Restored that module to the idle warm-up and recorded the dependency in the first-send test. The editor remains lazy. The 16 targeted checks passed within the existing limits of 203 warm-up modules and 559 screen imports.

On the rebase through #4162, Chatbook creation and Canvas identity comparison now share the same conversation fields. Both import paths validate pin metadata before writes. Malformed Canvas comparisons return the archive conflict error. Tests cover a pin-only conflict, rejection without mutation, and lossless exchange.

Reviewed the importer diagnostics with the inventory statement comparison. Routing the archive path through the shared reader made six existing title and ID logs visible to the scanner. A regression test reproduced the title in the importer log. Removed two redundant diagnostics and changed eight to fixed text or progress counts, including the failure path that previously logged a traceback. The importer now has 66 diagnostic calls and 18 legacy path candidates, down from 68 and 20 in the checked inventory. No persistent sink changed. The transaction and pin tests use the admitted configuration profile. ADR-159 still applies.
Local review follow-up for PR #4103 under ADR-159 (backlog/decisions/159-console-native-reasoning-prefill.md)
Completed engine replay counts visible tool history once. Failed seeded turns retain a flag for exact recovery. Pin staging respects the first writer and temporary chat promotion. Pending and failed pin edits prevent new sends until settled or reviewed, and cancelled SQLite operations finish before refresh. Sync requires a matching predecessor to replace an explicit clear. Focused tests exercise the real editor, SQLite, queued and direct requests, reopened retries, and encrypted Sync.
The second local review found four more cases under ADR-159. The store now keeps the exact-retry flag across agent capture refusal and requires review when an external edit supersedes the initial pin. The llama.cpp payload disables thinking for an ordinary answer prefix even with v4 history. Local-first Sync rechecks encrypted message requirements at dispatch, holds dependent edits and rejects incompatible direct sends. Regression tests exercise capture refusal and reopen, a clear between commit and publication, the actual llama.cpp request payload, and peer downgrade and restoration.
The extended Sync checks use CharactersRAGDBChatSyncSource for thinking v2 and the existing one-statement corruption helper for an invalid persisted user row. All 104 focused Sync tests passed with the real database guard in place.
On the rebase through #4245, the preview test waits for Next send focus before interacting. The Watchlists Tab-order test waits for the first snapshot. Delaying that snapshot one second reproduced UI Fast Lane 10’s missing-action failure and passed with the wait. All 12 destination checks and 29 focused recovery checks passed. The targeted suites passed with one streaming-only skip. No UI or timing budgets changed.

PR #4103 follow-up under ADR-159 (backlog/decisions/159-console-native-reasoning-prefill.md). The gateway validates full echoes before exposing answers and records both fallback calls. Queued Stop hooks and automatic corrections drop the original prefill. Undo retains the exact failed input until deletion is final. The editor and send paths share checks for native tool mode, server support, managed plugins and durable thinking and continuation versions. A cancelled final metadata refresh or changed target releases only the unstarted reservation.

All five repro groups passed after the dev rebase, including 37 dedicated checks with the queued Stop regression. Targeted Console, gateway, bridge, continuation v4, SQLite, Sync, Delete, shutdown and UI checks passed after correcting the test fixtures. The bridge now advertises the tool support it exercises. Mounted Delete waits for the restored row and shares a temporary database with maintenance. The quit test holds the save before taking the SQLite write lock. The local Superpowers review found no remaining issues in these fixes. Provider requests used test transports. No new live provider qualification or full local sweep.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
