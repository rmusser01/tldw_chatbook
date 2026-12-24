---
id: TASK-47146
title: Defer unused Console first-send warmup imports
status: Done
assignee: ['@codex']
created_date: '2026-12-16 13:34'
labels: [console, performance]
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Avoid paying for profile interviews, recovery catalogs and SSH execution in ordinary Console warmup while keeping first sends responsive.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Defer all three groups and retain the 203-module limit.
- [x] #2 Cover cold imports and SSH-specific readiness with regression tests.
- [x] #3 Compare fresh-profile and SSH workspace first sends against dev.
- [x] #4 The speculative SSH check releases its own workspace database handle, including on read failure, without closing a borrowed connection.
- [x] #5 The named-workspace first-send test releases both database handles before subsequent tests.
- [x] #6 Use explicit application attributes and keep lookup counts at or below the existing limits.
- [x] #7 The gateway inventory matches source calls after integration with dev.
- [x] #8 The new TASK-47534 child is accounted for and verifies both private home selectors and the null keyring.
- [x] #9 Manual and queued mix-in tests exercise the requested warm and cold trust paths independently of background startup timing.
- [x] #10 Consent tests wait for the confirmation control before inspecting or dismissing the dialog.
- [x] #11 The deferred-import check catches interview or recovery modules loaded during app and chat startup as well as warmup.
- [x] #12 The cold census exercises the SSH binding probe and catches new imports during the probe.
- [x] #13 The size checks for the two unchanged Lab modules match the exact dev measurements following #4151.
- [x] #14 Lab legacy path and timer guards reflect #4151 and pass.
- [x] #15 Lab imports follow the layer map and use explicit application attributes while retaining launch and projector behavior.
- [x] #16 Managed model and projector ownership tests tolerate ordinary filesystem scheduling delays without weakening ownership assertions.
- [x] #17 Sync test subprocesses introduced by #4140 have isolated homes and a null keyring.
- [x] #18 Historical bootstrap, migration and restore checks cover the integrated sync schema.
- [x] #19 Sync API, application service, SQL ownership, modal and review boundary checks account for current routes.
- [x] #20 Console send recovery, roleplay, trace index and media duplicate behavior pass targeted regressions. Voice retries reject unexpected attachment names for either role. The voice benchmark samples all forbidden locators at the original volumes.
- [x] #21 Native transfers use scoped SDK methods with HTTP coverage and retain current companion isolation.
- [x] #22 Verify original file names and bytes, replica inventory counts and unrelated voice owners.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Pin the ordinary import closure and the binding-aware warmup behavior.
2. Drop unused imports, keep SSH readiness conditional, and refresh the first-send snapshot.
3. Compare latency in isolated fresh profiles and over loopback SSH. Run targeted checks.

ADR required: no
ADR path: backlog/decisions/097-boot-budget-ratchets.md
Reason: Deferring speculative imports follows ADR-097 without changing the ceiling or the SSH contract.
4. Exercise a real file-backed worker read and scope it to the existing finite-worker lifetime.
5. Register teardown for both test stores and verify lease isolation.
6. Consolidate shutdown reads, access the optional database directly and verify the measured lookup counts.
7. Remove the duplicate Writing record introduced by two independent inventory updates on dev, retaining the excluded classification.
8. Verify the shared TASK-598 environment builder, then record the new supervisor call in the exact keyring census and test its home directory.
9. Await skill trust initialization before choosing warm or cold state in both mix-in cases. Retain the deferred-read and delivery assertions.
10. Wait for the mounted consent button in the Windows project-index cases and retain disclosure and cancellation checks.
11. Check the cold child’s full import set for deferred modules. Keep the incremental budget and snapshot unchanged.
12. Drive the warmup iterator with a saved SSH binding and verify the probe does not load unbudgeted modules.
13. Confirm both files match dev and record the existing sizes without slack per the owner decision documented in TASK-47840.
14. Reuse the architecture tests from #4301.
15. Place comparison and qualification orchestration beside server lifecycle and projector sources in the domain. Use explicit optional attributes. ADR required: no. ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md. Reason: apply existing layer map and lifecycle ownership without changing contracts.
16. Reproduce a delayed first lock, allow time for both test leases and rerun the ownership cases.
17. Pin both companion test environments and account for their five subprocess consumers per TASK-42520.
18. Compare the dev #4140 failures against actual schema and runtime contracts, repair affected integration points and verify each group independently before requeueing. Preserve security checks and prior coverage.
19. Retain scoped client operations from #4304, file checks from #4305, mutation documentation from #4306 and voice controls from #4307. ADR required: no. ADR path: backlog/decisions/377-production-sync-owner-transactions.md. Reason: existing transfer and ownership contracts remain in place.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Removed interview and recovery catalog imports from the idle list. The daemon checks for stored SSH bindings before warming execution modules. Local-only folder selection skips transport. ADR-097 keeps the ceiling at 203.
- Regenerated the first-send snapshot. The ordinary pass adds 187 modules and the SSH pass adds 193. Both paths have coverage for the budget, deferred imports, completion and import cycles.
- Compared dev 5abc365452 with the changed warmup in 16 alternating pairs per scenario, each in a new process and temporary profile. The headless Console measured Enter to the local test gateway. The SQLite SSH workspace measured submission to simulated provider entry including an explicit real read via OpenSSH and a loopback worker. No external LLM or remote host was used.
- Median paired changes were -911 ms for fresh profiles and -421 ms for SSH. No deferred import occurred during a send. SSH maxima increased from 4.21 s to 5.67 s on this shared host, so these trials do not establish a tail latency improvement. Fresh databases loaded the workflow schema before Enter.
- Targeted run passed 370 tests after replacing fixed sleeps in the missing-SSH Settings test with waits for the field and refusal text. Whole-file Ruff reports the same 12 findings as dev.
- Review reproduced a workspace database lease retained after the warmup thread exited. Scoped the SSH read with run_finite_local_worker. The file-backed regression covers successful and failed reads, a borrowed worker handle and the original UI handle.
- Reviewed the single new diagnostic with the inventory checker. The skipped SSH warmup message includes only the exception class name, with no exception text, path, endpoint or profile data. Regenerated the TASK-492 row without changing any sinks.
- The storage lease guard reproduced two open databases after the named-workspace first-send test. Registered both close methods as fixture finalizers. The guarded reproducer passed and all 439 targeted tests passed together, including 67 retirement checks.
- Replaced dynamic warmup lookups with explicit workspace and shutdown attributes. The architecture census and module-size checks passed (285 tests). Lowered Chat from 165 to 164 and UI from 1307 to 1306 after the earlier Notes change dd8e19e11b. The module budget remains 203.
- Rebased onto 24741efe6e. Both b2b42acfc8 and 43cc3928d5 registered the same single Writing stream. Removed one identical excluded record without changing routing. Verified the gateway AST census, SSH composition, named workspace and warmup budgets.
- On rebase to 11c41c9435, dev already contained the Writing gateway correction and UI count of 1306. Only the Chat lookup count changes in this PR.
- CI identified the new TASK-47534 test child. Verified its existing isolated environment, recorded the exact call and asserted HOME and USERPROFILE alongside the null keyring. All 97 keyring and targeted supervisor checks passed.
- The Console P0 warm manual-send case observed a deferred skill read. Awaited the real trust service before selecting warm or cold state for manual and queued sends. All four cases passed with unchanged capture, delivery and layout assertions.
- Windows reached the consent screen before its button mounted. The cancel and approval tests now wait for a mounted confirmation button. All three targeted consent tests passed locally, including refusal of a changed destination.
- Final review extended deferred-import coverage to the app and chat startup baseline. The shared DB.recovery_sqlite validation helper was already resident and is allowed only there. The ordinary and SSH checks still measure 187 and 193 modules against 203.
- Rebased onto b2b8d24ce4, retaining the documented Parakeet census entry and both home assertions. The diagnostic inventory matched the rebuild and 127 targeted tests passed. The revised cold census runs the real SSH probe with a saved binding stub and rejects any uncounted probe imports. Verified 187 ordinary and 193 SSH modules.
- Verified unchanged Lab files against dev 25b29cdea8 and pinned their exact lengths. The targeted and module-size tests passed together (344 tests).
- Integrated #4301 guards. Moved projector sources into the domain and comparison and qualification orchestration beside the lifecycle owner per ADR-378. Replaced three private name lookups with direct reads. All 335 targeted architecture tests passed, with no inventory drift.
- A 15 ms delay after the first lock reproduced an ArtifactLeaseTimeoutError on the second for both registration modes. Raised only the projector fixture deadline from 10 to 500 ms. Both delayed cases and 247 targeted Lab tests passed. One opt-in live comparison skipped.
- On d926f130a7, retained upstream Lab sizes and timer guards. Pinned the null keyring in two Sync test builders and verified all five consumers. Combined run passed 713 tests with one opt-in live comparison skipped.
- Verified the Sync integration with 253 schema and recovery checks and 305 SDK, service and architecture checks. Updated the modal and Notes launch inventory and separated managed originals from parsed-only duplicate handling. The Library run passed 166 tests with one skip.
- Local review reproduced adoption of unexpected attachment names on both voice roles. Require absent names on retry. All 459 voice, SQL inventory and module size checks passed. Both worker-retirement cases passed locally after a CI timeout.
- The holding turn and queued turn now prepare trust independently. The combined rerun passed 713 tests with one opt-in skip, including 187 ordinary and 193 SSH imports under 203. The final local Superpowers review found no blockers.
- Perf Guard exposed a stale voice benchmark split. Adapted the ownership and benchmark changes from #4307 (a6170cca8a). Reproduced a false retry conflict with independent note links and frozen uploads. Preserve those records and reject undo and research detail owners. Verified 33 references, 1,000 and 100,000 observations, and zero scans. 485 checks passed with one existing strict xfail retained per TASK-42659.
- #4321 consolidates the remaining changes from #4304–#4307. Native file transfers use scoped SDK operations. The companion remains isolated. Preserved original names and bytes, exact replica inventory coverage and unrelated voice ownership controls.
- All 25 HTTP/blob checks and 20 focused inventory, Library and voice cases passed. The upload index and identity tests reproduced dispatch before validation. Local review confirmed both fixes. ADR check covered by the existing Sync boundaries, with the SDK migration documented in Docs/Architecture/server-sync.md.
- #4321 merged at 6c94ae77cb. Of 456 broader checks, 455 passed together and the remaining repository SQL scan passed alone in 425 seconds under contention. The final three local census runs and CI consistently showed 187 ordinary and 193 SSH modules within 203.
<!-- SECTION:NOTES:END -->
