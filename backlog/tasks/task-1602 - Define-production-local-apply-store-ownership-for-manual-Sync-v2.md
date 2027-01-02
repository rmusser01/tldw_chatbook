---
id: TASK-1602
title: Define production local apply-store ownership for manual Sync v2
status: In Progress
assignee: []
created_date: 2026-07-31 14:03
updated_date: 2026-07-31 14:06
labels:
- architecture
- sync
- data-ownership
dependencies: []
references:
- backlog/tasks/task-1601 - Bind-application-Sync-graph-to-the-runtime-server-context-provider.md
- backlog/decisions/033-application-session-state-ownership.md
- backlog/decisions/414-production-sync-owner-transactions.md
- Docs/superpowers/plans/2026-12-01-production-sync-ownership.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve the verified gap that leaves the visible manual Sync v2 workflow permanently blocked because TldwCli has no production local apply store. Define truthful domain data owners, mutation, tombstone, conflict, transaction, and privacy boundaries before enabling application composition.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The required local mutation contracts for every domain exposed by manual Sync are verified against current production repositories and adapters.
- [ ] #2 A canonical ADR defines local data ownership, transaction, deletion/tombstone, conflict, and failure invariants without using the in-memory verification store in production.
- [x] #3 The design preserves memory-only dataset-key handling and prevents private payloads or keys from entering diagnostics or unrelated persistence.
- [x] #4 The implementation boundary is decomposed into atomic, dependency-ordered Backlog tasks that can each be completed and verified in one pull request.
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 All acceptance criteria are checked.
- [ ] #2 The canonical ADR and design documents are complete, internally consistent, and linked.
- [x] #3 Resulting implementation tasks are atomic, dependency-ordered, and contain testable outcomes.
- [x] #4 Self-review and relevant documentation checks pass before the task is marked Done.
<!-- DOD:END -->

## Implementation Plan

Restore the original ownership tasks, remap colliding IDs and verify the updated dependencies against the current board. Retain historical test results separately from the subsequent seven-family qualification.

ADR required: no
ADR path: N/A
Reason: this reconciliation restores existing evidence and changes no runtime contract.

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The December 2 plan proposed the decision now tracked as ADR-414. It defines per-owner apply, receipts and publication intents; scope, identity/adoption, conflicts, and permanent purge fences. The rollout verifies Settings, all three advertised domains and the optional complete Notes organization group against Chatbook b6af34c6f1 and server 35f50512d5. TASK-1602.3 through .16 and TASK-1602.32 cover production Notes, first link, purge, Chat, original media bytes, Collections, Prompts, Workspaces and a full owner inventory/qualification gate. The requester confirmed global Delete forever after one explicit cross-device confirmation and publishing ordinary message tombstones after local Undo closes. Decision remains Proposed pending owner review of transaction custody; TASK-1602 stays In Progress.
Verification: 61 local references and 7 pinned companion-server source references resolve. All 17 child IDs exist; the 15 design follow-ups have the formal parent ID and dependency order. ADR uniqueness passes across 326 records; backlog-py canonical-format and git whitespace checks pass. This design changes Markdown only. Product-store two-device and offline-purge qualification remain open release gates.
Owner approval on 2026-12-01 supersedes the earlier pending-review note for production Database Notes only. TASK-1602.3 implements this accepted Notes ownership. The broader ADR remains proposed for other domains, and implementing the cross-replica permanent purge still requires a compatible companion contract.
2026-12-02: Delivery plan now links local production Notes transaction ownership, real two-device and fresh-restore conformance, prior library inventory, and the independent home ledger and Sync availability check. Settings remains enrollment-only until first-link snapshot, prior-version preservation and complete purge handling. Docs/Development/Sync-portable-content.md tracks all 86 installed Chatbook owners.
Qualification on Chatbook code 4eadd6ba7f (dev dd853d98f3) and server code baacf3e918 (dev 77be906f3c): all 791 Chatbook Sync_Interop tests passed with the real server enabled; the three actual companion cases also passed independently. Server Sync/restore/Notes admission/ChaCha schema qualification on Python 3.12 produced 3410 passed, 81 skipped. Focused SQLite and PostgreSQL 18.6 checks covered peer-create ownership and no-create recovery admission. A separate pre-enrollment PUT probe on the merged code still resets product version 2 to 1; keep production Settings activation blocked pending safe first-link capture. Both local branches remain available for pickup.
TASK-1602.5 is complete for Database Notes. The restartable first link between two populated libraries passed 728 targeted Chatbook tests (including nine companion API cases) and 87 server tests across SQLite and PostgreSQL. The implementation is recorded in Docs/superpowers/plans/2026-12-01-production-sync-ownership.md under ADR-414. TASK-1602.7 tracks permanent deletion across enrolled replicas and TASK-1602.8 tracks Notes activation in Settings. The other portable content domains remain open.
TASK-1602.7 adds one-confirmation Delete forever for enrolled Database Notes in Chatbook Library and the companion home. A returning replica withdraws its offline edits before acknowledging. Restored databases reconcile the independent deletion ledger before showing Notes again. The home supports native attachments with verified ownership and retention, and holds ambiguous selections for review. TASK-1602.8 remains the next Notes milestone for general Settings activation. See Docs/Development/Sync-v2-client.md and the companion design under ADR-313.
Database Notes are available through Settings in the Default workspace. Two Chatbooks and the native server exchanged Notes using their ordinary editors and saved checkpoints, verified a permanent deletion on both replicas, and then exchanged another Note. The browser and protocol qualification, paired server 0e93483bce, and remaining portable-content milestones are recorded in Docs/superpowers/plans/2026-12-01-production-sync-ownership.md. Conversation and message owner work continues under TASK-1602.9 and TASK-1602.10.
Personal Chat v1 now has a separate native Settings selection. Chatbook 8f63de1105 and companion server 4efa3b9287 exchange ordinary conversations, parent-linked messages and responsive Undo/Done through real product stores. Chromium and the mounted Console each opened a message created in the other product. Matching IDs keep both copies for review while unrelated chats continue, and a solo writer verifies its last accepted change after a home restore. See ADR-414, Docs/Architecture/server-sync.md and the paired tests in Tests/Sync_Interop/test_settings_chat_companion.py. Advanced authored sidecars and independently enrolled phone storage remain outside this qualification.
Chat attachments and managed Library originals now have separate Settings choices. Chatbook and the companion home exchanged named mixed files and a multi-chunk WAV through their native owners. A fresh Chatbook reopened both Chat histories and both Library files. The full-account task stays open for the remaining portable families. [File ownership](../decisions/378-native-chat-attachments-and-managed-media-originals.md) · [Paired test](../../Tests/Sync_Interop/test_settings_binary_companion.py)

Reconciled the December 2 records from d94529278c with PR #4140. ADR-414 records the accepted Notes ownership boundary. ADR-401 governs the two installed database histories. Schema numbers and verification runs in the original notes describe the historical builds.

TASK-1602.14 was superseded by TASK-45613 and TASK-30019. TASK-1602.15 and .16 retain their delivered scopes. The original .17 through .22 moved to .32 through .37 in order, preserving the later background sync tasks. TASK-1602.10 still distinguishes the enrolled Console from the separate mobile database. TASK-1602.11 and TASK-1602.32 retain the wider inventory and qualification work beyond the seven families tested in TASK-1602.31.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
