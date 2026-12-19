---
id: TASK-45841
title: Propose a read-only workspace folder pin in Console
status: In Progress
assignee:
  - '@codex'
created_date: '2026-12-10'
labels:
  - console
  - workspaces
  - approvals
dependencies:
  - TASK-45840
---

## Description

Let the assistant propose an exact read-only folder pin for the current workspace and leave lasting access to the user's separate decision.

## Acceptance Criteria

- [x] The user can review the exact folder, workspace, read-only mode and applicable Change Review disclosure before pinning.
- [x] The registry records only an approved binding and settles conflicting or duplicate Settings and Console actions atomically.
- [x] Later turns see the saved folder under normal workspace and tool policy.
- [x] Skip ends the proposal for that folder for this turn. The assistant continues other work without retrying the pin or saving a binding.

## References

- [ADR-382](../decisions/382-console-approved-external-folder-access.md)
- [Implementation plan](../../Docs/superpowers/plans/2026-12-10-console-external-folder-access.md)

## Implementation Plan

Execute task 4 in the [implementation plan](../../Docs/superpowers/plans/2026-12-10-console-external-folder-access.md). The typed decision names the reviewed folder and workspace. The existing registry and Change Review observer handle the saved binding after approval. [ADR-382](../decisions/382-console-approved-external-folder-access.md)

For the Skip follow-up, reproduce the ambiguous result at the model boundary, distinguish a reviewed Skip from a failed proposal, and verify single-proposal behavior with live search and read turns.

ADR required: no
ADR path: backlog/decisions/382-console-approved-external-folder-access.md
Reason: The existing decision already governs pin approval. This fix clarifies the outcome without changing file authority.

## Implementation Notes

Console uses a separate typed decision for read-only pins. The registry shares one immediate transaction with Settings for the exact binding, duplicate access mode, workspace lifecycle, and Change Review snapshot. It notifies the existing observers after commit, and the Console receipt reports a committed save even if the user stops the turn.

The pin and registry tests cover post-commit Stop, stale consent, the later-turn binding snapshot, and concurrent overlapping adds. The broader milestone gate returned 32 passes and one compact dark-theme Settings repaint failure that reproduced at the same assertion on the pre-pin commit. The follow-up mounted approval check passed 10 tests. [ADR-382](../decisions/382-console-approved-external-folder-access.md)

The PR review follow-up uses the pin proposal’s workspace name in the approval and verifies it again during the insert transaction. The approval card keeps Browse visible with Inspect open at 80 × 24. Folder selection and Skip use verified directory identity, and the review distinguishes literal backslashes from control-character escapes. These changes implement the existing ADR-028 and ADR-382 pin contract.

The Console pin tool now distinguishes an explicit Skip from a failed proposal. It tells the model to continue without trying another reference for that folder this turn. The existing [ADR-382](../decisions/382-console-approved-external-folder-access.md) identity checks still enforce the decision. A Console regression test captured the original ambiguous refusal. All 105 targeted tests passed. In five live DeepSeek Flash trials, each Skip produced one proposal and no binding. One trial skipped before the read and still returned the correct file code.
