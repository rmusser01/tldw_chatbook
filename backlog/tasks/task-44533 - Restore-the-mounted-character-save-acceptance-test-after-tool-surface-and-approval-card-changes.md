---
id: TASK-44533
title: Restore the mounted character-save acceptance test after tool-surface and approval-card
  changes
status: Done
created_date: 2026-12-02 18:23
priority: low
references:
- Tests/UI/test_console_character_tools_mounted_uat.py
- tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py
- tldw_chatbook/Agents/plain_chat_tool_surface.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:56
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding CX-05 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Running the committed acceptance node against a fresh default profile leaves Full agent tools off. At stage four, the script searches descendants of .approval-row for .approval-row-fast-approve. The test no longer verifies character persistence, avatar metadata, change notification or the redacted approval summary. It times out after its 40-second wait. The trace cannot establish that a user-approved character save fails.

Reached through The targeted mounted UAT starts the normal ChatScreen, scripts model planning and polls for a line-level approval button before deciding the synthetic local card save.. Affected code is test_mounted_console_creates_a_character_through_an_approved_save / ChatApprovalCard.set_batch.

Evidence (measured). The recheck measured 51.48 seconds in the test body, reported stage=4 and one pending approval, after character discovery/load failed on the three-tool light surface. The test sets a model and global permission default at lines 132–154, but not [tools] full_agent_tools_enabled. Lines 212–230 seek the fast control inside the matching row. ChatApprovalCard.set_batch at lines 1639–1645 mounts single-call decisions in a sibling action container, separately from the rows. Completed TASK-32954 had identified this exact UAT as executable AC evidence.

Smallest improvement. Opt this explicitly agent-oriented acceptance scenario into the full tool surface through its disposable persisted profile and use the active card's single-call action associated with the captured round. Preserve the assertions for the redacted preview, saved native row and event. Small test-only change.

Related work. Search for the exact pytest node/file, stage=4/character_save acceptance, .approval-row-fast-approve and the old character tool task across active/done tasks, archive, drafts and original mappings found only Done TASK-32954 documenting prior coverage. Open TASK-41961 names a different transcript suite; Open TASK-34100.5.3.3 is about runtime discovery on a light turn. This is verification drift after Done TASK-32954.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The exact private-profile mounted node passes with local scripted planning and deterministic avatar bytes, proving the native database row and notification after one approval.
- [x] #2 The fixture selects the intended full tool surface before checking the advertised character tools; a missing discovery/load result fails promptly instead of silently advancing stages.
- [x] #3 The approval targets the single visible round through the current action container while retaining the redaction assertions and current light-mode defaults.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the mounted acceptance fixture and trace the current single-call card controls.
2. Select the full agent tool surface on the disposable profile, use the visible round-bound approval action and retain the absence-of-save precondition and persisted result assertions.
3. Verify the mounted UAT against the current production card and default-profile behavior.
ADR required: no
ADR path: N/A
Reason: correct an obsolete test fixture under existing Console surface and approval-card contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The mounted test opts its private profile into the full tool surface and checks real find/load responses at the scripted planning boundary. It approves one visible save from the matching single-call card, checks that no row existed before approval, and verifies the durable native character, exact avatar bytes, notification and redacted summary. The mounted node passed twice; all 86 profile upgrade cases passed across a focused run and one isolated bootstrap-contention rerun.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
