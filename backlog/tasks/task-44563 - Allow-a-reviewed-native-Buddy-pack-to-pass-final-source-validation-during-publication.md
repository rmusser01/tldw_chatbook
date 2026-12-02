---
id: TASK-44563
title: Allow a reviewed native Buddy pack to pass final source validation during publication
status: Done
created_date: 2026-12-02 18:24
priority: high
references:
- tldw_chatbook/UI/Navigation/buddy_management.py
- tldw_chatbook/Persona_Buddy/library.py
- tldw_chatbook/Persona_Visual/snapshot.py
- tldw_chatbook/Persona_Visual/publication.py
- tldw_chatbook/Backup_Recovery/persona_visual_participants.py
updated_date: 2026-12-02 19:38
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding UX-08 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Import an unchanged, valid .tldw-persona-vpack from outside the application's artwork staging directory. The local Buddy never installs. The form says the pack changed and asks the user to redownload or retry. Repeating the operation on the same valid bytes fails again.

Reached through Persona Buddy management → Apply a pasted local native pack → review_archive → publish_review → publish_persona_visual → snapshot.is_current. Affected code is BuddyManagementCoordinator.apply_choice, BuddyLibrary.publish_review, read_buddy_archive, publish_persona_visual and native_open.

Evidence (measured). The project's five disk-backed test_pasted_path_imports_independent_artwork cases all failed for absolute, home-relative, doubled-slash and quoted forms. The mounted missing-file recovery case showed the same error for a valid replacement. In a separate absolute-path run the real _pin_source returned identical device, inode, byte count, nanosecond times and SHA-256 on each successful read. Its final call failed in persona_visual_participants.native_open with RecoveryRequired('persona_visual_path_outside_scope'). The rejection occurred before the repository transaction's authority check. The staged artwork and original archive are different sources; the operation admits the former and then requests the latter.

Smallest improvement. Represent the reviewed archive as an explicit read-only input for final revalidation under the existing publication and recovery authority, or pass an equivalent pinned capability through that operation. Preserve source-change refusal, no-follow checks and profile confinement under ADR-126 and ADR-146.

Related work. Regression of completed TASK-32203. Checked native Buddy import, source revalidation, final publication, persona_visual_path_outside_scope and the completed related TASK-32108, TASK-32238 and TASK-34952. No open record covers this scoped re-read of the original stable archive.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An unchanged valid native pack can be imported and selected via each supported pasted path form and after correcting an earlier missing path.
- [x] #2 A changed or replaced archive at the review/publication boundary is still refused; no partial Buddy or selected preference is left behind.
- [x] #3 Backup/recovery admission and unrelated paths remain protected; a mounted regression distinguishes a true source change from an operation-scope failure.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/146-independent-buddy-petdex-publication-and-character-creation.md and backlog/decisions/126-complete-local-backup-and-recovery.md
Reason: preserve exact source identity, staged publication, profile admission and explicit source selection.
1. Reproduce the existing five real pasted path cases and mounted recovery test; trace final currentness through the guarded publication scope.
2. Admit only the exact reviewed source for the final read or recheck it at the proper authority boundary.
3. Verify unchanged and changed/replaced sources, unrelated path isolation, and the supported modal flows.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The reviewed archive now receives exact-path, read-only participant admission during the final publication identity and digest check. Added scope and same-bytes replacement regressions through the real import dialog and documented the retry. All 96 targeted Buddy and participant tests passed across the main run and the rerun of five lifetime probes after creating their fixed debug-log directory. Existing participant Ruff B905 predates this change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
