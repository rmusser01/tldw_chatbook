---
id: TASK-45603
title: "Repair Roleplay draft guards, dirty tracking, and optimistic locking"
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-06 21:56'
updated_date: '2026-12-07 00:34'
priority: high
parent_task_id: TASK-45600
labels:
  - roleplay
  - personas
  - data-integrity
  - ux
dependencies: []
documentation:
  - Docs/QA/roleplay-ux-review-2026-12-06.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Eliminate all silent data-loss traps, broken recovery loops, cross-book entry bleed, defeated optimistic locking, and raw DOM-ID validation errors (RP-05, RP-09).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Leaving Roleplay or quitting with unsaved Dictionary settings labels the domain 'dictionary settings' and 'Save and continue' saves cleanly without entering the recovery loop; Ctrl+S saves Dictionary and Lore settings (RP-05).
- [x] #2 Lore settings (including in-flight save workers), Dictionary entries, Lore entries, Policy Rules mini-form edits, attachments_dirty, and unapplied Living Portrait drafts are tracked by the draft guard, and switching Dictionary/Lore rows clears entry forms so unsaved text never bleeds across books (RP-05).
- [x] #3 In-screen discard prompts replace stale 'The tab ... has unsaved changes' copy with screen-accurate wording and properly reset discarded editor state; draft navigation/recovery dialogs adopt SafeModalDismissMixin (RP-05).
- [x] #4 ccp_character_handler.update_character honors the caller's expected_version instead of re-reading DB version, surfaces ConflictError clearly on save failures, maps Character/Persona validation DOM IDs to human labels in $ds-status-error-readable, shows staged avatar status, disables Remove when empty, and clears both image and avatar keys on remove (RP-09).
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Bug fixes for existing draft-guard, validation, and optimistic-concurrency contracts.

1. Extend RoleplayDraftSnapshot, roleplay_draft_guard.py, and action_personas_save() to cover dictionary settings, lore settings (+ in-flight worker), entry forms, attachments, policy inputs, and portrait performance drafts.
2. Clear Dictionary/Lore entry inputs on book change after guarding and update UnsavedChangesDialog wording and discard cleanup.
3. Fix ccp_character_handler.update_character expected_version handling and ConflictError reporting.
4. Map Character & Persona validation field IDs to human labels, split Errors vs Warnings, style in $ds-status-error-readable, and fix avatar staged/remove state.
5. Add/run targeted tests for draft guards, quit guard, validation, and optimistic locking.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Wired action_personas_save() (Ctrl+S) and roleplay_draft_guard.py for Dictionary settings, Lore settings (joining _lore_settings_save_worker_handle and _dictionary_settings_save_completion), attachments_dirty, entry edits, Policy Rules mini-form inputs, and PortraitPerformanceController unapplied drafts, dynamically naming exact dirty domains (RP-05).
- Added LoreSettingsEdited wiring, cleared Dictionary/Lore entry inputs on book switch to eliminate cross-book bleed, updated Roleplay discard prompts to screen-accurate non-tab wording, and migrated RoleplayDraftNavigationDialog / RoleplayDraftRecoveryDialog onto SafeModalDismissMixin + $ds-grid-line (RP-05).
- Fixed ccp_character_handler.update_character to honor caller expected_version / data['version'] and surface ConflictError clearly, mapped raw validation DOM IDs to human labels styled in $ds-status-error-readable (splitting Errors vs Warnings), added staged avatar status & disabled Remove state, and popped both 'image' and 'avatar' on remove (RP-09).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
