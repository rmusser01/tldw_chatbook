---
id: TASK-45608
title: "Fix Policy Rules, Visual Packs, Workspace Defaults, Buddy/Petdex, and Import/Export"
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
  - buddy
  - import-export
  - ux
dependencies:
  - TASK-45602
  - TASK-45603
documentation:
  - Docs/QA/roleplay-ux-review-2026-12-06.md
  - backlog/decisions/074-portable-actor-packs-and-local-persona-visual-runtime.md
  - backlog/decisions/139-independent-buddy-conversation-and-workspace-bindings.md
  - backlog/decisions/145-reviewed-petdex-import-and-pinned-https.md
  - backlog/decisions/325-workspace-assistant-defaults.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix Policy Rules save-model lie and silent deny-by-default cliff, Persona editor 4-save/2-visual-pack clutter, Workspace Defaults inconsistencies, Buddy/Petdex modal UX, and Persona JSON/.tldw-persona-vpack/Actor Pack Import/Export round-trips (RP-06, RP-17, RP-20, RP-21, RP-29).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PersonasPolicyRulesEditor truthfully communicates immediate persistence (or unified draft commit), replaces Allowed=True default cliff with an explicit Constrain/Deny/Allowlist mode + pre-save warning + inline posture preview, replaces free-text Kind with a human-labeled Select, and styles cleanly with $ds-* tokens (RP-06).
- [x] #2 PersonaProfileEditorWidget clearly distinguishes Chat Reactions vs Buddy Operational States, removes/explains dead Persona Generate buttons, names missing required states on incomplete packs, declutters unrelated archive actions, and WorkspacePersonaDefaultModal pre-checks confirm_read_write on existing read_write defaults without validation traps (RP-21).
- [x] #3 PetdexImportReviewDialog hides raw JSON state editing behind an Advanced collapsible, anchors #petdex-status outside scroll, populates #petdex-source on Choose package; BuddyManagementModal adds file picker and non-error progress status; BuddyConversationModal adds Ctrl+Enter Send and real speaker names; BuddySpeechControls hides 'Buddy speech is off' when off; BuddyCharacterReviewDialog hides warnings checkbox when warnings are empty (RP-20).
- [x] #4 Persona JSON exports cleanly re-import via roleplay_import_sniff.py / RoleplayChoiceModal, top-level .tldw-persona-vpack import disambiguates Persona Visual Pack vs Character conversion, default import filter includes .md/.markdown, rejection toasts include sniffed.reason, and ActorPackImportReviewDialog uses plain field labels, collapses empty sections, and lands on the imported actor (RP-17, RP-29).
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A (implements ADRs 074, 139, 145, 146, 325)
Reason: Fixes UX traps, import round-trips, and copy/disclosure defects within existing schemas.

1. Redesign PersonasPolicyRulesEditor controls, pre-save deny-by-default warning, Kind Select, honest persistence copy, and posture preview.
2. Clarify Visual Identity vs Persona Visual headings/buttons/incomplete-state messages and fix WorkspacePersonaDefaultModal read_write re-confirmation.
3. Polish PetdexImportReviewDialog, BuddyManagementModal, BuddyConversationModal, BuddySpeechControls, and BuddyCharacterReviewDialog.
4. Add persona JSON sniff/import, .tldw-persona-vpack disambiguation, .md default filter, sniffed.reason in toasts, and plain-English ActorPackImportReviewDialog.
5. Verify with policy rules, workspace persona, buddy, petdex, actor pack, and import sniff/app tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Updated PersonasPolicyRulesEditor with honest immediate-persistence copy, narrowing-only subtitle, human-labeled Kind Select (Tools vs Skills), default-unchecked allowlist checkbox with proactive pre-save deny-by-default warnings naming Tools vs Skills, inline posture preview, has_unsaved_inputs(), and $ds-* BUNDLED_CSS (RP-06).
- Clarified Chat Reactions vs Buddy Operational States headings, added Persona Generate tooltips, listed missing required states on incomplete packs, and pre-checked confirm_read_write on existing read_write defaults in WorkspacePersonaDefaultModal (RP-21).
- Collapsed PetdexImportReviewDialog raw JSON into an Advanced collapsible, anchored #petdex-status outside scroll, populated #petdex-source on file pick; added Browse picker & non-error applying status to BuddyManagementModal; added Ctrl+Enter Send & real speaker names to BuddyConversationModal; hid 'Buddy speech is off' when off (CB-6); hid empty warnings checkbox in BuddyCharacterReviewDialog (RP-20).
- Added Persona JSON sniff & import round-trip, 2-option .tldw-persona-vpack top-level disambiguation (Install Visual Pack vs Convert to Character), .md/.markdown in default import filter, sniffed.reason in refusal toasts, and humanized/auto-landing ActorPackImportReviewDialog (RP-17, RP-29).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
