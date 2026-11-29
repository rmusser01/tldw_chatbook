---
id: TASK-41049
title: "The remaining screens report their own unsaved-editor state"
status: In Progress
assignee: ['@claude']
created_date: 2026-11-15 02:03
updated_date: 2026-11-29 20:05
labels:
- follow-up
- architecture-review-2026-10-25
- architecture
- backup-recovery
- ui
priority: low
references:
- tldw_chatbook/Backup_Recovery/unsaved_editors.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-36948.3 gave ChatScreen a public `has_unsaved_editor_state()`, so the backup unsaved-work probe (`Backup_Recovery/unsaved_editors.py`) no longer reads ChatScreen's private fields.

The probe still reads private fields or DOM ids of:
- LibraryScreen and LibraryFileNotesWorkspace;
- SettingsScreen and PersonasScreen;
- STTSWindow, SpeechPlaygroundPane and the stts_screen module;
- ScreenStateStore;
- the app-hosted Console attachment stash.

TASK-36948.3's notes list each line. If any of these owners renames a field, the probe guesses or refuses.

On Settings the probe already answers "unknown-editor-state" for every category except Overview and Storage, because `_clean_settings_form` raises TypeError("unqualified settings form"). TASK-1378.1's review found this, and it predates that task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each listed screen or widget reports its unsaved state through a public method
- [ ] #2 unsaved_editors reads no private field of those owners, pinned by a guard like TASK-36948.3's
- [ ] #3 Settings gives a real answer for every category instead of unknown-editor-state
- [ ] #4 The probe's existing tests pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
One commit per owner, each leaving `Tests/Backup_Recovery/test_unsaved_editors.py` green. Each owner gets a public `has_unsaved_editor_state()` (ChatScreen's name, return type and thread rule): True dirty, False clean, and a raised `TypeError` naming the reason when the state cannot be proved, which the probe maps to "unknown-editor-state". The probe still gates on the exact type first and still checks the answer is a bool.

1. **Settings.** Today, in this order: drafts (shape-checked), the Speech snapshot, the staged panel states, then, only when all are clean, the form: pane swap pending is unknown, a cached Speech draft without its snapshot is unknown, Overview (card present) is clean, Storage compares each live Input with its loaded value, every other category is unknown.
   - `SettingsScreen.has_unsaved_editor_state()` delegates to `UI/Settings_Modules/unsaved_state.py`, loaded lazily. The drafts, Speech and panel-state steps move there unchanged and keep their order.
   - AC#3: a table names every `SettingsCategoryId` and how each editable control in its pane is held: staged into the draft by its Changed handler (clean once that message was delivered; an undelivered one is unknown), an inline form (compared with the value it was composed with), instant apply (a save in flight or failed is not clean), or view state (filters and pickers, which the probe's retained check already calls view state). A control no row names, a category no row names, and a dialog open over Settings are unknown.
   - The categories that are not showing are asked too (`_category_has_unsaved_changes` for each, plus the saves and staged picks kept on the screen).
   - Panels that own their edits answer for themselves: Hooks, Web Search, raw TOML, Theme, Splash, Agents, Speech.
   - Tests: one per category (pristine is clean; every enabled control, edited, is not clean), a category added without a row fails a test and answers unknown, Save and Revert, the pane swap, drafts kept for another category, a save in flight.
2. **Library** (`LibraryScreen`): note session snapshot, then the prompts mutation flag (unknown, label "Library prompts"). Two answers, so a typed result. **LibraryFileNotesWorkspace**: save_state membership, then the live editor text against the opened body. The retained receipt check gets a public name.
3. **Personas**: dirty or unknown, never clean.
4. **Speech**: STTSWindow (transition, adopted preset, active pane), SpeechPlaygroundPane, the stts_screen axes helper's public name.
5. **ScreenStateStore**: a public read of the kept snapshots that keeps the owner-thread assertion.
6. **Console attachment stash**: the app-level accessor next to its writer.
7. **Guard** (AC#2) in `Tests/Architecture/test_participants_public_names.py`: per owner, no attribute read, getattr string or query_one DOM id of that owner's private names; shown red per owner. An owner that raises, or lacks the method, is unknown, tested per owner.
8. Covering tests, ratchets re-pinned to the measured value, preflight, serial Tests/Architecture, live check, User Guide.
<!-- SECTION:PLAN:END -->
