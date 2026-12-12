---
id: TASK-46503
title: Console video lifetime tests refuse maintenance because an unmounted ChatScreen cannot answer its composer state
status: To Do
assignee: []
created_date: '2026-12-12 21:00'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while burning down TASK-46190 on 2026-12-12 (branch arch/bl-br-reds, dev 02768d14b8).

**Evidence.** `Tests/Backup_Recovery/test_console_video_lifetime.py::test_console_video_native_completion_precedes_core_pause[adoption|generation]` fails at `RuntimeMaintenance.settle_producers` with `RecoveryRequired: needs_user_save_discard`. A probe of `runtime.unsaved_editors()` returns `(UnsavedEditor('Console', 'unknown-editor-state'),)`:
- the test builds `ChatScreen(app)` without mounting it, and that screen is the Console runtime's view;
- `unsaved_editors._console` calls `_editor(runtime.view)`, which calls `ChatScreen.has_unsaved_editor_state()`;
- that raises `TypeError('unknown mounted composer')` because no `ConsoleComposerBar` is mounted (33ba296db7, TASK-36948.3, designed to refuse rather than report clean);
- the caught error becomes `unknown-editor-state`.

The test was last edited on 2026-12-03 (a2813111f5, TASK-41034). No commit that started making an unmounted ChatScreen the runtime view in this setup was found.

**Options:**
- **A (test):** mount the screen in a harness (or detach the runtime view before maintenance), so the Console answers from real controls.
- **B (product):** an unmounted view with no composer has no unsaved composer work, so it reports clean. This weakens a deliberate conservative refusal and needs the owner's agreement.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Both console_video_lifetime nodes pass and still prove that native video completion precedes the core pause
- [ ] #2 Maintenance still refuses with needs_user_save_discard when a mounted Console composer holds an unsaved draft, shown by a test
<!-- AC:END -->
