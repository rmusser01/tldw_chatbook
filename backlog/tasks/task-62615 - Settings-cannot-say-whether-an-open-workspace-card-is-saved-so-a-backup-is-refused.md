---
id: TASK-62615
title: 'Settings cannot say whether an open workspace card is saved, so a backup is refused'
status: To Do
assignee: []
created_date: '2026-12-30 08:45'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found on 2026-12-30 by running every backup test file that no workflow names (table: `backlog/docs/backup-tests-without-a-job-2026-12-30.md`, dev 0dd8cc6063).

**Side: the app.** No data is lost: an unknown answer counts as "not safe", so the backup does not start.

**What a user notices.** With a workspace selected under Settings ▸ Workspaces, the check for unsaved work has no answer, even when nothing was changed. A backup or restore that has to pause the app is then refused with "Could not check for unsaved work in: Editor." The message does not name Settings. (Read from `unsaved_work_detail` and its callers in `runtime_maintenance.py`; the refusal was not tried in the running app.)

**Evidence.** `Tests/Backup_Recovery/test_unsaved_editors.py::test_workspace_card_forms_and_picks_count_until_applied` fails right after the card is opened, three times out of three, also alone: `('Editor', 'unknown-editor-state')` instead of nothing. The hidden error is `TypeError: a settings control has no unsaved answer` from `_pane_dirty` in `UI/Settings_Modules/unsaved_state.py`.

**Cause.** 4d713ea880 (2026-12-11) added the description field `settings-workspace-description` to the card. The list of fields in `PANES` for this category still names only the older ones.

**Proof.** With `settings-workspace-description` added to that row, for one run and only in memory, the test passes.

**Direction:** add the field to the `form` row of the category. Check that saving the details clears the answer for the description as it does for the name.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With an unchanged workspace card open, the check for unsaved work finds nothing
- [ ] #2 A changed description counts as unsaved until it is saved or put back
- [ ] #3 The named test passes and covers the description field
<!-- AC:END -->
