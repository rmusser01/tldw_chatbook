---
id: TASK-73119
title: Workspace card text not saved yet is dropped when Settings is shown again
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 18:30'
labels:
  - settings
  - workspaces
  - data-loss
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Settings ▸ Workspaces rebuilds its page from the registry each time the screen is shown again, and after most actions on the card. Text typed on the card and not saved yet is replaced by the stored values without a question. The worst case: a backup is refused with "Unsaved work: Settings.", the user goes back to save the description, and the text is already gone.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Coming back to Settings from a screen or dialog opened over it (Backup & Restore, a confirmation) keeps text typed on the workspace card (name, description, folder path, SSH fields, exclusion path, index choices)
- [x] #2 With nothing unsaved, coming back still shows workspace changes made elsewhere
- [x] #3 Show archived, Set active and the folder actions keep the text of the open workspace; a field whose value was just added is cleared, text typed since is not
- [x] #4 Opening a workspace from the list, or View archived, asks Stay or Discard before it drops unsaved text, and does not ask when there is none
- [x] #5 Kept text never overwrites a name or description changed elsewhere meanwhile
- [x] #6 The Settings guide describes the behaviour
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a mounted test and in the running app on a scratch profile
2. Skip the rebuild on resume while the pane holds unsaved text, through the backup check's own pane check
3. Put unsaved text back when the same workspace's card is rebuilt, at the one place panes are rebuilt
4. Ask before a row or View archived opens another card over unsaved text, as RAG profiles and Theme do
5. Update the guide, run the affected suites and preflight, have the change reviewed
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Text typed on the workspace card now survives a rebuild of the same card, and opening another card asks first.

**Approach**
- Resume: `_maybe_refresh_workspaces_pane_on_show` skips the rebuild while the pane holds unsaved text. It asks the backup check's own `pane_dirty` (renamed from `_pane_dirty`; `delivered=False` leaves out the "edit still on its way" refusal). With nothing unsaved it rebuilds as before.
- Same-card rebuilds (Set active, Show archived, folder and SSH actions): `SettingsRegion.recompose`, the one place panes are rebuilt, takes the unsaved text and puts it back on the new card of the same workspace. Fields nobody typed in show the registry's current value. A typed name or description keeps the record it was typed over, so Save still refuses to replace a change made elsewhere.
- A field whose value was just added (folder path, exclusion path, SSH fields) is cleared. SSH fields are cleared only where they still hold what was submitted, because the add runs in the background; its button stays disabled until it lands.
- Another row, or View archived: Stay / Discard, as RAG profiles and Theme ask. Undo archive no longer moves the selection over unsaved text.
- `description` is now a form field of the WORKSPACES row in `unsaved_state.PANES`: the same text as in the TASK-62615 branch, on purpose.

**Known limits**
- Switching to another category or tab still drops the text (the leave question is PR 3974, TASK-43118). Archiving the open workspace drops it after its confirmation.

**Added with the review of PR #4713**
- A row, or View archived, pressed while the pane is being rebuilt now waits until that is done (`_after_unsaved_text`). Before, the half-built fields could not tell: it could ask although nothing was unsaved, or open the other card and drop typed text without asking. Undo archive keeps the open card then.
- Spaces around a text, which Save trims, no longer count as unsaved (`value_of`). Before, a description saved with such spaces could ask until the pane had been rebuilt.
- An SSH add that ends behind a rebuild no longer clears fields a later add is using.
- Regression tests: `Tests/UI/test_settings_workspace_unsaved_text.py` and, for Undo archive, `test_workspace_archive_review_regressions.py`.

**Verified** (2026-12-30, on dev caee454485; the affected suites and the app check again on dev f56e9d40ee, whose #4457 moved the SSH editor into `ssh_workspace_actions.py`)
- In the running app on a scratch profile. Before: a typed description was gone after Backup & Restore and after Set active, and another row opened without a question. After: it stays through Backup & Restore and Show archived; the row asks; Stay keeps it; Discard shows the stored text on reopening; no question after Save details.
- `Tests/UI/test_settings_workspace_unsaved_text.py`: on the unfixed code 12 of its 14 cases fail; the other two call methods that are new here. All 14 pass with the change.
- The Settings workspace, SSH, search and backup-check suites and the tests CI selects pass, except tests that are red on dev too: `test_every_rendered_setting_is_in_the_search_index` and `test_speech_provider_form_fields_match_the_panel_source` (same failure on both copies), and `test_settings_workspace_exclusions.py`, which lacks the `bootstrap_profile` marker and so cannot start locally. With the marker and longer pauses both of its tests pass.
- `test_dirty_state_line_renders_without_a_new_row_at_211x44` (Console Behavior banner) is flaky under load: it reads the banner after one pause. Repeated alone it failed once in six runs here and once in six on unchanged dev, both times one edit behind.
- Reviewed by an Opus subagent; its findings are fixed, the unnecessary question only with PR #4713. The later move of the SSH lines into `ssh_workspace_actions.py` was tested, not reviewed again.

**Files**: `settings_screen.py`, `Settings_Modules/workspace_details.py`, `ssh_workspace_actions.py`, `unsaved_state.py`, `workspace_archive.py`, `Widgets/Settings_Widgets/project_index_binding_card.py`, the new test file, `Tests/UI/test_workspace_archive_review_regressions.py` (its fake screen needed `_active_category_id`, which Undo archive now reads), `Docs/User_Guide/settings.md`.
<!-- SECTION:NOTES:END -->
