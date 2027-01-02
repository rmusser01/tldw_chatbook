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
- [x] #6 Save details never reports text as saved that it did not send
- [x] #7 The Settings guide describes the behaviour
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
- Second review, before landing (2027-01-01):
  - Save details sends a kept field also when its text equals the value it was typed over but not the stored one; it said "saved" without saving.
  - An SSH add that lands during a pane swap is finished after the swap, so its used fields stay cleared and its button is enabled again.
  - Index choices applied by the replaced card looked unsaved forever. Each status load now takes the applied choices as the card's baseline, rewrites only a field nobody has changed (each on its own), and choices count as unsaved by meaning (`docs;` is `docs`). A third review found that two earlier forms of this fix could rewrite half-typed text, or lose an edit made while Apply was landing; a fourth, that editing one field kept the other from showing the applied choices; a fifth, that text put back after the new card's first load left the other field on the old choices, so only the edited fields are put back over a card that has loaded.
  - Not done: asking about a persona or tool profile picked and not applied. Switching cards drops such a pick on purpose (`test_settings_workspace_assistant_journeys.py`), so changing that is a separate product decision.

**Known limits**
- Switching to another category or tab still drops the text (the leave question is PR 3974, TASK-43118). Archiving the open workspace drops it after its confirmation.
- Index choices typed back to the earlier applied ones are replaced by the next status load when the card never saw its Apply land (Apply pressed twice, or another action during it). Same as before this change.
- A row pressed in the instant the pane is being rebuilt can ask although nothing is unsaved. Nothing is lost.

**Verified** (2026-12-30, on dev caee454485; the affected suites and the app check again on dev f56e9d40ee, whose #4457 moved the SSH editor into `ssh_workspace_actions.py`)
- In the running app on a scratch profile. Before: a typed description was gone after Backup & Restore and after Set active, and another row opened without a question. After: it stays through Backup & Restore and Show archived; the row asks; Stay keeps it; Discard shows the stored text on reopening; no question after Save details.
- `Tests/UI/test_settings_workspace_unsaved_text.py`: on the unfixed code 12 of its 14 cases fail; the other two call methods that are new here. All 14 pass with the change.
- The cases added for the later reviews fail without their fixes and pass with them, except two that only add cover and were never seen red: a model typed while another is chosen, and the old choice typed back while Apply lands. The Save fix was also checked in the running app: it refused, kept the text and left the other change alone.
- `test_a_settings_form_nothing_stages_counts_until_it_is_saved` (Dreams form) is flaky under load, on unchanged dev too: it reads the check after one pause, while the edit is still queued.
- The Settings workspace, SSH, search and backup-check suites and the tests CI selects pass, except tests that are red on dev too: `test_every_rendered_setting_is_in_the_search_index` and `test_speech_provider_form_fields_match_the_panel_source` (same failure on both copies), and `test_settings_workspace_exclusions.py`, which lacks the `bootstrap_profile` marker and so cannot start locally. With the marker and longer pauses both of its tests pass.
- `test_dirty_state_line_renders_without_a_new_row_at_211x44` (Console Behavior banner) is flaky under load: it reads the banner after one pause. Repeated alone it failed once in six runs here and once in six on unchanged dev, both times one edit behind.
- Reviewed by an Opus subagent; its findings are fixed, except the unnecessary question named above. A second Opus review on dev 9e7e276319, after the SSH lines moved, found nothing that blocks landing; three of its four minor findings are fixed, each with a test; the fourth is the "Not done" above.

**Files**: `settings_screen.py`, `Settings_Modules/workspace_details.py`, `ssh_workspace_actions.py`, `unsaved_state.py`, `workspace_archive.py`, `Widgets/Settings_Widgets/project_index_binding_card.py`, the new test file, `Tests/UI/test_workspace_archive_review_regressions.py` (its fake screen needed `_active_category_id`, which Undo archive now reads), `Docs/User_Guide/settings.md`.
<!-- SECTION:NOTES:END -->
