---
id: TASK-76419
title: Settings Workspaces panels raise when removed before their children mount
status: Done
assignee:
  - '@claude'
created_date: '2026-12-31 16:55'
updated_date: '2026-12-31 17:35'
labels:
  - bug
  - ui
  - settings
  - workspaces
  - flaky
dependencies:
  - TASK-1214
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two panels on Settings ▸ Workspaces look up their own children in `on_mount`: `WorkspaceChangeReviewPanel` and, in each folder row, `ProjectIndexBindingCard`. If a panel is removed right after it was added (for example, the user leaves Settings while the page is still being built), the children never exist and the lookup raises `NoMatches` out of `on_mount`. The card also queues its first status load for after the next refresh; if it is removed by then, that load looks for fields that are gone and raises the same error. The app then beeps and shows a "Something went wrong in …" notice for each panel, over the page the user moved on to. Under `run_test` the error ends the app, so CI fails at random: UI Fast Lane (14) on PR #4669 (Library code only), run 52871480022, `test_settings_workspaces_category.py::test_create_rename_archive_unarchive_flow`. Same cause as TASK-1214.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Removing the Change Review panel or a folder's index card before its children mount does not raise or show an error notice
- [x] #2 A status load the card queued does nothing once the card is removed
- [x] #3 A panel that mounts normally still shows its status and keeps polling
- [x] #4 Regression tests force these orders and fail on the unguarded version
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the order in Textual 8.2.8 and force it in a test, without relying on load.
2. Return from `on_mount` when the panel has no children.
3. Do nothing in the card's queued `reload_status` when the card is gone (found in review).
4. Check the other panels in `Widgets/Settings_Widgets/` for the same shape.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Cause, read from Textual 8.2.8: `Widget.mount` adds no children to a widget that is pruning or closing, but `MessagePump._pre_process` still sends `Mount`. The children are registered together and leave only when the panel's own loop exits, so `if not self.children: return` in `on_mount` is exact: a panel that stays always has them.

Second path, found in review: `ProjectIndexBindingCard.on_mount` queues `reload_status` with `call_after_refresh`, which hands it to the screen on top. That can run after the card is gone, and `is_mounted` never goes back to false, so `_launch` read missing fields. `reload_status` now returns when the card is pruning or closing, like `_confirm_semantic` beside it. `WorkspaceChangeReviewPanel`'s queued call already checks that it is attached.

Effect in the app: `TldwCli._handle_exception` keeps the app open (TASK-32533) and shows an error notice, so this was a false alarm for users, and a crash only under `run_test`.

Tests: `Tests/UI/test_settings_panel_mount_order.py` forces both orders; all three cases fail with `dev`'s version of the two files. Checked in the real app beside plain `dev` (base 0b4d4f54b8, 2026-12-31), with each panel held for 4 s before it builds its children: leaving Settings gave two notices and two `unhandled_exception` log lines on `dev`, none with the fix.

Same shape, left alone: `ModelSearchPicker.on_mount` (`UI/Settings_Modules/providers_models_card.py`) and four dialogs in `Widgets/Settings_Widgets/tool_pack_import_review.py`. None is on the Workspaces page.

Files: `workspace_change_review.py`, `project_index_binding_card.py` (both `Widgets/Settings_Widgets/`), the new test file.
<!-- SECTION:NOTES:END -->
