---
id: TASK-49663
title: Replace selected groups in a different profile that already has a tool_sandbox folder
status: Done
assignee: []
created_date: 2026-12-25 21:30
updated_date: 2026-12-26 00:45
labels:
- backup
priority: high
dependencies:
- TASK-48975
references:
- tldw_chatbook/Backup_Recovery/restore_groups.py
- Tests/Backup_Recovery/test_rollback_restored_run_files.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Replace restore of selected groups ("conversations", "workspaces") into a different profile refuses with `selected_absence_mapping_required` as soon as that profile has a `tool_sandbox` folder, even an empty one. The app creates this folder in ordinary use, so most used profiles are affected. The only way left is a restore into a separate profile.

The backup records which run-file folders the source profile did not have. Those records are named by a hash of the folder's full path, so they never match the same folders of a profile stored elsewhere.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Replace of the conversations and workspaces groups succeeds in a different profile that has an empty `tool_sandbox` folder, and its later rollback succeeds
- [x] #2 Run files of the target in `.local-command-runs` or `agent_history`, when the source did not have that folder, are listed for removal, kept in the safety copy, and brought back by a later rollback
- [x] #3 Run files of the target in a folder that the source did have are preserved, as in a Replace of the same profile
- [x] #4 A recorded folder that is not at its known place in the source or target profile is still refused
- [x] #5 `Docs/Backup-and-Recovery.md` describes the behavior
- [x] #6 A folder inside the target's `tool_sandbox` that the source did not have is refused at review, before a Replace starts
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce: back up profile A with conversations and local run files, replace profile B that has an empty `tool_sandbox`, once at planner level and once through the real service.
2. Name each profile's fixed run-file folders from its own settings and accept a source folder only when its hash equals the recorded id.
3. Match a target row to the source's record by that place; leave everything else refused.
4. Test the refusals, the same-profile case and a real Replace with a later rollback.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** The id of an `agents.history` row is a hash of the folder's full path. `selected_absent_target_ids` compared these ids between profiles at different paths, where they can never be equal. The same comparison failed inside one profile when a run folder was added after the backup: the folder matched, the files in it did not.

**Fix.** `run_file_ids` (`Agents/recovery.py`) maps a profile's fixed run-file folders to their ids from its settings and reads no files. `selected_absent_target_ids` builds this map from the archived settings, so a source folder counts only if its hash equals the id in the backup, and looks up each target row by the same place in the matched profile. The three callers in `restore_plan.py` pass the archive.

**Still refused** with `selected_absence_mapping_required`: a source whose folders cannot be worked out from its archived settings (another home folder without a full data path), a custom `[tools] file_sandbox_root`, folders bound to a workspace, and settings that cannot be read.

**Folders inside `tool_sandbox`.** With only the id fix, the real `used-sandbox` run showed that a folder in there could be listed for removal, but not undone: the rollback needs `tool_sandbox` itself in the safety copy, and `publication._prepare` accepts folders only for persona artwork (`safety_scope_capability_unavailable`). The Replace started and stopped in `recovery_required` before it published anything. The matcher now refuses this at review. It also refuses an empty new folder of the same profile, which the old code matched by its own id. Support for run-file folders in the safety copy is not part of this task. AC 2 was narrowed and AC 6 added for this.

**Tests.** `test_other_profile_run_files.py` covers the planner, including the refusals. `test_rollback_restored_run_files.py` got the real-service cases `empty-sandbox` and `used-sandbox`. On the old code `empty-sandbox` stops with `selected_absence_mapping_required`.

ADR required: no. Reason: it repairs how an existing rule finds its rows; the backup format and the rule stay the same.
<!-- SECTION:NOTES:END -->
