---
id: TASK-52013
title: Keep approved hooks in force when config.toml is saved empty
status: Done
assignee:
  - '@claude'
created_date: '2026-12-27 20:05'
updated_date: '2026-12-28 08:15'
labels:
  - console
  - hooks
  - security
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Console run hooks are commands the user approves once. Guard hooks can refuse a prompt or a tool call, so ADR-197 wants them to fail closed: when the hooks cannot be checked, nothing is sent.

A config.toml that another program empties while the app runs breaks that. Editors empty a file for a moment while they save it, and a full disk can leave it empty for good. An empty file parses, to nothing, and so counts as "no hooks configured":

- The message goes out without the approved hooks, and so do its tool calls. Nothing on the screen says so.
- The stored approval is deleted, so the hook needs review again after the file is put back.

A file that is missing for a moment, as when a program saves by deleting and creating it, does the same. The app's own settings reader already treats both as an unfinished edit and keeps the running settings.

Seen in the running app on dev 775ee6d037 on 2026-12-27: a guard hook refused a prompt, config.toml was emptied, and the same prompt then reached the model.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With an approved hook and a config.toml that is empty, holds only comments or is missing, a send and a tool call are refused, also in a profile that is not the default one
- [x] #2 The "Review hooks" window then names the file, says that it holds no settings, and says what to do, also for someone who emptied it on purpose
- [x] #3 The stored approvals stay. After the file is put back, "Retry refresh" clears the refusal and the kept message can be sent
- [x] #4 "Retry refresh" while the file holds no settings does not replace the running settings with the defaults
- [x] #5 Without an approved hook, a config.toml without settings changes nothing: the message is sent
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce it in the running app with a scratch profile.
2. Let the strict hook read say whether the file held any settings, from the same read that gives the hook section. A second read could see the finished save and miss it. `config.py` is at its size limit, so no line may be added there.
3. In `HookPermissions`, refuse such a file when the running profile's store holds an approval for it, before the approvals are compared with the file. Treat a store that cannot be read as holding one.
4. Stop "Retry refresh" from publishing a file without settings as the running settings.
5. Tests for the owner and for the Console window, then the same steps in the running app.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A `config.toml` without settings (empty, only comments, or missing) no longer reads as "no hooks" while approved hooks exist.

- **`config.py`:** `HookConfigSnapshot.profile_data_dir` is `None` when the file held no settings, from the same locked read as the hook section. No line added.
- **`HookPermissions._current()`** raises `_ConfigWithoutSettings`, a `ValueError`, before the approvals are compared with the file, if the running profile's store holds an approval for this config path or cannot be read. Every consumer already refuses on that error, as for a file that does not parse. The file cannot name its profile, so the running profile's store is the one read.
- **`snapshot()`** names the file and says what to do. **`recover()`** ("Retry refresh") does not publish such a file: the defaults would replace the running settings, and a custom profile would switch to a store without the approval.
- **Unchanged on purpose:** a hook that was never approved does not hold the send. A file with settings but no `[hooks]` section still counts as a removal, so saving any setting is the way out after emptying the file on purpose. An approved hook that was later switched off still counts.

**Checked in the running app** (scratch profiles, dev d8a2a5b27f plus this change, 2026-12-27): empty, comment-only and missing file with an approved guard hook; "Retry refresh" while empty and after restoring; "Reset state" and "Not now"; the same with `users_name = "alice"`; an emptied file without an approved hook still sends; saving one setting releases the send. The bug itself was reproduced first on dev 775ee6d037. The new tests fail on the old code, except the one for "no approval changes nothing".

**Known limits, older than this change:**
- Any setting the app saves while the file is empty writes a file with only that setting, and quitting writes a missing file anew. The hooks then count as removed. Measured at service level. The guide and ADR-197 say so.
- `require_workflow_hooks_idle` reads the file itself and allows a workflow start in this state. Workflow runs are off by default.

**Files:** `tldw_chatbook/config.py`, `tldw_chatbook/Agents/hook_permissions.py`, `Tests/Agents/test_hook_permissions.py`, `Tests/UI/test_console_initial_hook_review.py`, `Docs/User_Guide/console/agent-runs-and-tools.md`, `backlog/decisions/197-console-hook-configuration-review.md`.
<!-- SECTION:NOTES:END -->
