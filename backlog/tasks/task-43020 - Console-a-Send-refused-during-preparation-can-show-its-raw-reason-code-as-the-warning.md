---
id: TASK-43020
title: 'Console: a Send refused during preparation can show its raw reason code as the warning'
status: To Do
assignee: []
created_date: '2026-11-29 06:30'
labels:
  - console
  - ux
  - copy
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by code reading during TASK-42680's review. Not yet observed in the running app. Code is cited as of dev c1eb4691ab; paths are under `tldw_chatbook/`.

**Why.** When the Console refuses a Send or a queued prompt while preparing it, the composer shows a warning that should tell the user what happened and what to do. For most `RecoveryRequired` refusals, that warning is the internal reason code itself, such as `console_capture_source_not_ready` or `mcp_source_selection_changed`, instead of a sentence. `RecoveryRequired` reasons are bounded codes meant for logs and branching, not user copy. A bare code also does not tell the user that their draft was kept.

**Where.**
- `_preparation_refusal_detail` in `UI/Console_Modules/prompt_queue.py` turns a preparation error into the notice text and the refusal's `detail`.
- It has copy for one reason only, `console_snapshot_owner_changed` ("Chat or settings changed while preparing Send. Your draft was kept; send again."). Every other error returns `str(error)`.
- Its five call sites in that module all pass the result to `self._notify(detail, "warning")`.
- The capture and queue modules this path calls can also raise:
  - `RecoveryRequired("console_capture_source_not_ready")`
  - `RecoveryRequired("mcp_source_selection_changed")`
  - `RecoveryRequired("mcp_source_not_installed")`
- Plain `RuntimeError` messages on the same path are already written as user copy (for example "Console preparation source unavailable; Send again."). Those are not this task's concern.

**Related.**
- TASK-41507 and TASK-41903 stop specific senders from hitting `console_capture_source_not_ready`. They do not touch the copy shown when a refusal does happen.
- TASK-42950 is a separate defect on the queue-manager edit path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each `RecoveryRequired` reason the Send and queue preparation path can raise reaches the composer as plain-language copy that says the draft was kept and what to do next
- [ ] #2 A reason with no copy of its own gets generic refusal copy, never its raw code; the code is still recorded in the log
- [ ] #3 Refusal messages that are already user copy are shown unchanged
- [ ] #4 Tests pin the copy for each known reason and the generic fallback
<!-- AC:END -->
