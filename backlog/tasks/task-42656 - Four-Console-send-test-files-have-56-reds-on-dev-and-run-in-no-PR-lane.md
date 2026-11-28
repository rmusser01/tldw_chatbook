---
id: TASK-42656
title: "Four Console send test files have 56 reds on dev and run in no PR lane"
status: To Do
assignee: []
created_date: 2026-11-28 21:35
updated_date: 2026-11-28 21:35
labels:
- follow-up
- tests
- console
priority: medium
references:
- Tests/Chat/test_console_async_mcp_snapshot.py
- Tests/UI/test_console_send_draft_snapshot.py
- Tests/UI/test_console_prompt_queue.py
- Tests/Chat/test_console_default_send_capture.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 29 (2026-11-28) while verifying the #3717 takeover and TASK-42655. On dev cf788f548e, under the scratch-profile wrapper at `-n 4`, these four files give 56 failed and 117 passed:

| File | Failures |
|---|---|
| `Tests/Chat/test_console_async_mcp_snapshot.py` | 32 |
| `Tests/UI/test_console_send_draft_snapshot.py` | 19 |
| `Tests/UI/test_console_prompt_queue.py` | 4 |
| `Tests/Chat/test_console_default_send_capture.py` | 1 |

The same nodes failed on dev 2df861ec7d in an earlier run of the same files.

The sampled failures are of at least three kinds:
- `AttributeError: 'ConsoleChatController' object has no attribute '_compose_local_provider_async'`: a test patches a method that no longer exists;
- `RuntimeError: Console preparation source unavailable; Send again.`;
- `RuntimeError: console_skill_trust_source_changed`.

Four `send_draft_snapshot` nodes are also flaky (7-9 of 9 red across three runs).

None of the four files is a whole-file PR-lane target. Only four `send_draft_snapshot` nodes are in `scripts/ui_pr_gate_census.txt`, and none of them is red. So CI does not show these reds. Whether each kind is a stale test, a local-environment trap (compare TASK-42650's per-test config redirect) or a product defect is not yet known.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every red node is classified with evidence as a stale test, a local-environment trap or a product defect
- [ ] #2 Stale tests are updated to the current API with their assertions kept or explicitly retired with the commit that changed what they pinned; product defects are fixed or filed
- [ ] #3 The four files pass on dev under the scratch-profile wrapper, and each runs in a PR lane
<!-- AC:END -->
