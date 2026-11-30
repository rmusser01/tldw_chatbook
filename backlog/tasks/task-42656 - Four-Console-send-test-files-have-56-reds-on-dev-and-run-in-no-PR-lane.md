---
id: TASK-42656
title: "Four Console send test files have 56 reds on dev and run in no PR lane"
status: To Do
assignee: []
created_date: 2026-11-28 21:35
updated_date: 2026-11-29 16:32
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
| `Tests/UI/test_console_prompt_queue.py` | 4 (4-6, see below) |
| `Tests/Chat/test_console_default_send_capture.py` | 1 |

The same nodes failed on dev 2df861ec7d in an earlier run of the same files.

The counts are from one run. `Tests/UI/test_console_prompt_queue.py`'s 4 is the low end: three runs each on dev 9ab5622f3d and on PR #3717's tip b9a333385b gave 6, 6, 4 and 6, 6, 5 failed of 72 (2026-11-28, `-n 4`). All of them are among these 7 nodes, and no other node failed:
- `test_wired_queue_admission_freezes_view_source_filter[busy]`, `[edit]` and `[race]`;
- `test_wired_queue_rejects_wrong_owner_before_draft_or_queue_mutation[busy]`, `[edit]` and `[race]`;
- `test_dirty_queue_edit_vetoes_navigation_and_preserves_text`.

Three of the 7 failed in all six runs (`freezes_view_source_filter[edit]`, `rejects_wrong_owner[busy]` and `dirty_queue_edit`); the other four are intermittent (`rejects_wrong_owner[edit]` and `[race]` 5 of 6, `freezes_view_source_filter[race]` 3, `[busy]` 2). A later run of that file on dev 9ab5622f3d (2026-11-29, `-n 4`, load 9) failed 8: those 7 and `test_navigation_confirmation_is_pure_and_preserves_manager_edit`, which is intermittent too.

TASK-42680 (filed by PR #3769, merged after this task was written) also covers `Tests/UI/test_console_prompt_queue.py`, with five of those nodes red in CI's light tier. Do that file there and keep the other three here; close the two together if one change fixes both.

Also red on dev and on no PR lane: `Tests/UI/test_console_restored_dispatch_recovery.py::test_restored_recovery_can_discard_after_refusal[retry_anyway]` (2026-11-29, 6 of 6 runs of the file at `-n 4` on dev f25b733e25, and 6 of 6 on PR #3717; 2 of 3 alone): `gateway.resolve_calls` stays 0 after the press, also when the test waits 5 seconds for it, so the cause is not the test's single pause.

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
- [ ] #3 The four files and the restored-recovery node pass on dev under the scratch-profile wrapper, and each runs in a PR lane
<!-- AC:END -->
