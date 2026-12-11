---
id: TASK-38730
title: "Console fork-transition census tests are red on dev"
status: Done
assignee:
- '@claude'
created_date: 2026-11-04 02:52
updated_date: '2026-12-10 21:29'
labels:
- follow-up
- tests
- console
priority: medium
references:
- Tests/Chat/test_console_fork_transition_census.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev d204ddce70 (2026-11-03), two tests in Tests/Chat/test_console_fork_transition_census.py fail when the file is run alone: `test_public_fork_transition_inventory_is_bidirectional` and `test_every_public_direct_fork_field_assignment_is_fenced_or_classified`. They were also red on dev 335f984bd2.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both tests pass on dev, with the inventory updated to the real fork transitions rather than loosened
- [x] #2 The task notes say which change left the census stale
- [x] #3 The file runs on a PR lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

1. Run the file alone on current dev (9fc2b5ae5b).
2. If green, find the commit that fixed it and the change that left it stale, and check the lane.

## Implementation Notes

Already fixed on dev; no code change in this task.

- **What left the census stale:** #3346 (merge 18482c1cf7, 2026-11-02) added `ConsoleChatStore.publish_prompt_mixin_attempt`. Its `persisted_message_id`/`parent_message_id` writes run inside `_generation_owner_scope`, which publishes the session's fork marker, so it is a direct fork-transition owner that the inventory did not list.
- **The fix:** 46df0843cf (TASK-38702) added `publish_prompt_mixin_attempt` to `DIRECT_TRANSITION_ROUTES`. That records the route's real transition; no assertion was loosened, and the commit's own negative controls show `_transitioned` going False when the write is hoisted out of the scope. It reached dev with #3396 (447628d08b, 2026-11-05). d204ddce70, where this task saw the reds, does not contain it.
- **Evidence (9fc2b5ae5b):** `run.sh ... pytest Tests/Chat/test_console_fork_transition_census.py -n 4` gave 49 passed. Negative control: deleting the `"publish_prompt_mixin_attempt",` line turned exactly the two named tests red, each with `Extra items in the left set: 'publish_prompt_mixin_attempt'` (2 failed, 47 passed). The line was then restored.
- **Lane (AC#3):** the whole file has run in the PR Fast Lane's "Run the architecture-review tests" step (`.github/workflows/derived-artifacts.yml`) since 2eb06bf200, which also reached dev with #3396. No new lane entry is needed.
