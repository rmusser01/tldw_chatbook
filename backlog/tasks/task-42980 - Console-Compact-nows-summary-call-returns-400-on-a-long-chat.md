---
id: TASK-42980
title: 'Console: Compact now''s summary call returns 400 on a long chat'
status: To Do
assignee: []
created_date: '2026-11-29 06:07'
labels:
  - console
  - compaction
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the TASK-42130 live check (2026-11-28, isolated profile, Anthropic claude-haiku-4-5 through the review proxy). On origin/dev c1eb4691ab, a chat whose saved history holds 2,000 short messages (appended through the DB API, then one captured send) fails Compact now with 'Compaction failed and nothing changed: the summary call failed at the provider'. The app log records 'Anthropic request failed; status=400' for the summary call (the detail is redacted). The same flow with 600 messages compacts ('Conversation memory updated') on dev and on the TASK-42130 branch, and 20 messages gives the expected 'no summary would both fit under the target size' note. The branch run at 4,002 messages also logged a 118,875 ms UI-loop stall in build_compaction_messages (json iterencode) before the call; dev was not measured at that size. Long chats are exactly the ones Compact now exists for, and a failed compaction leaves every later send carrying the whole history.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause of the 400 at about 2,000 messages is identified from the provider's error, with the request shape that triggers it
- [ ] #2 Compact now on a chat of at least 2,000 saved messages either commits a memory or reports a cause-specific failure, verified live with a real model
- [ ] #3 Building the compaction request for a 4,000-message chat does not stall the UI loop for more than the app's stall budget, measured
<!-- AC:END -->

## Identity

Filed 2026-11-28 from the TASK-42130 live check. The backlog CLI offered TASK-42681; a sweep of every ref's task paths and every worktree found a maximum of 42950, so this task takes 42980.
