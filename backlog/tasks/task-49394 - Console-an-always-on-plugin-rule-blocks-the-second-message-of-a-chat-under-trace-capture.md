---
id: TASK-49394
title: 'Console: an always-on plugin rule blocks the second message of a chat under trace capture'
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-26 00:23'
labels:
  - console
  - plugins
  - trace
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With trace capture on (the default) and a plugin whose rule is always on, the first message of a chat is answered and the second stops at the "Trace capture blocked" card with `unsupported_surface_change`. Measured in the real app on `dev` 03ada2ae09 with plain messages. The rule is sent as its own message each time and is not saved, so the second request no longer holds the first one's copy. Prompt hook context had the same problem until TASK-33620.1.18.1.9 gave it its own trace component.
Found while working on TASK-49393.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With capture on and an always-on plugin rule enabled, several messages in one chat are answered and captured
- [ ] #2 A test drives at least two messages with the real plugin service and trace factory, and fails on the old code
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Extend the TASK-49393 harness: an always-on rule, several messages, both lanes, asserting on the sent and the captured call.
2. Join the rule to the user's own row after the text transforms, so it is that saved message's text transform, as a skill's text is. No new trace component: the row then has nothing to vanish.
3. Cover image messages, prompt mix-ins and the replay actions.
<!-- SECTION:PLAN:END -->
