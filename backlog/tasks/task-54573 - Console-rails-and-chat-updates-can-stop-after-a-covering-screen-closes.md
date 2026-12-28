---
id: TASK-54573
title: Console rails and chat updates can stop after a covering screen closes
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-28 17:00'
updated_date: '2026-12-28 17:00'
labels:
  - console
  - correctness
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-54387 found that work the Console asks for while another screen covers it can be lost when that screen closes at once. The request stays marked as scheduled, so later requests do nothing. That task repaired the Console's main update only.

Other Console updates keep the same kind of mark: the agent section, both rails, their sections, the workspace tree's hover, the unread reminder and the transcript's trimming of old rows. If one is lost, the user can see that part of the Console stop updating until the Console is rebuilt.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 For each of these updates it is shown, with the order forced, whether a covering screen that closes at once stops it for good, and what the user then sees
- [ ] #2 Every update shown to stop keeps working after such a screen closes, and each has a test that fails on dev without the fix
- [ ] #3 Updates that measure layout still run after a refresh
- [ ] #4 The existing tests of the rails, sections, transcript, agent section and unread reminder pass, or are shown to fail the same way on dev
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Force the order for each update on unmodified dev with a covering screen that never runs what is queued on it.
2. Queue updates that measure layout on the asking widget's own screen; queue the others on the Console itself, as TASK-54387 did.
3. Run the forced tests, the neighbouring tests and preflight, then a local review.
<!-- SECTION:PLAN:END -->
