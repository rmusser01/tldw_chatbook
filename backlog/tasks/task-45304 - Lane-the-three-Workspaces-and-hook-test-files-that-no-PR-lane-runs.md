---
id: TASK-45304
title: "Lane three claim-ownership test files that no named PR lane runs"
status: To Do
assignee: []
created_date: '2026-12-06 08:24'
updated_date: '2026-12-06 08:24'
labels:
- follow-up
- ci
priority: medium
references:
- Tests/Workspaces/test_worktree_activity.py
- Tests/Chat/test_native_legacy_hook_handoff.py
- Tests/Workspaces/test_native_change_review_ownership.py
- .github/workflows/derived-artifacts.yml
dependencies:
- TASK-42605
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 32 (TASK-42605 review). A grep of `.github/workflows/derived-artifacts.yml`, `Tests/CI` and `scripts` at dev 69c2bc04d5 finds no mention of these three files, so only a changed-files run or a whole-tree run executes them. TASK-42605 added the tests that pin claim restart copy to them, so a regression there would reach dev unseen by the light tier.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each of the three files runs in a named PR lane (or its absence is justified in the lane census)
- [ ] #2 The chosen lane keeps its profile time margin, with the measured serial seconds recorded
<!-- AC:END -->
