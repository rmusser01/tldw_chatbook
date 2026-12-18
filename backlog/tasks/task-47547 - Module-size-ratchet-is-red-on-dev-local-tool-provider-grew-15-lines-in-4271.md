---
id: TASK-47547
title: "Module size ratchet is red on dev: local_tool_provider.py grew 15 lines in #4271"
status: Done
assignee: ['@claude']
created_date: '2026-12-18 08:45'
updated_date: '2026-12-18 08:45'
labels:
  - dev-red
  - tests
  - architecture
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Architecture/test_module_size_ratchet.py::test_module_does_not_grow_past_its_budget[tldw_chatbook/Agents/local_tool_provider.py]` fails on dev e171617dd6: the file has 5,673 lines against a 5,658 budget.

The growth came from #4271 (merged 2026-12-18 07:19Z). Its two commits rewrote `search_external_files`'s tool description and added parameter descriptions: tool copy only. The light tier skips this file, so the ratchet first ran on PR #4274, whose dev smoke job runs it because #4274 edits the ratchet file. That job's log (run 50250206155, job 154987121191) shows `FAILED Tests/Architecture/test_module_size_ratchet.py::test_module_does_not_grow_past_its_budget[tldw_chatbook/Agents/local_tool_provider.py]` (`5673 <= 5658`) at 07:58:21Z. The job was later cancelled at its time limit, so the run's conclusion reads cancelled. Every PR that touches the ratchet file fails the same way until dev is fixed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The size ratchet passes on dev.
- [x] #2 The budget row says why it grew: the measured size, the dev commit and the PR.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The new lines are model-facing tool descriptions, with no logic to move into a controller. So the row is raised to the measured 5,673, following the 2026-12-12 precedent in the same row's comment (#4079, also a light-tier merge).
<!-- SECTION:NOTES:END -->
