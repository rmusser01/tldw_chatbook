---
id: TASK-41032
title: "test_runtime_tool_names is red on dev: its expected set lacks list_peer_agents and send_to_peer"
status: In Progress
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: 2026-11-29 10:11
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- agents
priority: medium
references:
- Tests/Agents/test_agent_models.py
- tldw_chatbook/Agents/agent_models.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Agents/test_agent_models.py::test_runtime_tool_names` pins the exact `RUNTIME_TOOL_NAMES` set. On 2026-09-29, 7212692c8b (TASK-33430) added `list_peer_agents` and `send_to_peer` to the runtime set but not to the test, and the test has failed ever since with "Extra items in the left set". Re-checked alone on dev ecad404bd4 (2026-11-15).

The file runs on no PR lane, so every agent-runtime change has to subtract this red by hand. TASK-36950.1 did so in Phase 4.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test passes on dev and still pins the exact set (not a subset check)
- [ ] #2 The file runs on a PR lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

1. Check from history that `list_peer_agents` and `send_to_peer` joined `RUNTIME_TOOL_NAMES` on purpose (ADR-199, TASK-33430).
2. Reproduce the red, then add both constants to the test's exact expected set. Keep the equality; change no product code.
3. Run the file whole, and list the lane entry AC#2 needs for the coordinator (no workflow edit on this branch).

## Implementation Notes

**History.** Both names were added on purpose. ADR-199 (`backlog/decisions/199-scoped-peers-durable-progress-and-wakes.md`) decides the child-only `list_peer_agents` and `send_to_peer` capabilities, and TASK-33430 (7212692c8b, 2026-09-29) implements them. A second exact pin of the same set, `test_install_skill_runtime_tool.py::test_install_skill_name_in_runtime_tool_names`, got both names two days later (41d1ac7d10); it runs on a PR lane, so its red was seen. `test_agent_models.py` runs on none, so its red was not.

**Change.** The expected set now holds `LIST_PEER_AGENTS_TOOL_NAME` and `SEND_TO_PEER_TOOL_NAME`, still compared with `==`. The two names it listed twice (`REPORT_TO_SUPERVISOR_TOOL_NAME`, `READ_AGENT_MESSAGES_TOOL_NAME`) are listed once. No product code changed.

**Red/green** (`Tests/Agents/test_agent_models.py`, `-n 4`): before, 1 failed and 58 passed ("Extra items in the left set: 'list_peer_agents', 'send_to_peer'"); after, 59 passed, and the install-skill pin passes beside it.

**AC#2 is open.** No lane names the file. The entry it needs is `Tests/Agents/test_agent_models.py` whole (59 tests, 2.2 s of wall time at `-n 4`) in a `derived-artifacts.yml` step; `Tests/Agents/test_install_skill_runtime_tool.py`'s step fits. Workflow files are not edited on this branch; the coordinator batches lane entries in their own PR. The task stays In Progress until that entry lands.

**Files:** `Tests/Agents/test_agent_models.py`.
