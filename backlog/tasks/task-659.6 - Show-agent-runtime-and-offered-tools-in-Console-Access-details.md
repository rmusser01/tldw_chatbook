---
id: TASK-659.6
title: Show agent runtime and offered tools in Console Access details
status: Done
assignee:
  - '@codex'
created_date: '2026-12-19T22:13:57Z'
updated_date: '2026-12-19T22:34:36Z'
labels:
  - console
  - agents
  - tools
dependencies: []
references:
  - backlog/decisions/416-console-request-tool-visibility.md
  - backlog/decisions/104-token-budgeted-agent-tool-disclosure.md
  - backlog/decisions/417-console-effective-access.md
parent_task_id: TASK-659
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Show which tools the selected chat offers the main agent and explain why the list changes with context. Respect ADR-104 and keep discovery and permissions unchanged.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Access details distinguishes agent availability, direct replies and unavailable or empty tool lists. Label the latest main request, separate runtime and catalog names, and explain discovery and independent permission checks.
- [x] #2 Native and fenced requests reflect actual assembled tool names, including replacements. Helper requests, other chats and late events cannot overwrite the selected run. Clear names on completion and suppress them when model tools are off.
- [x] #3 The read-only display adds no authority, provider calls, schema loads or persisted content. Verify keyboard access, isolation and request behavior and reconcile the obsolete active-tool count in task 659 and the guides.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/416-console-request-tool-visibility.md
Reason: Extend the read-only view in ADR-417 across the request boundary, preserving ADR-104 discovery.

1. Reproduce missing request tool names in the service, bridge and Access details.
2. Observe only names in the main agent request after assembly. Bind updates to one live chat admission and retain the existing first-request count.
3. Render names and runtime status without reading schemas or granting access. Cover replacements, helper isolation, retries and direct replies.
4. Verify the targeted runtime and keyboard paths, static checks and screen budgets. Update guides and parent task 659.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Console Access details now shows the agent runtime and the latest main request’s runtime and catalog tools. Agents/agent_request_execution.py publishes names only through AgentService and the Console bridge. Chat/console_effective_access.py binds updates to a single admission. Chat/console_chat_controller.py distinguishes direct replies and Widgets/Console/console_access.py clears stale views. Helper calls and late callbacks cannot replace a new run’s names.

Followed backlog/decisions/416-console-request-tool-visibility.md and Docs/superpowers/plans/2026-12-19-console-request-tool-visibility.md. Updated the Console guide, architecture and parent criterion to reflect ADR-104 discovery. No change to permission enforcement, schema selection, dependencies or licensing.

130 targeted runtime, bridge, budget and UI tests passed, plus 8 Settings checks and 11 architecture checks. Ruff gate and touched-file suppression check passed. No new formatting or Bandit findings. Repository-wide screen preload remains over its limit of 558. Isolated before and after censuses were identical at 562 modules and 428086 lines. The global suppression gate reports 16 files outside this change. No baselines changed.
<!-- SECTION:NOTES:END -->
