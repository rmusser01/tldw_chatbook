---
id: TASK-659
title: Agent and sub-agent settings screen (general and per-workspace)
status: Done
assignee:
  - '@codex'
created_date: '2026-07-25'
updated_date: '2026-12-19T22:52:54Z'
labels:
  - agents
  - settings
  - ui
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let users see the selected chat’s capabilities and control how much work a Console message can start. Keep run limits in Settings → Console Behavior, with General defaults and individual overrides for named workspaces. Explain the effect of helper launches on provider turns and warn when a tool deadline can expire before MCP returns.

Show the tools offered to the main agent in Console Access details. The original proposal assumed a fixed active-tool count. ADR-104 replaced that limit with context-based tool discovery. Tool permissions remain separate from the run budget.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A settings surface exists for agent behavior, following the established per-domain settings-module pattern rather than adding a monolithic screen
- [x] #2 Console Access details shows the agent runtime state and the latest main request’s runtime and catalog tools read-only. Discovery follows the context budget in ADR-104.
- [x] #3 The run-budget knobs are editable: tool-calling rounds per message, step backstop, wall-clock backstop, max sub-agents, token spend ceiling, and per-tool-call timeout
- [x] #4 Coordinated caps cannot be set into an unreachable state: raising rounds without a sufficient step backstop is either prevented or auto-sized, since a fence round costs 3 steps (N rounds need `3*(N-1)+1`); the invariant currently pinned by `test_console_budget_step_cap_admits_a_full_model_turn_run` holds for any user-set combination
- [x] #5 Sub-agent behavior is separately visible and configurable, and the screen states the worst-case provider-turn arithmetic (`rounds * (1 + max_subagents)`) so the cost consequence of a change is not hidden
- [x] #6 Settings resolve per-workspace with a general default: a workspace override wins where set, the general value applies otherwise, and the effective value in force is shown
- [x] #7 Changing a setting takes effect on the next run without an app restart, and is validated at the boundary (no value can produce a budget the runtime rejects or that makes a cap unreachable)
- [x] #8 The per-tool-call timeout cannot be set below MCP's own worst case without an explicit warning — lowering it re-opens the abandoned-thread double-execution window documented on `RunBudget.max_tool_call_seconds` (TASK-327)
- [x] #9 Unit tests cover: resolution precedence (workspace override vs general default), the coordinated-cap validation, and that a saved value actually reaches the next run's `RunBudget`
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/405-workspace-console-run-budgets.md
Reason: This review verifies the existing decisions in ADRs 104, 314, 405, 406, 415, 416 and 417. It introduces no new runtime or storage contract.

1. Map all nine parent criteria to the completed children and current Settings, Console and runtime code.
2. Verify General and workspace saves, effective limits, turn and step validation, helper costs, MCP warnings and read-only access with targeted tests. Address any gaps against the existing decisions.
3. Check documentation and static analysis. Record the evidence and any unrelated baseline failures before closing the parent.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
TASK-659.6 follows ADR-104 and ADR-423. The original active-tool count was retired in TASK-15261. Access details shows the changing request surface for the selected chat. Settings owns limits and permissions.

Reviewed all nine parent criteria across TASK-659.1 through TASK-659.6. Console Behavior provides seven editable limits through UI/Screens/settings_screen.py and UI/Settings_Modules/workspace_budgets.py. Console Access details shows current runtime and request tools under ADR-424 and ADR-423. The context budget governs discovery under ADR-104.

Settings validates the final General and workspace turn/step pairs before saving. Chat/console_agent_bridge.py resolves overrides first, caps incompatible legacy values and preserves stricter admission limits. Helper estimates use the attainable turns and launch count. A positive deadline below the MCP execution window plus five seconds warns about duplicate work. Human review pauses the timer. See ADR-314, ADR-422, backlog/decisions/405-workspace-console-run-budgets.md and ADR-406.

Extended Tests/UI/test_settings_agent_budget_journeys.py to carry a keyboard save through an existing Console bridge and check the persisted primary run budget. Beta received five model turns and inherited three helper launches. Moved blocking test file reads off the event loop and added the worked example to Docs/User_Guide/console/agent-runs-and-tools.md.

Verified 106 distinct targeted tests, including the full-turn runtime invariant and an 80×24 keyboard journey. The first compact run timed out in the final resize after the save assertions. Starting Tab traversal within the budget section and resizing to the other size and back removed redundant work. The rerun passed in 196 seconds with the same 300-second timeout.

Ruff, formatting, Bandit on the changed test and whitespace checks passed. The repository Ruff gate passed. The suppression check still flags the same 16 files as the earlier review. The screen preload comparison for TASK-659.6 found the same 562 modules before and after, above the 558 threshold. This closeout changes tests, documentation and Backlog only. No baseline, shipped code, dependency or license changes.

Pre-merge review fixes: refused budget saves show workspace names literally, so markup in a name cannot end the app. The Tools inspector uses the workspace helper limit. Access reports no tools for character chats and shows an update that lands while its dialog opens. An over-large duration inherits the General limit. An archived workspace's invalid draft value reverts to its saved one instead of blocking the save.
<!-- SECTION:NOTES:END -->

## Notes

Complements TASK-656 (surfacing `agent:builtin` tool permissions in a UI). These two should almost certainly share one screen — permissions and behavior are the same operator question — so whichever ships second should extend the first rather than adding a parallel surface.
