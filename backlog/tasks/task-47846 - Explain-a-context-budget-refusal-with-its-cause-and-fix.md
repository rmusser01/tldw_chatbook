---
id: TASK-47846
title: Explain a context-budget refusal with its cause and fix
status: In Progress
assignee:
- '@claude'
created_date: 2026-12-19 20:38
labels:
- console
- agents
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When an agent round outgrows the planned context budget the Console shows only 'Agent run failed: request exceeds model context budget.' It names neither the window (or that it was assumed), Max tokens, nor where to fix it. The Console already has copy that does this well for pre-send refusals (context_overflow_alert_copy: names the model, the assumed window and Settings ▸ Providers & Models / Max tokens).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The mid-run 'request exceeds model context budget' failure reaches the user through the existing context-overflow copy, naming the model, the window and whether it was assumed, and the fix
- [ ] #2 No raw 'exceeds model context budget' sentence remains as the only user-facing text for that failure
- [ ] #3 A regression test pins the user-facing copy for an assumed (unverified) window and for a verified one
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Agents: raise a typed `ContextBudgetExceeded` (agent_models) at the two context-budget raise sites in agent_request_execution; AgentService's terminal catch maps it to RUN_ERROR as before and flags the outcome (`RunOutcome.console_context_overflow`, transient like `console_image_rejection`). The durable step summary is unchanged.
2. Chat copy: add a mid-run variant beside `context_overflow_alert_copy` in console_context_budget_copy.py, reusing its window phrase, Max-tokens pointer and assumed-window hint.
3. Chat seam: in `run_primary` (console_agent_preparation.py, the one path every primary Console run takes), render that copy into `outcome.console_copy` from the turn's resolution (model, `context_window` through `planning_window`, the same window the plan used). The controller already shows `console_copy` for RUN_ERROR, so console_chat_controller.py is not edited.
4. Tests first: pure copy pins (assumed and verified), a run through the real bridge whose second round outgrows a compact plan showing the new copy at `_agent_failure_visible_copy`, and deliberate updates to tests asserting the old sentence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
