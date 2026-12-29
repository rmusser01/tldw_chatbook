---
id: TASK-47846
title: Explain a context-budget refusal with its cause and fix
status: Done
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
- [x] #1 The mid-run 'request exceeds model context budget' failure reaches the user through the existing context-overflow copy, naming the model, the window and whether it was assumed, and the fix
- [x] #2 No raw 'exceeds model context budget' sentence remains as the only user-facing text for that failure
- [x] #3 A regression test pins the user-facing copy for an assumed (unverified) window and for a verified one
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
A run stopped mid-way by its planned context budget now ends with copy that names the model, the window it was planned within (and whether that window is assumed), and the fixes: "Agent run stopped: its next request does not fit qwen3-8b's 4,096-token context window (assumed) with room kept for the reply. Run /compact to summarize older turns, start a new chat, or lower Max tokens in Chat settings ▸ Model and generation (Ctrl+O). This model's context window is assumed, not known; if it is larger, set the real value in Settings ▸ Providers & Models (F4)." The assumed-window sentence appears only for an assumed window.

Traced cause (base df15d46b33): the bare row came from `_agent_failure_visible_copy` (console_chat_controller.py:27823) reading the error step's summary. The ceiling is the compact plan's `schema_input_budget_tokens` (first_request_schemas.py:292, window minus reply reserve), checked each round by `_project_instruction_request_fits` (agent_service.py:3218-3264) and raised at agent_request_execution.py:405-418 as a content-free `_ProjectInstructionPayloadError`.

Approach:
- Agents: that raise is now a typed `ContextBudgetExceeded` (agent_models.py). AgentService's terminal catch handles it beside `_ProjectInstructionPayloadError` (still RUN_ERROR, same durable step summary) and sets the transient `RunOutcome.console_context_overflow`, like `console_image_rejection`. The run never sees the window resolution (verified/source), and Agents may not import Console copy (test_agents_chat_boundary), so the error carries only its type.
- Chat: `agent_context_overflow_copy` (console_context_budget_copy.py) reuses `_window_phrase`, `MAX_TOKENS_SETTING` and `_estimate_hint`. It is its own function because the existing alert says "Your message was not sent", which is wrong mid-run. `run_primary` (console_agent_preparation.py, the one path every primary Console run takes, bridge and workflow) words the flagged outcome into `outcome.console_copy` from the turn's resolution. The window is `planning_window(resolution.context_window, ...)`, the same function and inputs the plan was sized with, so an unverified self-hosted window reads 4,096 (assumed). The controller already returns `console_copy` for RUN_ERROR, so console_chat_controller.py is unchanged (0 lines).
- Deviation from plan step 1: only the mid-run raise changed. The two "first request exceeds model context budget" sites (agent_request_execution.py:418-420 and agent_service.py:5589) are unchanged. The Console's pre-send preflight normally refuses those first with the TASK-34350 copy. Old-sentence tests, all left as they are on purpose: Tests/Agents/test_agent_service.py:822 and Tests/Chat/test_console_archive_recovery_followup.py:1578 assert those first-request paths, and Tests/Chat/test_first_chat_capacity.py:193 is a docstring. No test asserted the mid-run sentence.
- Markup: the copy reaches the existing System row and run-state copy, the same path the gateway's `console_copy` already takes. No new notify, tooltip or Button site (check_markup_interpolation OK).
- Docs: Docs/User_Guide/console/chat-basics.md ("When a message doesn't fit the model") gains a paragraph on the mid-run case.

Tests: Tests/Chat/test_console_context_budget_copy.py pins the exact copy for an assumed and a verified window. Tests/Chat/test_console_agent_context_overflow_copy.py[assumed|verified] runs the real bridge, plan and agent loop: a 3,000-token window makes the plan compact, the first reply's long text makes the second request outgrow it, and `_agent_failure_visible_copy` now names the window instead of the bare sentence (both failed first with "Agent run failed: request exceeds model context budget.").

Size ratchets: agent_service.py 7828/7828 (+2), console_chat_controller.py unchanged, chat_screen.py untouched; the other touched modules have no row (<4,000 lines). /verify was not run: this task forbids launching the app.

Files: tldw_chatbook/Agents/{agent_models,agent_service,agent_request_execution}.py, tldw_chatbook/Chat/{console_context_budget_copy,console_agent_preparation}.py, Tests/Chat/test_console_context_budget_copy.py, Tests/Chat/test_console_agent_context_overflow_copy.py (new), Docs/User_Guide/console/chat-basics.md.
Verified 2026-12-19 on fix/task-47846-budgetcopy (base origin/dev 64e6b4b137), scratch profile only. The 341 test files importing a changed module, plus the covering files, ran with -n 4: 395 reds. Of those, 378 are red on base too (mostly "Hooks unavailable" and Console UI tests in the scratch profile). 14 pass when re-run on the branch, and 3 fail or pass the same way on base and branch when run one at a time. The new tests and every old-sentence test are green. Architecture tests, run serially: the module size ratchet is green; the screen ratchet's only red is chat_screen.py (24,710 lines against a 24,690 budget), which is also red on base; and 10 test_persistent_diagnostic_inventory tests hit the 300 s pytest-timeout on a heavily loaded machine. preflight.sh passed in full, its diagnostic-inventory check included. ruff F found nothing, the ruff_gate ratchet passed, and check_markup_interpolation passed.
**P0 integration review fixes (2026-12-20, `fix/console-local-reasoning-p0`):**

- The budget check answered only True/False, so a request whose tokens could
  not be counted, or a model with no usable limit, was worded "does not fit
  the window", and the copy named the plan's window even when the model's
  own limit was the one compared. The check moved to
  `Agents/request_budget_fit.py` (agent_service.py was at its size budget; it
  now delegates, 7,828 -> 7,806, pin lowered exactly) and returns a
  `ContextBudgetExceeded` carrying `cause`, `used`, `available` and the
  model limit when that was the smaller side. `RunOutcome.console_context_overflow`
  carries the refusal; the Console seam names the window actually compared
  and the numbers, and words a count failure or an unusable limit plainly.
- Tests: each cause in `Tests/Agents/test_request_budget_fit.py`; copy per
  cause in `test_console_context_budget_copy.py`; the seam naming the model
  limit and not blaming the window for a count failure in
  `test_console_agent_context_overflow_copy.py`.
**PR #4319 review fixes (2026-12-26):** `RunOutcome.console_context_overflow`
held the `ContextBudgetExceeded` itself, whose traceback pinned the request
payload's frames; it now holds a frozen `ContextOverflowFacts` (cause, used,
available, window_tokens), which `_word_context_overflow` reads. Type hints on
`AgentService._request_budget_refusal` and `_word_context_overflow`. The
`agent_service.py` pin is set to its measure (7,805; the 7,806 row was not
exact). Test: the run's outcome carries the record, not an exception
(`test_console_agent_context_overflow_copy.py`).
**Rebase onto dev 51c7766b23 (2026-12-28):** dev added a failure record
(`persist_failure`) for the project-instruction error that shares this
`except`; the context-budget refusal keeps it too, as it had through the
generic `except Exception` before. Review round 3, Nit 2: the refusal is the
product's on purpose, so it is recorded at WARNING (`persist_failure`'s own
rule); the project-instruction error stays at ERROR. The same test asserts
the one record and its level. `agent_service.py` pin 7,805 -> 7,808.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
