---
id: TASK-42910
title: >-
  Console: with agent_runtime on (the default), semantic response rules are
  never judged on Console sends
status: In Progress
assignee: []
created_date: '2026-11-28 19:40'
labels:
  - console
  - response-rules
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A semantic response rule, one that needs the judge model, is never checked after an ordinary Console reply with the default configuration. The reply is marked "Couldn't verify", and no judge request is made. Only literal rules work by default, so the semantic half of response rules may never have worked for a stock install.

Mechanism (code trace on the branch for TASK-33620.1.1, based on dev 267318a175):
- After an agent-runtime reply, the Console records the run's remaining budget for response rules (`console_agent_reply` -> `ResponseRuleRuntime.record_generation_budget` -> `ConsolePromptQueueCoordinator.record_native_budget`).
- `ConsolePromptQueueCoordinator.native_helper_deadline` then returns no deadline whenever that remaining budget has `max_total_tokens > 0`.
- `ResponseRuleRuntime.assess_completed` takes a judge lease only with a deadline. So every semantic rule is saved unverified with the reason `helper_capacity_unavailable`, whether or not the emergency stop is on.
- On a stock config the cap is never zero: `Config_Files/default_config.toml` sets `agent_max_total_tokens = 25000000` (0 means unlimited), and `DEFAULT_CONSOLE_MAX_TOTAL_TOKENS` is 25,000,000. `[console] agent_runtime` defaults to on.

Evidence (live, 2026-11-28: real app, claude-haiku-4-5 through the review proxy, isolated profile es12, one global semantic rule seeded through the app's repository API):
- With the default `agent_runtime` on, a reply made 1 request at the proxy (the chat only), and its assessment's reason was `helper_capacity_unavailable`.
- With `[console] agent_runtime = false`, each reply made 2 requests (the chat, then exactly 1 judge request).
- Proxy log and screens: `tools/evidence/bd5/ES/95-99*`.

Whether the condition was meant to keep helper spend inside a token-capped run, or is an inverted check, is the first thing to settle. Either way, the default experience should not silently skip every semantic rule.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With the default configuration, a semantic rule is judged after a Console reply, shown live at the proxy as one judge request per reply.
- [x] #2 When a run's own limits truly leave no room for a judge call, the assessment says so in specific copy rather than the generic "Couldn't verify".
- [x] #3 A test reproduces the default agent-runtime path, red before the fix, and pins that the judge runs within the run's limits.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Settle the open question from the code: the refusal is deliberate, not inverted. `native_helper_deadline` says "an auxiliary input's actual token spend is not known preflight; refuse when it cannot be admitted within a finite token balance". It treats every finite balance as unknowable, and the stock 25,000,000 cap is finite, so every judge call is refused.
2. Make the spend known preflight instead: one judge call is already bounded (at most 64 KiB of rules and cases, a fixed instruction, 4,096 output tokens). Name that bound (`MAX_JUDGE_CALL_TOKENS`) and admit the judge when the run's remaining token balance holds it, on all three budget paths (native agent settlement, hook terminal budget, direct continue/retry budget). An unlimited balance (0) keeps today's behaviour.
3. When a run's own limits leave no room (exhausted, balance below one judge call, wall time spent), save the semantic rule unverified with a specific reason (`run_limit`) and show specific status copy, instead of the generic `helper_capacity_unavailable` / "Couldn't verify".
4. Tests: a real Console turn through the real agent runtime and the stock budget asserts one judge request inside the run's limits (red on dev: `helper_capacity_unavailable`, 0 requests); a too-small balance asserts no request and the `run_limit` reason; unit tests for the bound and the status copy.
5. Update `backlog/docs/console-response-rules.md` and the Console User Guide paragraph.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The refusal was deliberate, not inverted: `native_helper_deadline` refused any finite token balance because "an auxiliary input's actual token spend is not known preflight". It is known: one judge call sends at most 64 KiB of rules and cases plus a fixed instruction and asks for at most 4,096 output tokens, and a token covers at least one byte of text. `MAX_JUDGE_CALL_TOKENS` (73,728) names that bound, and `judge_deadline_in_run` (in `response_rules/models.py`) admits a judge call when the run's remaining balance holds it and at least `MAX_HELPER_SECONDS` (30 s) of the run's time limit is left (0 still means unlimited). The native agent budget, the hook terminal budget and the direct continue/retry budget all use it. `native_helper_deadline` now also says whether a refusal was the run's own limits; `assess_completed` then saves the semantic rule with reason `run_limit`, and `rule_status` shows "Couldn't verify: too little agent run budget left" (or "· some checks not run: too little agent run budget left" beside a literal verdict). A parent that is no longer current, a full helper pool or waiting input still give the old generic result.

Two review fixes keep the bound and the copy true. First, the judge request goes out with no thinking settings (`ResponseRuleEvaluator._batch` clears `thinking_effort` and `thinking_budget_tokens`; calibration uses the same path). An Anthropic session with thinking on used to raise the judge's output cap: `_anthropic_thinking_config` sets max_tokens to budget + 1,024 when the budget is at or above it (5,120 at medium, 33,792 at max on claude-sonnet-4-5, more for an explicit budget). Clearing was chosen over reserving the resolved cap: the reservation would depend on provider, model and session settings that the admission check does not have, and the judge returns a short JSON verdict that its 4,096-token cap was sized for. Clearing (not "off") is valid on every provider and model, including the always-on families that refuse "off"; models that think by default still think inside the cap, which Anthropic counts toward max_tokens. Second, a judge needs the run's wall time to hold its whole 30 s limit. Before, a judge admitted with seconds left timed out at the run's deadline and was reported as the generic "some checks unavailable"; now an admitted judge can only time out on its own limit, and too little time left gives `run_limit`.

Files: `Chat/response_rules/models.py` (bound and helper; `MAX_JUDGE_INPUT_BYTES` moved here from `evaluator.py`), `evaluator.py` (`RUN_LIMIT_UNVERIFIED_REASON`; the judge request's thinking settings cleared), `runtime.py`, `Chat/console_prompt_queue_coordinator.py`, `UI/Console_Modules/response_rules.py`; docs `backlog/docs/console-response-rules.md`, `Docs/User_Guide/console.md` and one sentence in the run-budget section of `Docs/User_Guide/console/agent-runs-and-tools.md`. Tests: `Tests/Chat/test_response_rules_runtime.py` (real `ConsoleAgentBridge`/AgentService turn with the stock budget: one judge request, the request's bytes plus output cap within `MAX_JUDGE_CALL_TOKENS`, which is within the run's remaining tokens, and the lease ending by the run's deadline; a balance one token short of a judge call: no request, `run_limit`; a tool-calling run with two model turns: one judge request; a regenerate, which records its budget on the direct path (`record_generation_budget(turn_id=None)`), with the stock budget and with a balance short of a judge call; a run with less than 30 s of wall time left: no request, `run_limit`), `test_response_rule_corrections.py` (coordinator, native and hook paths, 16 cases including wall time under and over the judge's limit), `test_response_rules_transport.py` (the judge request at a loopback Anthropic endpoint, thinking at medium, max and an explicit 60,000 budget: no `thinking` and max_tokens at most 4,096; a plain helper request with the same settings still gets budget + 1,024, as a control), `test_response_rules_semantic.py` (the bound covers the largest request), `Tests/UI/test_console_response_rules.py` (status copy; a mounted Console send with the agent runtime on: one chat request then one judge request over the provider HTTP transport). `Tests/UI/response_rules_fixtures.py` gained an `agent_runtime` keyword (default off, as before).

First verification, 2026-12-11, branch `fix/task-42910-semantic-rules-judge-by-default` on base origin/dev 82280a724f (Windows, private-profile runner): the runtime test and the mounted test fail on dev's product code (`helper_capacity_unavailable`, 0 judge requests) and pass with the fix. The 23 response-rule, hooks-continuation and coordinator test files under `Tests/Chat` and `Tests/CI/test_response_rules_critical_gate.py`: 522 passed, 33 failed, 5 errors; the same 38 nodes fail on dev's product code too (Windows-local: hook command launch, the GoalBindingRef path check, and a `"response_rules/runtime.py"` frame-path match that never matches a Windows path). The four response-rule UI files: 65 passed, 1 failed (`test_rule_phase_events_project_only_the_mounted_current_session[rebuild]`, a known local flake; alone in alternating rounds it passed 3 of 3 with the fix and failed 1 of 3 on dev). `Tests/Architecture/test_module_size_ratchet.py` passed, the ruff gate passed, and preflight passed apart from the Canvas Mermaid check, which fails on this machine.

After the coordinator rebased the branch onto origin/dev 647f3e6484 (head 1dd7f5f388), the coordinator re-ran the four response-rule files (runtime, corrections, semantic, the UI file): 136 passed, 2 failed, both local and not from this branch (`test_a_cancel_during_the_stop_read_does_not_leave_checking_shown` fails on unchanged dev too; `test_rule_phase_events_project_only_the_mounted_current_session` flakes on both sides).

Review fixes, verified 2026-12-11 to 2026-12-12 on the same branch, rebased onto origin/dev 647f3e6484 (head 1dd7f5f388 plus these fixes; Windows, private-profile runner, -n 2). Red first: with the PR head's product code (no review fixes), 6 of the new and changed tests fail: the 3 Anthropic transport cases (the judge body carried `thinking` and max_tokens 5,120 at medium), the wall-time runtime test, and the 2 coordinator cases with less than 30 s left. With dev's admission logic (origin/dev `runtime.py` and `console_prompt_queue_coordinator.py`), the 4 new runtime tests fail (0 judge requests; `helper_capacity_unavailable` instead of `run_limit`); the direct-path and tool-run tests pass at the PR head, since they cover behaviour the PR already had. With the fixes, the new and changed tests pass (25 passed). The touched and related files (runtime, corrections, transport, semantic, builder, goal intersection, `Tests/CI/test_response_rules_critical_gate.py`, `Tests/UI/test_console_response_rules.py`): 362 passed, 5 failed, 5 errors. Errors: the 5 goal-intersection GoalBindingRef cases (Windows path check, as before). Failures: `test_a_cancel_during_the_stop_read_does_not_leave_checking_shown` (as before); `test_rule_phase_events_project_only_the_mounted_current_session` [rebuild] and [maintenance] (the known flake); `test_mapped_learning_phase_and_stop_follow_live_helper[size0]` (a 5 s wait under load; it passed when re-run); `test_chat_and_canonical_settings_open_the_same_scoped_manager` (failed in two -n 2 batches; alone, alternating with dev's product code for 2 rounds, it passed 2 of 2 on each side). After moving the thinking clear inside the judge's error handling, the transport, corrections and semantic files plus those two UI tests: 140 passed, 1 failed (the settings test, as above). `Tests/Architecture/test_module_size_ratchet.py`: 215 passed. The ruff gate passed. Preflight passed apart from the Canvas Mermaid check, which fails on this machine.

AC #1 is not ticked: the live check against a real model through the review proxy was not run here; the mounted test counts requests at the provider HTTP transport instead.

Open, not changed here: the judge's own spend is not deducted from the run budget. A native repair runs with the pre-judge remaining (`admit_machine_followup` passes `agent_run_budget_maximum: budget` from `chain.native_budget`), a hook follow-up takes the parent's `terminal_budgets` entry untouched (`schedule_continuation`), and each follow-up's answer is judged again. With k follow-ups the run spends at most the cap B by itself; every judge needs B - spend >= 73,728 when it starts, so all k + 1 judges together add at most k x 73,728 past B (if the last answer is judged, spend before it was at most B - 73,728; if not, at most k judges ran). That is 147,456 tokens with two native repairs (`MAX_NATIVE_CORRECTIONS`) and 221,184 with three follow-ups (the shared `MAX_SHARED_CONTINUATIONS`), plus the agent loop's own allowance to finish the model call that crosses the cap. A single run with no follow-up never passes the cap for the judge. The data for a deduction is already there: each judge lease reports its actual provider usage when it settles (`RuleHelperLease._settle` -> the pool's `usage_sink`, recorded per lease by `ConsoleRuntime.ensure_response_rules`).
<!-- SECTION:NOTES:END -->
