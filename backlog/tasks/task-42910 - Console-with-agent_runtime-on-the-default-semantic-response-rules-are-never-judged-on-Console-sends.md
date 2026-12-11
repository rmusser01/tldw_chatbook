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
The refusal was deliberate, not inverted: `native_helper_deadline` refused any finite token balance because "an auxiliary input's actual token spend is not known preflight". It is known: one judge call sends at most 64 KiB of rules and cases plus a fixed instruction and asks for at most 4,096 output tokens, and a token covers at least one byte of text. `MAX_JUDGE_CALL_TOKENS` (73,728) names that bound, and `judge_deadline_in_run` (in `response_rules/models.py`) admits a judge call when the run's remaining balance holds it and the run's time limit has not passed (0 still means unlimited). The native agent budget, the hook terminal budget and the direct continue/retry budget all use it. `native_helper_deadline` now also says whether a refusal was the run's own limits; `assess_completed` then saves the semantic rule with reason `run_limit`, and `rule_status` shows "Couldn't verify: too little agent run budget left" (or "· some checks not run: too little agent run budget left" beside a literal verdict). A parent that is no longer current, a full helper pool or waiting input still give the old generic result.

Files: `Chat/response_rules/models.py` (bound and helper; `MAX_JUDGE_INPUT_BYTES` moved here from `evaluator.py`), `evaluator.py` (`RUN_LIMIT_UNVERIFIED_REASON`), `runtime.py`, `Chat/console_prompt_queue_coordinator.py`, `UI/Console_Modules/response_rules.py`; docs `backlog/docs/console-response-rules.md` and `Docs/User_Guide/console.md`. Tests: `Tests/Chat/test_response_rules_runtime.py` (real `ConsoleAgentBridge`/AgentService turn with the stock budget: one judge request, the request's bytes plus output cap within `MAX_JUDGE_CALL_TOKENS`, which is within the run's remaining tokens, and the lease ending by the run's deadline; a balance one token short of a judge call: no request, `run_limit`), `test_response_rule_corrections.py` (coordinator, native and hook paths, 12 cases), `test_response_rules_semantic.py` (the bound covers the largest request), `Tests/UI/test_console_response_rules.py` (status copy; a mounted Console send with the agent runtime on: one chat request then one judge request over the provider HTTP transport). `Tests/UI/response_rules_fixtures.py` gained an `agent_runtime` keyword (default off, as before).

Verified on base origin/dev 82280a724f (Windows, private-profile runner): the runtime test and the mounted test fail on dev's product code (`helper_capacity_unavailable`, 0 judge requests) and pass with the fix. The 23 response-rule, hooks-continuation and coordinator test files under `Tests/Chat` and `Tests/CI/test_response_rules_critical_gate.py`: 522 passed, 33 failed, 5 errors; the same 38 nodes fail on dev's product code too (Windows-local: hook command launch, the GoalBindingRef path check, and a `"response_rules/runtime.py"` frame-path match that never matches a Windows path). The four response-rule UI files: 65 passed, 1 failed (`test_rule_phase_events_project_only_the_mounted_current_session[rebuild]`, a known local flake; alone in alternating rounds it passed 3 of 3 with the fix and failed 1 of 3 on dev). `Tests/Architecture/test_module_size_ratchet.py` passed, the ruff gate passed, and preflight passed apart from the Canvas Mermaid check, which fails on this machine. AC #1 is not ticked: the live check against a real model through the review proxy was not run here; the mounted test counts requests at the provider HTTP transport instead.

Open, not changed here: the judge's own spend is not deducted from the remaining budget a later native repair inherits, so chat + judge + repair can pass the cap by the judge's spend (at most 73,728 tokens). Before this change no judge ran under a finite cap, so the question did not arise.
<!-- SECTION:NOTES:END -->
