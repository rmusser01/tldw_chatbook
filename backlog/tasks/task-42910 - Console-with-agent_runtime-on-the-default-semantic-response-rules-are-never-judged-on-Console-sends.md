---
id: TASK-42910
title: >-
  Console: with agent_runtime on (the default), semantic response rules are
  never judged on Console sends
status: To Do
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
- [ ] #2 When a run's own limits truly leave no room for a judge call, the assessment says so in specific copy rather than the generic "Couldn't verify".
- [ ] #3 A test reproduces the default agent-runtime path, red before the fix, and pins that the judge runs within the run's limits.
<!-- AC:END -->
