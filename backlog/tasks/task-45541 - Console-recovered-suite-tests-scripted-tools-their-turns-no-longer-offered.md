---
id: TASK-45541
title: Console recovered-suite tests scripted tools their turns no longer offered
status: Done
created_date: 2026-12-07 20:46
labels:
- tests
- follow-up
- console
priority: medium
updated_date: 2026-12-07 20:48
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 12-05 and 12-07 nightlies failed ten Console tests in the PR lane's recovered suites. Seven were in test_console_child_preset_fallback_trace.py, two in test_console_goal_dispatch.py, and one was the route census in test_console_request_provenance_routes.py. Bisect over e339b62031..5aa16719b8 found 704454a45e first bad (TASK-44532, 12-02): reviewed runs now refuse a tool the turn did not offer, runtime tools included. The fallback tests' first send planned on an unverified 4096-token window, where the worker preset's spawn_subagent schema did not fit, so their scripted spawn was refused. The goal tests scripted find_tools, which a run with one directly-fitting catalog tool does not offer. Refusing unoffered runtime tools matches TASK-34100.5.3.3's intent, so the product stays. The census test still listed Retry as Capture Off, but Retry has been traced since TASK-42555 (290bc3816b).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The fallback-trace tests' runs offer spawn_subagent before the scripted spawn call
- [x] #2 The goal-dispatch tests script a tool their goal scope offers, and keep their stated intent
- [x] #3 The route census lists Retry as traced
- [x] #4 No product file changes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the ten failures on dev and bisect the first bad commit.
2. Decide product vs test against TASK-44532 and TASK-34100.5.3.3.
3. Make each test's run offer the tool it scripts; update the route census.
4. Run the three files plus the spawn-capture and agent-service suites.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only. A first draft relaxed the refusal in `agent_service.py` for unhooked runtime tools. It was reverted: TASK-34100.5.3.3 (To Do) specifies refusing runtime tools the turn did not offer, and 704454a45e's refusal moves toward that.

- `Tests/Chat/test_console_spawn_subagent_trace_capture.py::_spawn_turn` (shared with the fallback-trace file): with `preset_fallback=True` it now resolves the provider and awaits the gateway's context-window refreshes before submitting. The send then plans on the verified 32768 window, where the worker preset's `spawn_subagent` fits (3140 tokens did not fit the unverified 4096 window's 3072 budget). Had the warm-up cached a different provider/model key from the submit's, the send would still plan on 4096 and the scripted spawn would be refused, so the passing fallback tests are themselves the check that the keys match.
- `Tests/Chat/test_console_goal_dispatch.py`: the two scripted tool rounds call `get_current_datetime` (in the goal scope's `catalog_tools`) instead of `find_tools`, so each still spends one model turn. Their scopes still list `find_tools`, but the only catalog tool fits directly, and a direct-disclosure plan is built with discovery off (`make_plan(active, False, ...)` in `agent_service.py`), so find/load are not offered.
- `Tests/Chat/test_console_request_provenance_routes.py`: `RETRY` leaves `capture_off_routes`; the comment names TASK-42555.

Evidence:
- Before, on a5d53f5798: the three files had 10 failed and 33 passed.
- After, rebased on 6c52973283: those three files plus `test_console_spawn_subagent_trace_capture.py` and `Tests/Agents/test_agent_service.py` gave 226 passed.
- `git diff origin/dev -- tldw_chatbook` is empty for this change.

Not changed: on an unverified small window, a spawn-capable preset's first send still offers no `spawn_subagent`. That is the planner's existing conservative behaviour.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
