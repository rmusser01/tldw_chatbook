---
id: TASK-49431
title: Console refuses every send after a plugin prompt hook ran
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 17:28'
updated_date: '2026-12-25 17:28'
labels:
  - bug
  - plugins
  - hooks
  - console
dependencies: []
priority: high
references:
  - tldw_chatbook/Agents/hooks_v2/native_commands.py
  - tldw_chatbook/Chat/console_prompt_queue_coordinator.py
  - tldw_chatbook/Chat/console_chat_controller.py
  - Tests/Chat/test_native_plugin_hook_preparation.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With plugins unlocked and an enabled plugin that has a `UserPromptSubmit` command hook, the first message of a Console chat is answered, but its turn never closes. Every later message in that chat is refused without an explanation, and quitting can wait on the open turn. Found in the real app on dev 03ada2ae09 while working on a change that makes unlocking plugins more common.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A second and a third message in the same chat are answered after a plugin UserPromptSubmit command hook ran on each
- [x] #2 The same holds when the plugin also has a Stop command hook, which still runs after each reply
- [x] #3 A source that really changed before the hook settles is still refused, both for a source any observation sees and for one only the turn holds
- [x] #4 A turn whose hook settlement is refused still closes when the change is undone by the time it closes, and the next message in that chat is accepted
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. This corrects which observation an existing check compares (ADR-163 / ADR-285, as TASK-41943 and TASK-45929 did) and when an existing scope is re-entered; it adds no contract.

1. Reproduce through `ConsoleRuntime.accept_turn` and the real `submit_draft`, several sends in one chat, over a file AgentRuns database.
2. Trace both source sets at the refusing check.
3. Fix the comparison, then whatever the refusal hid on the same path.
4. Red controls for each fix, a real source change, and the real app before and after.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause, confirmed by tracing both source sets.** A `UserPromptSubmit` command event is captured while the turn holds its agent admission (7 sources in the test). When the reply is done, `settle_hook_parent` reads the accepted result again with no admission, so `sources_changed()` observed only the 4 service-less sources: the turn's own were "gone", nothing was new, and it raised `Command event activation source changed.` Reads inside the turn compare the admission with itself, so they passed.

**Three fixes on one path; each hid the next.**
1. `hooks_v2/native_commands.py`: the event also records `selected_sources(None)` at capture, and `refresh_permissions()` compares a fresh `selected_sources(None)` with it. The turn's own storage stays covered by `agent_sources` (`check_memory()` and `check_storage()`), which already compare those databases, the MCP permission store and the log root by identity. `check()` and `admit()` are unchanged (TASK-42604).
2. `console_prompt_queue_coordinator.py`: past the first refusal, the Stop event raised `original ordinary scratch lease retired`. The turn pre-holds Stop whenever its engine has hooks; with no Stop handler the hold reserves nothing, so the turn's scope retires before `_stop_then_enqueue` re-enters it. It now re-enters only for a hold with custody. A reserved Stop handler keeps the scope alive, as before.
3. `console_chat_controller.py`: a refused settle skipped `finish_ordinary_submission`, which is what kept the turn open and blocked later sends and disposal. The closing steps now run in a `finally`. The file stays at its size limit (28,980 lines).

**Tests** (`Tests/Chat/test_native_plugin_hook_preparation.py`, already in the Darwin native-hook lane) send through `ConsoleRuntime.accept_turn`, as the composer does. A bare `submit_draft` has no prompt-queue chain and never settles: my first version passed on broken code that way (recorded in `lessons-console-wiring.md`).

| Control | Result |
|---|---|
| Fix 1 reverted | three-send test red: `Command event activation source changed.` |
| Fix 2 reverted | three-send test red: `original ordinary scratch lease retired` |
| Fix 3 reverted | refusal test red: the leaked turn blocks disposal until the timeout |
| Fix 1's comparison removed | refusal test red for a changed default workspaces database: did not raise |

**Real app** (mounted `TldwCli`, scratch profile, stubbed provider, hook-only plugin, three messages typed and sent with Enter; base dev 03ada2ae09, 2026-12-25): on dev, message 1 is answered, its turn stays open, and messages 2 and 3 are refused. With the fix all three are answered, the hook runs three times and no turn stays open.

**A change that persists still holds the chat.** With the run database left changed after the settle, the turn stays open and the next message is refused, even once the change is undone. That is the existing host-return policy (TASK-40716), not changed here. Measured with and without a Stop hook; with one, the turn counts as live rather than unproven, and disposing the runtime had not finished when that run was cut off (by reading, dev does the same).

**Checks** (2026-12-25, base dev 548cf60297; the Mac was heavily loaded). The four settle tests pass. Around the change, 14 tests in `test_hooks_v2_continuations.py`, `test_hooks_v2_teardown.py` and `test_console_ordinary_tree.py` failed under load; rerun on dev and on this branch, the same 7 fail on both and the other 7 pass on both. One of the 7, `test_mounted_stop_button_cancels_pending_stop_proposal[size1-False]`, depends on timing: over four more runs each, dev passed three and this branch two, failing at different lines on both.

**Not covered.** The settle was driven for command hooks only, not `mcp_tool` hooks. A plugin with an always-on rule still has its second message refused at the trace card, which is separate work.
<!-- SECTION:NOTES:END -->
