---
id: TASK-41280
title: Launch queued delegation through native child execution
status: In Progress
created_date: 2026-12-11 21:52
dependencies:
- TASK-41278
- TASK-41279
assignee:
- '@claude'
labels:
- console
- agents
references:
- backlog/decisions/137-queued-console-agent-delegation.md
- Docs/superpowers/plans/2026-11-07-queued-subagent-delegation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Launch a claimed and user-authored named entry through native child ownership. Keep uncertain acceptance bound to its original attempt for safe read-only reconciliation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A trusted named claim enters the native child provider once with task-only inputs, its original session authority and a matching accepted receipt.
- [x] #2 Stop All fences the original launch through handle attachment and cleanup retains physical owners until drain.
- [x] #3 Read-only reconciliation proves matching commit or verified rollback using the original writer and storage. Unreadable or conflicting evidence grants no entry.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/137-queued-console-agent-delegation.md
Reason: Native launch custody and the original-attempt readback contract cross runtime, persistence and queue ownership.

1. Add read-only reconciliation and gated native child regressions.
2. Wire native launch, source and stop custody without starting a primary generation.
3. Run Task 3 regressions and record the coordinator handoff to Task 4.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-12-22: Ported Tasks 41278-41279 and the read-only launch reconciliation from the Codex worktree (base 7764166b9c) onto dev ea7c6ad61f.

Resolved the Temporary Chat Save gap. `ConsoleChatStore.temporary_save_fence` holds the exact live chat from before the acceptance writer starts until a proved rollback, or until the accepted request's transcript projection settles. The hold is separate from child capacity and does not block Close. Save and Save-and-send both refuse with a retryable explanation.

Verification: the Task 1-3 suites pass on the ported branch, apart from five tests that fail the same way on unmodified dev (four in test_console_chat_start.py, one in test_workflow_recovery_schema.py). The Save path was also run in the real app with a scratch profile. The Save refusal was exercised by tests only, because no production path starts a queued child yet.

Added the native start (`Agents/queued_child_launch.py`). It uses real child threads, capacity and settlement, sends only the task and the named instructions, and makes no main-model call. Duplicate, stopped, failed-start and ambiguous-commit launches are covered for saved and temporary stores. Seven deliberate breaks of its safeguards each failed a test. Console bridge preparation and queue dispatch remain.

The port itself had two faults, both fixed here. `AgentRunStoreKernel` replaced `close()` on saved stores too, which broke the native connection-close identity that `test_console_workflow_scheduling.py` checks; only in-memory stores now have their own close. `queued_run_storage.py` also imported upward out of the DB layer. Review also found that the queued path stored raw task text; it now stores the same redacted summary as an ordinary spawn.

An ordinary sub-agent spawn and its completion wake were run in the real app against a local fake model with a scratch profile.

Console connection (2026-12-22): added `ConsoleChatController.submit_queued_agent`, `ConsoleAgentBridge.launch_queued_child` and the `StartingLaunches` registry. A launch gets its chat's provider route, tools, hooks and chosen project folder. Stop All and close reach it from its first wait. Temporary Chats keep their agents' runs in a private in-memory store that closes with the chat. The plan's Task 3 section lists where the code differs from the planned interfaces, and the current limits. Queue dispatch (the plan's Task 4) still has to call the entry point.

Defects found and fixed while connecting it:
- A refusing `SubagentStart` hook was ignored by queued launches.
- The in-memory run store never installed its own `close`, because `is_memory_db` is not known when the kernel initializes. A closed Temporary Chat kept its run data in memory.
- `settle_not_started` could decrement a live sibling's unsettled count.
- Cancelling a launch after its worker took over reported a rollback nobody had proved, and freed Save. Only the worker decides that now.
- In the live app, a chat on the light tool surface gave its queued agent web, Watchlists, chat-creation and skill-script tools. The agent now gets the chat's own set, or its definition's tool list when it has one (owner ruling, 2026-12-22, recorded in ADR-137).

Live check on this branch (2026-12-22, scratch profile under a write-deny sandbox, local fake model): the entry point was called from a test trigger on the running app's own loop, since nothing in the UI starts a queued agent yet. Covered: a saved-chat launch, Stop All while starting and while running, a Temporary Chat launch with no text on disk, and closing a Temporary Chat during a start and during a run. An ordinary reply was also sent, because its tool composition moved modules. A saved launch, a Temporary Chat launch and a cancelled Temporary Chat launch were repeated on the final code; the closing and Stop All cases were not. Save stays refused after an accepted Temporary Chat launch, by design, until Task 5 settles its transcript projection.

Test results against dev ea7c6ad61f: the feature suites pass. Failures shared with untouched dev: the admitted-root census (the same seven entries), one bridge test, seven `test_console_agent_swap.py` tests, 27 `test_console_turn_library_authority.py` tests, the Chat app-lookup pin (166 against 164) and the `calendar_scope_service` bundle row. The full suite was not run.

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
