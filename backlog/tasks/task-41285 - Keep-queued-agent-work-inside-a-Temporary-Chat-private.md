---
id: TASK-41285
title: Keep queued agent work inside a Temporary Chat private
status: In Progress
created_date: 2026-12-23 02:50
dependencies:
- TASK-41284
assignee: []
labels:
- console
- agents
priority: high
references:
- backlog/decisions/137-queued-console-agent-delegation.md
- Docs/superpowers/plans/2026-11-07-queued-subagent-delegation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Temporary Chat can use a queued agent too. Its results and progress must stay in memory, and saving the chat must not race with an agent that is still working.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The agent, its result, its wake and any agents they start exist only in memory. Nothing about them reaches the saved databases.
- [x] #2 Save and Save-and-send are refused with a reason while such work is running or a wake is being accepted, and work again when it ends.
- [x] #3 After Save the transcript keeps the request text and its delegated mark. Private results, progress and allowances are not copied, and late results never reach the saved chat. A failed Save loses nothing.
- [x] #4 A finished result can be read from the chat's agent history until the chat is saved or closed, and never through another chat.
- [x] #5 A result whose completion signal was lost is still found and delivered once.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Let the wake coordinator look for results in the private stores itself, at every point where it retries anyway, so one lost signal does not matter.
2. Run a private wake, its service and the agents it starts on the store its result came from. Never fall back to the saved one.
3. Hold the existing Save fence from before the wake is claimed until it is settled, and refuse Save while any private run is unfinished. On a committed Save, drop the store and what was pending.
4. Read agent history from both stores for the chat that owns the private one.
5. Tests first; then the running app.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A queued agent in a Temporary Chat now wakes Main like one in a saved chat, with everything about it in memory.

- **Finding results.** `PrivateNews` (`Chat/console_queued_private.py`) reads the private stores when an agent or its launch ends, the queue lets go, or a Save hold is released. Private runs are still not sent to the settlement listeners, which read saved stores.
- **The wake.** It uses the private store's ledger from claim to settlement, and so do the turn and the agents it starts. A turn whose chat was saved or closed raises instead of using the saved store. No unseen mark, change review or progress report is written for it; a chat with project folders shows the existing "not tracked" marker.
- **Save.** Refused while an agent runs or a wake is held. A committed Save closes the private store and drops undelivered results. The transcript keeps its text, the wake notice included; run links are removed.
- **History.** `subagent_history_page`, `subagent_runs` and `subagent_run` merge both stores.
- **Continuing an agent.** A run missing from the caller's own store is refused.

The running app showed two faults the tests had missed; both now have tests:
- After such a wake Save failed with `canvas_turns_not_settled`. Only a sent turn's dispatch record confirmed a Temporary Chat's canvas turn, and an automatic wake has none. This also affected ordinary agents' wakes. Every completed reply in a Temporary Chat now confirms its own.
- After such a wake every later message was refused until a restart. The turn looks for its run in the saved database before it releases the workspace, and a private run is never there. Private runs no longer register one.

Files: `Chat/console_queued_private.py` (new), `Chat/console_queued_delegation.py`, `Chat/console_fleet_wake.py`, `Chat/console_agent_preparation.py`, `Chat/console_agent_bridge.py`, `Chat/console_chat_controller.py`, `Chat/console_chat_store.py`, `Agents/agent_service.py`, `Agents/agent_native_execution.py`, `Agents/agent_run_tools.py`, `DB/queued_run_storage.py`. The diagnostic inventory gained one debug line that logs an exception type only.

Checks (2026-12-23, `feat/queued-delegation`, merge base ea7c6ad61f):
- `Tests/Chat/test_console_queued_private.py` (18) and two cases in `Tests/Chat/test_console_ordinary_tree.py`. All were seen failing first.
- In the running app, on a sandboxed scratch profile with a stand-in model: Save was refused while the agent worked; its result reached Main once; no row of either saved database changed until Save; the result was readable in the agent history until Save and gone after it; sends worked after the wake and after Save.
<!-- SECTION:NOTES:END -->
