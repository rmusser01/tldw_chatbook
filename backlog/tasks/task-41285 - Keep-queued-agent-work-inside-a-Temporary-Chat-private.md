---
id: TASK-41285
title: Keep queued agent work inside a Temporary Chat private
status: Done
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
- **Agent tools.** Main's steps are saved even in a Temporary Chat, so `check_agents` only counts running private agents, and `send_to_agent` refuses to steer between a private and a saved agent in either direction.
- **No log file** is written for a private run.
- **Kept on purpose.** The run webhook still fires (event name, run ID and time only, as for every Temporary Chat run). A canvas made by a private wake keeps its turn ID on Save; it is a random ID that leads nowhere once the private store is gone.

The running app showed two faults the tests had missed; both now have tests:
- After such a wake Save failed with `canvas_turns_not_settled`. Only a sent turn's dispatch record confirmed a Temporary Chat's canvas turn, and an automatic wake has none. This also affected ordinary agents' wakes. Every completed reply in a Temporary Chat now confirms its own.
- After such a wake every later message was refused until a restart. The turn looks for its run in the saved database before it releases the workspace, and a private run is never there. Private runs no longer register one.

An independent review found more, all fixed with tests:
- `check_agents` and `send_to_agent` could write a private agent's text into the saved run history.
- Stopping a wake after its reply had begun raised an error and left the reply "streaming". This affected ordinary agents' wakes too.
- A reply that was stopped just after its run ended, or that never started, left its canvas turn open and Save refused for good. This affected ordinary replies too.
- Save was allowed a moment before a wake's own agent had let go of the store.
- An error while dropping private work left the Save marked as in progress.
- A chat closed while its results were being checked could be paused in the saved store.
- With a question held on its card and an empty message box, the waiting result was tried again every second. Each try held Save for a moment, so Save & Send could be refused although no agent was running. A result now waits without holding Save.

Files: `Chat/console_queued_private.py` (new), `Chat/console_queued_delegation.py`, `Chat/console_fleet_wake.py`, `Chat/console_agent_preparation.py`, `Chat/console_agent_bridge.py`, `Chat/console_chat_controller.py`, `Chat/console_chat_store.py`, `Agents/agent_service.py`, `Agents/agent_native_execution.py`, `Agents/agent_run_tools.py`, `Agents/fleet_coordinator.py`, `Agents/run_log.py`, `Chat/console_canvas_controller.py`, `DB/queued_run_storage.py`. The diagnostic inventory gained one debug line that logs an exception type only.

Checks (2026-12-23, `feat/queued-delegation`, merge base ea7c6ad61f):
- `Tests/Chat/test_console_queued_private.py` (31) and two cases in `Tests/Chat/test_console_ordinary_tree.py`. All were seen failing first.
- In the running app, on a sandboxed scratch profile with a stand-in model: Save was refused while the agent worked; its result reached Main once; no row of either saved database changed until Save; the result was readable in the agent history until Save and gone after it; sends worked after the wake and after Save.
- After the review fixes the same live check passed again. With an unsent draft in the message box the wake waited, as designed, and came as soon as the box was cleared.
- The chat's 67 related test files, run on this branch and on its unmodified base: the failures are the same apart from timeouts that also occur on the base when the machine is busy.
<!-- SECTION:NOTES:END -->
