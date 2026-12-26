---
id: TASK-41286
title: Choose which agent gets a queued prompt
status: Done
created_date: 2026-12-23 02:50
dependencies:
- TASK-41285
assignee: []
labels:
- console
- agents
priority: medium
references:
- backlog/decisions/137-queued-console-agent-delegation.md
- Docs/superpowers/plans/2026-11-07-queued-subagent-delegation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Everything needed to send a queued prompt to a named agent exists, but the Console has no way to choose one. Let the user pick the agent before queueing and change it in the queue, and show what the queue and the agent are doing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The user can choose Main or an enabled named agent before queueing, by keyboard or mouse, and change it for a waiting prompt. Main is the default and automatic prompts offer no choice.
- [x] #2 The choice belongs to that chat's draft. It survives a chat switch and a refusal, and resets only when that prompt is accepted.
- [x] #3 The queue says when it is waiting for a free agent and when results are ready but queued prompts go first. Resume and Clear stay available for a request that could not be saved, even with nothing left in the queue.
- [x] #4 A running, waiting or failed agent stays visible when the queue is empty.
- [x] #5 The whole path is checked in the running app on a disposable profile, including stop, leave and return, and restart. The Console user guide describes it.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Keep the chosen agent with the chat's draft, and carry it through every route that queues a prompt.
2. Add one agent list, opened from the composer menu, the strip above the composer, the command palette and the queue manager.
3. Say on the strip and in the manager who gets the next prompt, what the queue waits for, and why an agent could not start.
4. Tests first; then the running app; then the user guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A queued prompt can now be given to a named agent from the Console.

- **Choosing.** While one of your prompts is being answered, or prompts are queued, the composer menu and the command palette offer "Agent for next prompt". The strip then shows the agent with **Change** and **Use Main**. In the queue manager, **Agent** (or `a`) changes a waiting prompt. All four open one list (`ConsoleQueueAgentModal`).
- **Whose choice.** It is stored with the chat's draft and cleared only when that prompt is accepted. Text dispatched without a draft ignores it. If an agent's prompt cannot be queued it is refused, never sent to Main.
- **The press decides.** The agent's ID and name, and whether the text may answer a pending question, come from what Enter captured, so changing the agent while a send starts neither renames nor redirects it. Resend of a refused Main message is refused while an agent is chosen.
- **What the queue says.** "Waiting for a free agent", "Results ready; queued prompts have priority", and "Start refused: ..." with the cause (`REFUSAL_COPY` in `Chat/console_queued_dispatch.py`). Resume and Clear stay for a request that could not be saved, with an empty queue too.
- **Refreshing.** An agent started with no Main reply running left the strip and the agent's clock stale, because nothing kept the screen polling. A launch now starts the refresh, and unsettled launches, waits and live agents keep it going.

Reviewed twice by an independent reviewer on 2026-12-23; every finding is fixed. The second round's main two: changing the agent while a send was starting put the new agent's name on the old agent's prompt, and "Use Main" at that moment gave the prompt to a pending question. Also from that round, a refusal reason goes once the prompt is edited or Main has tried it, a chosen agent that is turned off or deleted is no longer swapped for Main in the list, and a missing agent runtime no longer reads as "no agents". While retesting, "Results ready; queued prompts have priority" was found to show for a result on a branch the chat had left; it now checks the branch itself.

Two faults were found only in the running app and now have tests: the stale screen above, and an agent list that was always empty because it read a bridge attribute that does not exist.

**Whole-branch review, 2026-12-23** (TASK-41278 to TASK-41286, three independent reviewers: 5 important findings, 14 minor, all fixed):

- A queued prompt whose send to Main waited for a decision could be given to an agent and still went to Main. It now keeps its target until the send is resolved, and no agent starts behind it.
- An agent started from a chat that another window had changed could never add its request, and after Clear its result vanished. No agent starts from such a copy now, and a result whose request was given up is listed for review.
- After a failed start-up audit a refused launch read as "not known whether the agent started" for good. It is now a refusal and the prompt stays queued.
- The request looked like an ordinary user message. It is now labelled "Delegated to <agent>", also when copied or exported, and **View agent** shows its run in the Context rail's Agent section. (The first version opened the Inspector, on the other side; only the running app showed that.)
- A Chatbook export dropped the mark, so Main read the request in the imported chat.
- Minor: an end nobody could confirm goes to review at once and not only after a restart; a launch that wrote nothing leaves no failed agent in the Inspector; stop hooks see the accepted run; an agent's tools are not remembered as Main's; damaged metadata keeps the mark; the agent list does not open over another chat; clearer wording.

The same reviewers checked those fixes and found nothing important; their 13 small points are fixed as well: the blocked-send guard also covers a send being retried, a request another window made impossible to add says that only Clear settles it, no agent starts after a failed start-up audit, an unconfirmed end in a Temporary Chat is shown for review, a fork keeps the agent's name, long names are not cut, an imported name cannot add Markdown or HTML to copied text, Send is off with its reason while a chosen agent has no reply to wait behind, and **View agent** is not offered in a Temporary Chat. A last pass over those fixes added: no queued agent starts after a failed audit in a Temporary Chat either, a chat saved while a launch waits is refused as being saved, Send's reason fits beside the draft, and an imported name cannot carry bold text or an address. All of `Tests/Architecture` was then run for the first time on this branch and showed five stale or broken pins, all fixed: the app-lookup census (the settings hook now uses `read_console_runtime`), the backup owner inventory, the timer-path update census, the second copy of the ChatScreen size row, and a test that set a controller's app directly.

The PR's CI then found that the change loaded eleven more modules at start-up, past the limit of 1042, and that reading the store's shape loaded the automatic-work code. The dispatcher, the private-result reader, the launch code and the AgentRuns migrations now load when first needed: `has_delegations` lets start-up and every refresh ask about agents without loading anything. A fixture for the version-15 upgrade test also drops the new columns. The start-up count is 1042 on this machine (`dev`: 1039). The same reviewer then found that a plain send, and a Resume, still loaded the dispatcher, and that starting any agent could wait for the wake coordinator's lock; both are fixed with tests. The first suggested guard would also have left an ordinary agent's result waiting after the user emptied a queue, so that retry now lives on the queue coordinator.

CI also required the agent list's CSS to ride the shared sheets (`BUNDLED_CSS`) and its class to be listed with the compact dialogs. That put the start-up CSS 569 bytes over its budget, so rules of the retired chat sidebar that nothing uses were removed from `css/features/_chat.tcss`.

Checked again in the running app (disposable profile, stand-in model): choosing an agent, the hand-off, the label, Main's next prompt without the request, the result, and **View agent** with the rail open, closed and after a restart.

Files: `Widgets/Console/console_queue_agent_modal.py` (new), `Widgets/Console/console_prompt_queue_modal.py`, `Widgets/Console/console_composer_menu_modal.py`, `UI/Console_Modules/prompt_queue.py`, `composer_run_controls.py`, `wiring.py`, `UI/Screens/chat_screen.py`, `UI/console_command_provider.py`, `Chat/console_queued_dispatch.py`, `console_chat_store.py`, `console_chat_controller.py`, `console_fleet_wake.py`, `console_received_intent.py`, `console_queued_wake.py`, `console_turn_resend.py`, `console_prompt_queue_coordinator.py`.

Checked on `feat/queued-delegation`, 2026-12-23, in the running app with a disposable profile and a local stand-in model: choosing by mouse and keyboard, hand-off without a Main call, three agents with a limit of two, a limit of one (refused with the reason), pause, stop, resume, leaving the Console and returning, and a kill and restart while an agent ran. Repeated after the review fixes: choosing, the queue entry and its name, the hand-off and one delivery to Main, and a chosen agent turned off before reopening the list. Not checked with a real provider.

The shared test helper `_settle` now waits up to 60 s instead of 5: a single send took longer than 5 s on a loaded machine.

Checks: the picker, queue dispatch, wake, received-input and typed-answer tests pass, with the size limits, ruff, mypy and preflight's checks. Still failing, and also failing without this change: resend tests that start real hook processes, two pasted-text tests in `test_console_command_composer.py`, and, at random on a loaded machine, `test_console_prompt_dialog_cancel_preserves_exact_snapshot_and_refocuses`. The full suite was not run.

Deviation: the full `TldwCli` test setup does not start on this machine (`raw_source_selection_changed`, on unmodified code too), so the screen test uses `ConsoleHarness`, where agents are off. It ends when the prompt is accepted; the dispatch tests and the running app cover the hand-off.

**Moved onto `dev` a594361877, 2026-12-24.** Phone work on `dev` had taken AgentRuns schemas 32 and 33, so the queue columns are now schema 34 (`agent_runs_v33_to_v34_queued_delegation.sql`).

- Phone imports check the store again after they finish, and accepted only the exact schema they were recorded at, so this upgrade would have broken every finished import. A later schema this app knows is now accepted; an older one, or one newer than the app, is refused (`mobile_consolidation_recovery.py`, `mobile_restored_observer.py`, `journal.py`, `mobile_captured_sqlite.py`).
- `dev`'s Access view reads what a reply was given. That record is now made right after the shared tool set-up a queued agent also uses.
- The new "Helpers per run" limit counts a reply's own launches. An agent the user picks is not one of them; a test and the User Guide say so.
- `AgentRunsDB.connection` passes the read deadline on, which `dev`'s lease wrapper had dropped.

Checked in the running app on a store made by `dev` at schema 33: the upgrade, choosing an agent, the hand-off, one delivery to Main, Stop, and Resume of a prompt queued for Main.
<!-- SECTION:NOTES:END -->
