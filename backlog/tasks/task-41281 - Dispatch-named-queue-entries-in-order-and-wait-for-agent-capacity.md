---
id: TASK-41281
title: Dispatch named queue entries in order and wait for agent capacity
status: Done
created_date: 2026-12-22 21:30
dependencies:
- TASK-41280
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
A queued prompt addressed to a named agent can be launched, but the queue still refuses it. Let the queue send those entries itself, in the order the user queued them, record each accepted request in the transcript, and wait quietly when no agent slot is free.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A user's named entry starts its agent once and leaves the unsent count once. A machine-authored entry can never do this.
- [x] #2 The accepted request appears in the transcript, under its own message ID and after the message it followed, before the next entry is sent. The queue does not wait for the agent's result.
- [x] #3 If that transcript row cannot be written, the queue pauses. Resume writes the same row and continues without starting the agent again, and a conversation that has moved on is never altered.
- [x] #4 When no slot is free the entry stays first and editable. The queue tries again only after a slot is released or a limit is raised, and does not repeat attempts otherwise.
- [x] #5 When it is not known whether an agent started, Resume first finds out, and that press starts nothing.
- [x] #6 Stop, Pause, Clear, retargeting and closing end a wait, so a late release cannot start anything. Clear also ends a pending transcript write without discarding a launch whose outcome is unknown.
- [x] #7 Saving higher limits in Settings, or reloading the config, lets a waiting entry start.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no new one
ADR path: backlog/decisions/137-queued-console-agent-delegation.md
Reason: ADR-137 already decides ordering, the projection gate and capacity waits.

1. Report freed child and fleet slots, and raised limits, from their owners.
2. Write the accepted request's transcript row with its cursor check in one transaction.
3. Add the queue's capacity hold and review fence, then dispatch, wait, reconcile and clear from one owner.
4. Wire the controller, Stop, and the Settings save and reload paths.
5. Run the plan's scheduling matrix and the related suites.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`QueuedDispatch` in `Chat/console_queued_dispatch.py` owns a named entry from its claim to its outcome. The queue's drain asks it whether the head may be claimed and hands it the claim; it answers "go on" or "stop here".

- **Order.** An accepted entry leaves the unsent count, its request is written to the transcript, and only then is the next entry claimed. The agent's result is not awaited. A named entry needs no Main slot; Main and machine entries reserve one first.
- **Transcript.** `project_queued_delegation` (`Chat/console_queued_projection.py`) checks the chat's cursor, inserts the row under its accepted ID and moves the cursor in one transaction. A retry adopts a row that was already saved. If the chat has moved on it changes nothing.
- **Waiting.** A full fleet, a full shared child limit and a full Main slot are separate waits, each listening only to its own source. A new wait tries once more, which covers a slot freed just before it listened. After that only a release or a raised limit causes another attempt.
- **Unfinished launches.** The queue keeps a review when a row was not written or a launch could not be confirmed, even with nothing left to send. Resume settles it. Clear drops a row that was never written, and leaves an unconfirmed launch alone.
- **Cancellation.** A launch runs in its own task, so a cancelled drain cannot return an entry whose agent may have started.
- **Settings.** A saved Console Behavior page or an adopted config applies the new limits to existing owners at once if something waits.

Independent review (2026-12-22) found no way for one entry to start two agents, and seven problems. All are fixed, each with a test in `Tests/Chat/test_console_queued_dispatch_controls.py` that failed first:
- "Stop all sub-agents" freed slots that started queued replacements. A queue holding a named entry now pauses before the agents are cancelled; a queue with only Main prompts is left alone, as before.
- A Pause during the last launch left an empty queue that still blocked sending.
- Retrying a failed turn with a named entry next skipped the Main slot, ran past the parallel limit, never sent the entry and gave no completion notice.
- A Send while an accepted request's row was unsaved added a row in its place, so it could never be written, and could leave the chat's queue stuck. The send is now refused without changing the chat.
- A Pause during a retry could be recorded as a failure.
- A slot given back by a workflow did not wake a waiting Main entry.
- A fleet wait kept listening to a fleet that had been replaced.

Differences from the plan:
- The projection is a free function, not a store method, and takes no agent name: nothing reads one yet.
- It writes synchronously on the queue's loop, so there is no separate "entered writer" to fence. Clear runs before or after a write, never during it.
- The refresh is `refresh_prompt_queue_capacity(app)` beside the dispatch owner, not a `ConsoleRuntime` method.

Naming an agent from the queue's own screen is not available yet, so users see no change.

Checks (2026-12-23, on `feat/queued-delegation`, merge base ea7c6ad61f):
- New and existing queue suites, cancel-all, Settings and received-intent tests pass; Ruff and mypy gates, size limits and the preflight scripts I ran pass.
- The production diagnostic inventory gained the new messages. Each names only an exception type or a fixed text.
- `test_console_fleet_wake.py` and `test_console_fleet_wake_safety.py` failed 13 tests on a loaded machine. The 13 were rerun beside unmodified code: the same 8 failed on both. With a longer wait 4 of those 8 pass here; the other 4 have fixed short waits.
- In the running app, on a sandboxed scratch profile with a stand-in model, a plain prompt, one for a named agent and another plain prompt queued behind a streaming reply went out in that order. The agent ran once, and its request was in the transcript between the two. They were queued by a script.
- Main's next request still seems to include the delegated text (one message more than expected). Keeping it out of Main's history belongs to the recovery work in the plan's Task 5.

Second review (2026-12-23): no double launch, eight findings, all reproduced with tests and fixed.
- A refusal or notice shown while a request's row was unsaved made that row impossible to save. Saving now looks past unsaved System rows, as raw commands already do.
- Switching chats made a paused or waiting prompt for Main be refused on Resume. The cause is older than this branch. Checked in the running app with a stand-in model.
- Looking for a free Main slot could call itself without end while a chat was being restored. The look now happens on a later turn of the loop.
- A queue of named entries only did not retry an agent result it had held back.
- A failed Resume of an unsaved row announced "run finished" each time.
- Closing a chat during the emergency-stop check could raise.
- A refused send during a wait left the queue stuck.
- Leaving the Console during a launch could trap the chat's next turn.

Third review (2026-12-23): the eight fixes hold. Three gaps, fixed with tests.
- Retry of a failed queued turn was still refused after a chat switch, one check later than Resume. Older than this branch.
- A refusal or notice shown while an agent was starting still paused the queue. A launch now records the last message that is not an unsaved System row, so notices may come and go.
- Clearing or removing the last waiting entry did not retry a held-back agent result. This also covers queues for Main.
- Left as is: if a wait ends and its queue empties while a manual send is still being prepared, follow-ups cannot be queued behind that one turn.

Final review (2026-12-23) of the last fixes: no findings. Wake suites on the final code: 58 passed in `test_console_fleet_wake.py`; 33 passed and 3 failed in the safety and progress files, and the same 3 fail on unmodified code.
<!-- SECTION:NOTES:END -->
