---
id: TASK-49085
title: Run a project-instruction callback once when it raises RuntimeError
status: Done
assignee:
- '@claude'
created_date: 2026-12-25 08:40
updated_date: 2026-12-26 07:30
labels:
- console
- bug
priority: medium
references:
- tldw_chatbook/Chat/console_project_dispatch.py
- Tests/Chat/test_console_project_callback_loop.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The three project-instruction callbacks of a Console run go through one router that sends them to the loop that owns the run. When a callback already runs on that loop and raises `RuntimeError`, the router mistakes the error for "there is no running loop", drops it and runs the callback a second time. One of those callbacks saves the user's answer to the project-instructions notice. If a one-off error lands between the save and the router's own note of the new state, the second run returns "cancel" although the answer was saved, and the real error is gone. An ordinary send asks for consent from a worker thread, where the callback already ran once. The check that the project folder is still allowed does run on the owning loop during a send, so there the second run could hide a one-off error.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A callback that raises RuntimeError on the owning loop runs once, and that same error reaches the caller
- [x] #2 A one-off RuntimeError after the user's answer was saved leaves the router as that error, and the callback is not run a second time
- [x] #3 A callback called from a worker thread, from another loop, or without an app is routed as before
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Count the calls and record what comes out for an error before the save, after it, and in the delivery record, with the real store and commit function.
2. Add a call count to the existing router test and see it fail.
3. Keep only the loop lookup inside the `try`.
4. Look for the same pattern in the other Console modules and report it.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`on_owning_loop` in `console_project_dispatch.py` keeps only `asyncio.get_running_loop()` inside the `try`; the callback is called outside it. `test_console_project_callback_loop.py` counts the calls of a raising callback on the owning loop (two before the fix, one after) and from a worker thread.

**What the double run did.** A throwaway probe used the real store and commit function and raised `RuntimeError` once at each point:

| Error raised | Answer | Router before | Router now |
|---|---|---|---|
| before the save | either | saved on the second try, error dropped | the error, nothing saved |
| after the save, before the new state is noted | either | "cancel", although saved | the error |
| while recording the delivery | Proceed | "proceed", error dropped | the error |
| while recording the delivery | Disable | "cancel", although saved | the error |

An error raised on both runs already came out before the fix, after two runs. The activation callback only appends to a list, and the authority guard only reads.

**Reach.** In an ordinary send, consent and activation come from a worker thread, where the router already ran the callback once. No production path was found that saves an answer on the owning loop, so that part closes a latent fault.

The authority guard is different: a send with a project folder also calls it on the owning loop while it composes its tools. In `test_console_project_instruction_threads.py`, a real send with the stock MCP service, it ran five times on that loop and once from a worker. A probe raised `RuntimeError` once at each of those calls:

| Guard call that fails | Send before | Send now |
|---|---|---|
| 1, 2, 3 or 5 (owning loop) | completes, error hidden | stops with "Response recovery failed. Try again or discard." |
| 4 (owning loop) | completes, error hidden | completes, but that run has no MCP or local tools |
| 6 (worker) | completes | completes |

So at four of the five calls on the owning loop, a one-off `RuntimeError` now holds the turn for recovery, as a lasting one or any other type of error already did. It should be rare: `resolve_project_instruction_binding` already turns the known registry and path errors into a refusal.

A send whose consent step raises still ends as cancelled by design: `consent_decision` fails closed and logs the exception type.

**Same pattern elsewhere.** No other case was found in the Console code. Found outside it, where the work is repeated when the work itself raises; all left alone here:
- `RAG_Search/simplified/simple_cache.py`: get, put and clear.
- `Event_Handlers/LLM_Management_Events/server_lifecycle.py` and `llm_management_events.py`: the fallback after `call_from_thread` when a server claim is released. These two may be deliberate.
- `UI/Screens/settings_screen.py`: the rollback retry after `call_from_thread`, deliberate according to its comment.
<!-- SECTION:NOTES:END -->
