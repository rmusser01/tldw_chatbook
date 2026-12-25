# Send a held agent result to Main

- **Date:** 2026-12-24
- **Task:** TASK-48481
- **ADR:** amends [ADR-135](../../../backlog/decisions/135-fleet-completion-delivery-and-crash-recovery.md)
- **Status:** Approved 2026-12-24
- **Base:** `fix/wake-delivery-gaps` (PR 4374), stacked on `feat/queued-delegation` (PR 4367)

## Why

A wake that was blocked, or cut off by a restart, keeps its results. The Console
says "Paused: ... Review View all runs", but nothing there delivers a result or
ends the notice. A user who has fixed the cause has no way on.

## What the user sees

**View all runs** marks the held runs and gets one line and two buttons, only
while the chat has held results:

```text
 Sub-agent run history
 Page 1 · 12 shown · newest first · Enter to inspect
 Status         Task                         Budget tok  Started
 done · held    Compare the three parsers        12,000  2026-12-24 11:02
 done           Summarise the changelog           8,000  2026-12-24 10:40

 1 result is held and was not given to Main.
              [Send to Main] [Dismiss]   [Previous] [Next] [Refresh] [Close]
```

If an earlier wake may have reached the model, the line and the button say so
before anything is pressed:

```text
 1 result is held. An earlier try may already have reached Main, so sending it
 again can repeat work.
              [Send again] [Dismiss]     ...
```

- **Send** starts one wake turn with every held result of this chat that belongs
  to the branch shown. It closes the list. Once Main's reply reaches the model
  the results are delivered and the notice ends.
- **Dismiss** ends the notice. The runs and their results stay in the list, and
  Main never gets them.
- If Send cannot start now (chat busy, queued prompts, all run slots in use,
  emergency stop, result on another branch), the line says why and nothing
  changes. The request is not remembered: the user presses it again.
- If the new turn is blocked too, the results are held again, with the new reason.

The Paused notice's last words become "Open View all runs to send or dismiss."
when there are held results.

## Approaches

1. **New attempt on a new work chain (recommended).** The action is new user
   work, so it gets a new chain with a fresh finite allowance, and one new wake
   attempt carrying the old results. The existing wake turn runs it: same
   acceptance step, same "automated notice, not user input" marking, same
   delivery stamp. The old attempt and chain stay as history.
2. **Unlock the old chain and let the normal wake retry.** Smaller, but the old
   chain's 15-minute limit has usually passed after a restart, so the retry would
   be refused. It would also restart other automatic work of that chain.
3. **Paste the results into an ordinary user message.** No ledger work, but agent
   output would be recorded as the user's own words, and nothing would record the
   attempt that ADR-135 asks for.

## Rules

- **Held** means: undelivered, ended, and either its chain is in
  `review_required` or its claim belongs to an attempt in `review_required`.
  Goal and workflow runs are left to their own screens.
- **One attempt per press.** One transaction checks that the results are still
  held and that no wake is open in the chat, then writes the chain and the
  prepared attempt. A second press finds the open wake and does nothing.
- **The old claim moves only when the new attempt is accepted.** An attempt
  refused before that leaves the old claim in place, so no automatic wake can
  pick the result up.
- **No automatic resend.** Nothing about a press is saved except the attempt. If
  the app closes during it, startup recovery puts that attempt in review, as for
  any wake, and the notice returns.
- **"May have reached the model"** is true if any earlier attempt with that result
  was accepted, unless its chain proves the opposite (`reply_not_started`, and no
  other accepted attempt shares that allowance). When unsure, it warns.
- **It counts as the user's own action.** It works with automatic wakes switched
  off, may use the last run slot, and does not wait for a draft in the composer.
  Agents that this turn starts still follow the switch.
- **Dismiss** uses the run's delivery stamp, as TASK-48452 does. An agent whose
  end was never confirmed keeps its own notice.
- No schema change.

## Not covered

- Limits that stop a wake before it starts ("turn limit", "Send a message to
  continue") keep their behaviour. A limit that cuts off a wake which had begun leaves
  its result in review, so that result is held like any other.
- Choosing single results. All held results on the branch go together.
- Temporary Chats, which show no notice yet (TASK-48480).

## Code

- `DB/automatic_work.py`: read held results, prepare a user-sent attempt, move
  claims on acceptance, dismiss.
- `Chat/console_queued_wake.py` and `Chat/console_fleet_wake.py`: send and dismiss
  on the coordinator; `_deliver` accepts a chosen batch; clear the right pauses.
- `Agents/automatic_work_runtime.py`: a user-sent turn ignores the wake switch.
- `console_agent_history_modal.py`, `Console_Modules/agent.py`: line, buttons, copy.
- User guide, ADR-135 amendment, task file.

## Tests

Written first, against real SQLite and the real gateway rig: send after a block
and after a restart; two presses give one turn; blocked again is held again;
refused before acceptance is not picked up automatically, also after a restart;
dismiss, also after a restart; warning shown only when it applies; switch off and
one-run limit; other branch; and the mounted Console for both buttons.
