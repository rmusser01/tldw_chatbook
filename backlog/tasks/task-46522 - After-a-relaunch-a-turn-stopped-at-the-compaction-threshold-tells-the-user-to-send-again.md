---
id: TASK-46522
title: After a relaunch, a turn stopped at the compaction threshold tells the user to "send again"
status: To Do
assignee: []
created_date: '2026-12-13 15:03'
labels:
  - console
  - compaction
  - recovery
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The TASK-45922 round-3 review found this on 2026-12-13, on the plain path. A send answered "Send without compacting" at the Ask hold and then paused by trace capture (for example TASK-45922's trimmed-history card) loses that answer when the app restarts. The pause and the answer live in controller memory, and the relaunch rehydrates the turn as an accepted dispatch recovery. Its Retry response then stops at "Conversation context reached its compaction threshold. Run /compact or Compact now in Chat settings ▸ Context and memory (Ctrl+O), then send again."

That copy is wrong here in two ways:
- The step that works after compacting is Retry response. A new message is refused while the recovery is pending.
- A user who had declined compaction is not offered "Send without compacting" again, so compacting is the only way through.

This in-stream copy (`console_context_compaction.py`) is reached by turns that cannot show the hold card before commit: machine turns, a failed probe, and this recovery Retry. Composer sends get the hold card. Action resumes (Continue, Regenerate, Retry, Edit & resend, queued, Buddy) stop before commit through `refuse_turn_action` and get `ask_trigger_refusal_copy` ("Not {action}: …").
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a relaunch, a recovery Retry stopped at the compaction threshold names the step that works (compact, then Retry response) instead of "send again"
- [ ] #2 The user can send that turn without compacting, as the Ask hold offers, or the notes record why not
- [ ] #3 A test kills the app during the pause, rehydrates, and presses Retry response; it pins the copy and each offered action, and the other in-stream callers (machine turns, a failed probe) keep accurate copy
<!-- AC:END -->
