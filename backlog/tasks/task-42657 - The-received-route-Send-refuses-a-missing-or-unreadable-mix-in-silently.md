---
id: TASK-42657
title: "The received-route Send refuses a missing or unreadable mix-in silently"
status: To Do
assignee: []
created_date: 2026-11-28 23:25
updated_date: 2026-11-29 02:05
labels:
- follow-up
- console
- prompt-mixins
priority: medium
references:
- tldw_chatbook/Chat/console_received_dispatch.py
- tldw_chatbook/Chat/console_prompt_mixin_service.py
- backlog/decisions/286-console-prompt-mix-ins.md
- backlog/tasks/task-42655 - A-Send-the-received-route-declines-drops-its-prompt-mix-ins.md
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the review of PR #3717 (2026-11-28, finding B6) while checking TASK-42655. It is on dev and that branch did not introduce it.

A Console Send normally takes the received-intent route. When the chat has a selected mix-in whose record is gone, or whose library cannot be read, that route's mix-in capture refuses the send, and the user sees nothing. ADR-286 rule 11 requires a visible failure. The ordinary route says "Mix-ins unavailable; draft kept." for the same refusal (TASK-42655).

Verified on dev 9ab5622f3d on 2026-11-28 with a mounted ChatScreen, one selected mix-in and a fake HTTP provider. Send was pressed after the emergency-stop arrival read had landed, so the received route took it (`accept_received_intent` called once). Both cases gave the same result:

| Case | Provider requests | Notices | Run state | Transcript | Draft |
|---|---|---|---|---|---|
| The mix-in's record is missing | 0 | none | idle, no copy | empty | kept |
| Reading the record raises `OSError` | 0 | none | idle, no copy | empty | kept |

No text on the screen mentioned the mix-in or an unsent message, so pressing Send looks like it did nothing. The draft is safe. The silent raise site is `_run_received_intent_bound` (`mixin_preferences_unavailable`, and the codes `ConsolePromptMixinService.capture` raises). `accept_received_intent` (`mixin_source_unavailable`) is not silent: the Send answers "Draft or chat changed; Send again.", which asks for a retry that cannot help (AC#2 covers that copy; corrected 2026-11-29 from the round 2 review).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A Send the received route refuses for a missing or unreadable mix-in shows readable copy that says the mix-ins are unavailable and the draft was kept
- [ ] #2 Every mix-in refusal code the received route can raise reads as copy, never a raw code, and asks for another try only when one can succeed
- [ ] #3 Mounted tests for a missing record and a failed read are red on dev and green after the fix, and show no request, row, attempt, trace call or checkpoint
<!-- AC:END -->
