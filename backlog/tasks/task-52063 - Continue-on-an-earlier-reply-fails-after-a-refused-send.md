---
id: TASK-52063
title: Continue on an earlier reply fails after a refused send
status: In Progress
assignee:
- '@claude'
created_date: '2026-12-27 23:50'
labels:
- bug
- console
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a send is refused before it reaches the model (for example because the llama.cpp server is down), the question stays in the chat as a failed row and is not saved. Continue on an earlier reply then always fails with "Mix-in attempt could not be saved; response was not sent.", even once the server is back, and no request goes out. The user can neither continue that reply nor retry the failed one.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a refused send, Continue on an earlier reply sends its request and shows the reply
- [ ] #2 Retry, Regenerate and Continue of that new reply work too
- [ ] #3 The refused question is in no request, no hook input and no saved turn of these actions
- [ ] #4 The refused question itself cannot be continued; the app says to send it again
- [ ] #5 The saved reply belongs to the last question that was sent
<!-- AC:END -->

## Implementation Plan

1. Reproduce it with a test that goes through a real refused send; try Retry and Regenerate on the earlier reply as well.
2. Find every place that takes the nearest user row above a reply as the owner of its turn.
3. Skip a refused question there, with the existing `is_refused_echo` check.
4. Check the reported steps in the running app, on a scratch profile.
