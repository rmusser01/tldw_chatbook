---
id: TASK-46520
title: Send without capture after Send without compacting stops at the compaction threshold
status: To Do
assignee: []
created_date: '2026-12-13 12:36'
labels:
  - console
  - trace
  - compaction
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45922 on dev 4473443786. With the default Ask compaction policy, a user answers "Send without compacting". If trace capture then refuses the send (for example the trimmed-history refusal TASK-45922 explains), choosing "Send without capture" does not send. It stops at the compaction threshold with "Accepted turn is retained for recovery." The user's earlier "Send without compacting" answer is not carried to the uncaptured resend, so the only offered way past the refusal dead-ends.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After "Send without compacting" and a trace refusal, "Send without capture" sends the turn without asking about or stopping at compaction again
- [ ] #2 The accepted turn is not left "retained for recovery" on that path
- [ ] #3 A test reproduces the stop on dev and passes after the change
<!-- AC:END -->
