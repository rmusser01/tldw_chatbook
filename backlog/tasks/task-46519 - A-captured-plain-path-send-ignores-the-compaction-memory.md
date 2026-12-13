---
id: TASK-46519
title: A captured plain-path send ignores the compaction memory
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
Found by TASK-45922 on dev 4473443786. With trace capture on (the default), a plain-path Console send does not use the compaction memory: `_run_direct_provider_reply` sends the request that was frozen at commit time. In the TASK-45922 reproduction, after Compact now:
- capture on sent 7 → 9 rows, with no memory row;
- capture off sent 7 → 4;
- the agent path sent 8 → 4.

So compacting does not shorten a captured plain-path chat. That is why TASK-45922's trace card cannot offer `/compact` as a way out of the trimmed-history refusal: a long captured character chat, a `/prefill` send, or a chat with the agent runtime off keeps outgrowing the model's context window even after the user compacts it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a compaction, a captured plain-path send carries the compaction memory instead of the rows it replaced, as the uncaptured and agent paths do
- [ ] #2 The trace records that request without refusing it (or the refusal names a reason other than an unrecorded history change)
- [ ] #3 A test drives the real controller, bridge and gateway with capture on and fails before the change
<!-- AC:END -->
