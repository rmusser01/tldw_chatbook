---
id: TASK-46528
title: Plugin agent-thread calls after close can be dropped or raise RuntimeError
status: To Do
assignee: []
created_date: '2026-12-13 22:16'
labels:
  - plugins
  - lifecycle
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-46512. `PluginService._call_from_agent` (`tldw_chatbook/Plugins/service.py`), called from an agent thread, queues work on the worker loop without re-checking whether the service is still open. A call that arrives after a successful finalize either lands behind the loop's stop and never returns, or hits a closed loop and raises `RuntimeError('Event loop is closed')` instead of a typed refusal. Close already refuses while plugin-owned runs are live, which narrows the window but does not close it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A call from an agent thread after close begins is refused with PluginUnavailable, and never hangs or raises RuntimeError
- [ ] #2 A test makes such a call after a successful finalize and fails before the change
<!-- AC:END -->
