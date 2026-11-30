---
id: TASK-43103
title: Four test helpers can still outlive a killed pytest, and one teardown kills a bare PID
status: To Do
assignee: []
created_date: '2026-11-29 12:35'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies: []
priority: low
references:
  - Tests/ProductionApp/test_backup_restore_end_to_end.py
  - Tests/TTS/fixtures/fake_audiocpp_server.py
  - Tests/Workspaces/test_project_index_recovery.py
  - Tests/Packaging/test_mcp_unified_distribution.py
  - Tests/LLM_Management/test_server_process_groups.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-41030 stopped or bounded every detached test helper it could run. These are left:
- `Tests/ProductionApp/test_backup_restore_end_to_end.py:438` starts a Windows console child (`CREATE_NEW_CONSOLE`). It is killed in `finally`, but nothing ends its UI child when pytest is killed. It could not be run on macOS.
- `Tests/TTS/fixtures/fake_audiocpp_server.py`'s server loops until it is stopped, with stdin at `/dev/null`.
- `Tests/Workspaces/test_project_index_recovery.py`'s child loops on a release file that a killed pytest never writes.
- `Tests/Packaging/test_mcp_unified_distribution.py`'s packaged MCP server is meant to end at stdin EOF. It was not observed, because the local venv has no `mcp` package and the server exits at once.

Also, the fixture teardown of `Tests/LLM_Management/test_server_process_groups.py` runs `os.kill(worker_pid, 9)` on a recorded PID without checking that the process is still that worker.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After pytest is killed, each of the four helpers ends by itself within a stated bound, or the task notes say why it already does, with what was observed
- [ ] #2 The teardown in test_server_process_groups.py signals only a process it has identified as its own worker
<!-- AC:END -->
