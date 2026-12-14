---
id: TASK-45985
title: Tests leak SQLite file handles until xdist workers pass 1024 open files
status: To Do
assignee: []
created_date: '2026-12-12 08:34'
updated_date: '2026-12-13 02:20'
labels:
  - follow-up
  - testing
dependencies: []
priority: medium
references:
  - Tests/Chatbooks/test_chatbook_import_result_honesty.py
  - Tests/Notes/test_note_import_executor.py
  - Tests/MCP/test_character_authoring.py
  - Tests/Library/test_media_chunk_tool_service.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during TASK-45911. Many tests open SQLite databases under their own `tmp_path` (ChaChaNotes, the media DB and others) and leave them open. The handles pile up in each xdist worker for the rest of the run. At each 200-file mark, the plugin below listed the 40 paths held most often. They were SQLite files (and their `-wal` files) under the tmp paths of tests that had already finished, plus repeated handles to the shared profile's own databases. In one worker at 1,402 open files, it held 16 handles to the subscriptions DB and 14 to the evals DB. Once a worker passes 1023 open files, `select()` fails with `ValueError: filedescriptor out of range in select()` (seen in `Tools/test_workspace_worker_test_support.py`), and later tests in that worker fail for reasons that have nothing to do with them.

Evidence, from a scratch pytest plugin that counted each worker's open files after every test (macOS, `-n 4`). Both runs below covered the same paths in the same order.
- The full run of the TASK-45911 enrolled entries on dev 647f3e6484 peaked at 963, 1,324, 1,793 and 2,168 open files across its four workers. On the TASK-45911 branch (fec154ecdb, same paths) the peaks were 526, 1,251, 1,512 and 1,524. At the top marks, most of the open files were ChaChaNotes and media databases (and their `-wal` files) under other tests' tmp paths.
- Open files gained per file:

  | File | Branch run | Dev run |
  |---|---|---|
  | `Chatbooks/test_chatbook_import_result_honesty.py` | 236 | |
  | `Notes/test_note_import_executor.py` | 207 | 688 |
  | `Chatbooks/test_chatbook_keywords_round_trip.py` | 206 | 206 |
  | `MCP/test_character_authoring.py` | 200 | 200 |
  | `Library/test_media_chunk_tool_service.py` | 168 | 280 |
  | `Workspaces/test_native_change_review_initialization.py` | 148 | |
  | `Subscriptions/test_briefing_cast.py` | 144 | 205 |
  | `Chatbooks/test_chatbook_import_wizard_conflict_honesty.py` | 132 | |
  | `Subscriptions/test_watchlist_failure.py` | | 204 |
  | `Sync_Interop/test_notes_organization_intent_dispatch.py` | | 173 |
  | `Workspaces/test_workspace_file_inspector.py` | | 167 |

  An empty cell means the file was not in that run's top eight.
- One serial run of nine of the worst files reached 1,438 open files on dev and 1,286 on the branch.
- In the branch run, 6 nodes failed only because their worker was past 1,000 open files: `MCP/test_control_plane_tool_execute.py`, `Tools/test_workspace_tool_executor.py`, `Tools/test_workspace_worker_test_support.py`, `Workspaces/test_native_confirmed_undo.py` (2) and `Workspaces/test_project_semantic_search.py`. All 6 passed when their files ran again on their own. Which nodes fail this way changes from run to run.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each of the listed leaking files leaves its worker with no more open files after the file than before it, shown by a per-test open-file count
- [ ] #2 A `-n 4` run of the TASK-45911 enrolled entries keeps every worker below 1,000 open files
- [ ] #3 MCP and Tools run together in one worker without any `filedescriptor out of range in select()` failure
<!-- AC:END -->
