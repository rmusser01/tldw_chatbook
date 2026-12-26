---
id: TASK-49450
title: Settle the 22 Console reds that no PR lane shows
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 17:40'
labels:
  - bug
  - tests
  - console
  - hooks
dependencies: []
priority: high
references:
  - tldw_chatbook/Agents/tool_catalog.py
  - Tests/Agents/test_tool_catalog.py
  - Tests/Chat/test_console_configuration_capture.py
  - Tests/Chat/test_console_ordinary_tree.py
  - Tests/Chat/test_console_reference_custody.py
  - Tests/Chat/test_console_runtime_lifetime.py
  - Tests/Chat/test_console_agent_storage_sources.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On `dev` 03ada2ae09, 22 Console tests in `Tests/Chat` fail in local runs, and no PR lane shows it. While they stay red nobody can tell a new fault from an old one, and it is unknown whether any of them reports a real fault in the app.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For each of the 22 reds it is shown whether the test, the app or machine load was at fault, and which commit is behind it
- [x] #2 With hooks active, a Console agent can start a child run while the external folder tools are on offer
- [x] #3 Every operation the local tool provider declares has a hook definition, and a test fails when one does not
- [x] #4 All 22 tests pass, and no assertion about behaviour is weakened
- [x] #5 A test that waits only to guard against a hang passes on a machine at load 50-75
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each red alone on `dev`, and compare wall time with CPU time to tell load from a fault.
2. For each steady failure, find the commit that changed the behaviour and decide which side is right.
3. Fix the app where it is wrong, bring outdated tests up to date, and raise only limits that guard against a hang.
4. Remove each guarded behaviour from a throwaway copy to show that the repaired tests notice.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**App fault (6 tests), fixed.** `test_original_console_mcp_context_reaches_child_model`, all six cases that expect a child run. `7119659e0d` and `6f7439e932` (PR 4079, 2026-12-10) gave the external folder tools three new operations: `file.external_search`, `file.external_read` and `workspace.pin_folder`. `ToolCatalogRegistry.snapshot_for_hook` accepts a fixed list of operations, and the three were not added. A child run looks up every tool it may use, so with any hook active `spawn_subagent` ended the whole run with "unexpected provider error (tool operation unavailable)". The same lookup serves each hooked tool call, so with a hook active a folder search was never carried out either. The list now holds the three operations. ADR-163 records them and says that every operation a host provider declares must be on it. The new catalog test asks for the definition of every local tool and notices a declared operation it does not cover. The hook envelope test now uses the real tool definition and matches on its operation.

**Outdated tests (6), updated.** The app is right in each.
- `test_console_configuration_capture.py`, 5 tests, because of `11d71e5db5` (TASK-39147). A capture now reads review folders only from the real consent service, so the snapshot test uses one, with a ready folder and a pending one. On a screen with a runtime the inline builder refuses, so the three `execution` cases assert that refusal and then check the flags on the inline build that remains. The capture stopped calling `read_session_change_review_admission`, and `6125fbc5b8` removed the leftover import, which is when the re-read test went red. It now guards `capture_change_review_metadata`.
- `test_rag_only_no_index_native_library_provider_binds_and_guards_mutation`, since `40dc6c053a`, which gave the RAG backend its own refusal text.

**Machine load (10 tests), limits raised.** Each passed unchanged when it had enough time.
- Four cases run a second pytest and allowed it 35 s: `joins_original_claim[1-failed]`, `cancelled_original_admission[cancel]` and `[dispose]`, and `late_subagent_stop`. They need 8-12 s of CPU and took 29-74 s at load 70. The limit is now 180 s, and the child still limits each of its own steps.
- `original_stop_hook[True-False]` and `[True-True]`, `pending_mcp_queue_edit[False]` and `[True]`, and `other_chat_send[agent]` wait through the shared `until`, which allowed 10 s. A healthy cold turn took 9.2 s of wall time for 3 s of CPU. It now allows 60 s, and no test relies on it running out.
- `test_leaving_console_preserves_stream_queue_and_controller_state` allowed 1 s for the first send of the process, which imports the send path. It now allows 60 s and fails at once when the turn ends early.

Evidence, macOS, load 50-75 unless stated:
- All five files named in the report pass: capture 15, ordinary tree 96, storage sources 42, and 71 for the widening and lifetime files together. The other files that share `until` pass too: 59, 10 and the rest of the external review and Git lookup files.
- Six cases in `test_console_external_worker_reviews.py` and `test_console_workspace_pin.py` fail here with or without this change when run from a linked worktree. Their worker starts with `python -I`, which imports the main checkout, and that checkout has no `external_file_scan` module yet. With an interpreter that points at this worktree all 10 pass.
- Negative controls on a throwaway copy: the catalog test and the hook envelope test fail without the three operations. The updated tests fail when pending folders are dropped, when the inline builder stops refusing, when a captured domain is read again, and when the RAG check is removed. The lifetime test fails in 4.5 s when the turn raises.

Why no lane showed it: the storage-source and lifetime files are listed in `pr-fast-lane-admission-4`, which runs only for full checks, and the other three files are in no lane. The lanes are unchanged here.
<!-- SECTION:NOTES:END -->
