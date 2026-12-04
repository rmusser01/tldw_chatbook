---
id: TASK-45071
title: Make the Study real-service test's server fake take the deck scope and pin it
status: Done
assignee:
  - '@claude'
created_date: '2026-12-04T17:12:00Z'
updated_date: '2026-12-04T18:10:00Z'
labels:
  - tests
  - study
  - ci
dependencies: []
references:
  - Tests/UI/test_study_flashcards_real_service_contract.py
  - tldw_chatbook/Study_Interop/server_study_service.py
  - tldw_chatbook/tldw_api/client.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_study_flashcards_real_service_contract.py::test_real_service_workspace_scope_lists_and_creates_through_real_signatures` has been red on dev since PR 3878 (TASK-44246, commit 2c60fc82c0, merged 2026-12-03). `ServerStudyService.list_scoped_decks` now sends `workspace_id` and `include_workspace_items=False` to `TLDWAPIClient.list_flashcard_decks`. The test's hand-written fake of that client takes neither keyword, so the mounted app's deck load ends in `TypeError`. The node is in the UI PR gate: it fails UI Fast Lane (8), and through it the required check, on every pull request into dev.

The service is right. The real client has taken both keywords since 2026-04-25 (5ca1badf59c), and the server's `GET /api/v1/flashcards/decks` accepts both. The fake is the side that drifted. Twenty open pull requests carry one identical repair of the fake, none of them merged. That repair makes the fake accept the keywords, but the test still passes when the service stops sending them.

This task turns the node green on dev in a pull request of its own, and makes the test fail when the scope is not sent or when the fake takes something the real client does not.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The node test_real_service_workspace_scope_lists_and_creates_through_real_signatures passes on dev with no product code changed
- [x] #2 The workspace test fails when the service sends no scope at all, sends a scope that names no workspace, or asks for global decks alongside the workspace's
- [x] #3 The fake's deck listing answers each scope as the server endpoint does: one workspace's decks for a workspace id, otherwise global decks only unless include_workspace_items is true
- [x] #4 A test fails when a method of the fake takes a parameter that the TLDWAPIClient method of the same name does not take (name, kind or default)
- [x] #5 The rest of the file and the three test files that import its helpers pass
- [x] #6 An open pull request that carries the shared one-file fixture commit loses that commit on a rebase onto this change, with no conflict to resolve
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the failure on unchanged dev. Read the real client method and the server endpoint to decide which side drifted.
2. Tally the test file's blob on every open pull request head, since a gate that blocks everyone is usually being repaired in several places.
3. Carry the repair those pull requests share as the first commit, unchanged, so their copy drops out on rebase.
4. Second commit: give the fake the server's default for an omitted flag, assert the scope of the recorded deck requests, add a check of the fake's parameters against the real client.
5. Mutation runs against the service and the fake; run the file, its importers and the related Study and client tests; ruff; preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only change, one file. No product code changed.

**Which side was wrong.** The fake. `TLDWAPIClient.list_flashcard_decks` has taken `include_deleted`, `workspace_id` and `include_workspace_items` since 5ca1badf59c (2026-04-25). The server handler takes the same five parameters (`tldw_server` main c786f6fdd8 and dev a5abef2942, read on GitHub). The fake was written on 2026-10-05 with `limit` and `offset` only, which was enough until TASK-44246 made the service use the other two. PR 3878's own CI never ran this file: its UI Fast Lane was skipped, every job that did run passed, and the log of its "Dev smoke and affected contracts" job has no line for the file.

**What changed.**
- Commit 1 is 83719d0672 cherry-picked unchanged: the fake takes the real signature and filters decks by scope. Twenty open pull requests carry this repair (17 as a one-file commit with the same `git patch-id`, three inside larger commits: 3899, 3909, 3970).
- Commit 2:
  - An omitted `include_workspace_items` now means global decks only, as on the server (its default is False; `list_decks` in the server's ChaChaNotes DB adds `workspace_id IS NULL` unless the flag is true). The shared repair returned every deck in that case.
  - The workspace test asserts the scope of every deck request the fake recorded: each request that names a workspace is `("workspace-1", False)`, and none asks for a mixed page.
  - `test_fake_server_client_takes_only_real_client_parameters` compares each fake method with the `TLDWAPIClient` method of the same name and fails on a parameter the real one lacks (name, kind or default). The fake may take fewer.
  - `create_flashcard_deck` and `create_flashcard` took `request`; the real client takes `request_data`. Renamed. The service passes it positionally, so nothing was misbehaving.
  - `list_flashcards` takes four of the real method's nine keywords (`deck_id`, `q`, `limit`, `offset`). Left as is: those are the four the service sends, and the fake models no other filter.

**Evidence** (Windows 10, Python 3.12.10, private test profile, 2026-12-04, branch `fix/study-real-service-contract-deck-scope` on dev 41f8b6a4d1):
- Unchanged dev: the node fails, 1 of 1, with the `TypeError` from the description.
- Commit 1 alone: the node passes.
- Both commits: the file passes, 4 of 4.
- Mutations, one at a time, each put back afterwards:

  | Mutation | Shared repair only | This change |
  |---|---|---|
  | `list_scoped_decks` sends no scope | passes | fails (deck list never shows) |
  | `workspace_id=None` sent | not run | fails (deck list never shows) |
  | `include_workspace_items=True` sent | not run | fails (scope assertion) |
  | fake takes `request` again | not run | fails (parameter check) |
  | fake deck list takes `**kwargs` | not run | fails (parameter check) |

- The file, its three importers (`test_study_controls_geometry.py`, `test_study_flashcards_quit_mid_rebuild.py`, `test_study_user_text_literal.py`), `Tests/tldw_api/test_flashcards_client.py`, `Tests/Study_Interop/test_typed_quiz_and_deck_contract.py`, `test_server_study_service.py`, `test_study_scope_service.py` and `Tests/Architecture/test_study_handler_service_keywords.py` in one run: 111 passed, 1 failed. The failure is `test_server_study_service.py::test_server_study_service_from_config_returns_provider_backed_service` (`RecoveryRequired: raw_source_selection_changed`). It fails the same way when its file runs alone, and this change does not touch that file or anything it imports.
- Rebase: `git cherry` marks the fixture commit of all 17 one-file pull requests as already present on this branch. A real `git rebase` of PR 3945's head onto this branch skipped it ("skipped previously applied commit 83719d0672") and finished with no conflict. The same rebase of PR 3970's head stops on one conflict in this file, the `elif` line of the deck filter; keeping this branch's side resolves it. 3899 and 3909 carry the repair the same way and were not rebased here.
- After the rebase onto dev b29d18c84f (the measurements above were taken on 41f8b6a4d1; only CI files differ between the two): the file and its three importers, 17 passed.
- `ruff check` and `ruff format --check` (0.16.6, the version CI pins) pass on the file.
- `./scripts/preflight.sh` on the rebased head: 12 of 13 checks pass. "Canvas Mermaid generated assets" fails on this machine because it requires Python 3.12.11 (`tldw_chatbook/Canvas/mermaid/inputs.json`) and 3.12.10 is installed; this change touches no Canvas file.

**Not verified.** There is no Linux run of this branch: this machine has no Docker or WSL, and since PR 3997 (dev b29d18c84f) the test workflow skips draft pull requests unless they carry the `ci:full` label, so the draft pull request for this task shows its test jobs and the required check as skipped. GitHub's own "update branch with rebase" was not tried against the duplicated commit. Whether the lone `test_server_study_service.py` failure also happens on Linux was not checked.

**Decision.** Commit 2 changes one line inside the shared repair's hunk. That costs a one-line conflict in the three pull requests that carry the repair inside a larger commit, if this merges first. It was kept because the scope assertion alone cannot tell the deck picker's request from the dashboard's: only a fake that never returns a workspace deck to an unscoped request makes "deck 8 is listed" mean "the scope was sent".

Modified: `Tests/UI/test_study_flashcards_real_service_contract.py`, `backlog/docs/lessons-testing-evidence.md`, `backlog/docs/lessons-backlog-hygiene.md`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
