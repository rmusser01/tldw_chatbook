---
id: TASK-45071
title: Make the Study real-service test's server fake take the deck scope and pin it
status: Done
assignee:
  - '@claude'
created_date: '2026-12-04T17:12:00Z'
updated_date: '2026-12-04T20:30:00Z'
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
`Tests/UI/test_study_flashcards_real_service_contract.py::test_real_service_workspace_scope_lists_and_creates_through_real_signatures` has been red on dev since PR 3878 (TASK-44246, commit 2c60fc82c0, merged 2026-12-03). `ServerStudyService.list_scoped_decks` now sends `workspace_id` and `include_workspace_items=False` to `TLDWAPIClient.list_flashcard_decks`. The test's hand-written fake of that client takes neither keyword, so the mounted app's deck load ends in `TypeError`. The node is in the UI PR gate: it fails UI Fast Lane (8), and through it the required check, on every pull request into dev whose run includes the UI Fast Lane (mainly the ones that change UI source).

The service is right. The real client has taken both keywords since 2026-04-25 (5ca1badf59c), and the server's `GET /api/v1/flashcards/decks` accepts both. The fake is the side that drifted. When this task was filed, twenty open pull requests carried one identical repair of the fake, none of them merged. That repair makes the fake accept the keywords, but the test still passes when the service stops sending them.

This task turns the node green on dev in a pull request of its own, and makes the test fail when the scope is not sent or when the fake takes something the real client does not.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The node test_real_service_workspace_scope_lists_and_creates_through_real_signatures passes on dev with no product code changed
- [x] #2 The workspace test fails when the service sends no scope at all, names no workspace, leaves include_workspace_items out, or sends it as anything but False
- [x] #3 The fake's deck listing returns the decks the server endpoint would for every request a passing run can send, and every request it answers differently (no workspace, and include_workspace_items left out or sent as a false value other than False) fails the test
- [x] #4 A test fails when a public callable of the fake accepts a call that the TLDWAPIClient method of the same name rejects (missing method, sync against async, positional order, or a parameter's name, kind or default), with a control for each
- [x] #5 The rest of the file and the three test files that import its helpers pass
- [x] #6 Every open pull request that carries the shared repair still merges with dev without conflict after this change, and the one-file copies of it drop out on rebase
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the failure on unchanged dev. Read the real client method and the server endpoint to decide which side drifted.
2. Tally the test file's blob on every open pull request head, since a gate that blocks everyone is usually being repaired in several places.
3. Carry the repair those pull requests share as the first commit, unchanged, so their copy drops out on rebase.
4. Later commits: assert the scope of the recorded deck requests, add a check of the fake's parameters against the real client.
5. Mutation runs against the service and the fake; run the file, its importers and the related Study and client tests; ruff; preflight.
6. Local code review in place of the review bots; fix what it finds.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only change, one file. No product code changed.

**Which side was wrong.** The fake. `TLDWAPIClient.list_flashcard_decks` has taken `include_deleted`, `workspace_id` and `include_workspace_items` since 5ca1badf59c (2026-04-25). The server handler takes the same five parameters and defaults `include_workspace_items` to False (`tldw_server` main c786f6fdd8 and dev a5abef2942, read on GitHub). The fake was written on 2026-10-05 with `limit` and `offset` only, which was enough until TASK-44246 made the service use the other two. PR 3878's own CI never ran this file: its UI Fast Lane was skipped, every job that did run passed, and the log of its "Dev smoke and affected contracts" job has no line for the file.

**What changed.**
- Commit 1 is 83719d0672 cherry-picked unchanged: the fake takes the real signature and filters decks by scope. The fake's deck filter is byte-identical to that repair in the final tree.
- The workspace test allows a deck request exactly two scopes, `(None, False)` and `("workspace-1", False)`, requires the second, and checks the flag by identity, as the fake does. This pins what goes over the wire: the server itself reads the flag only for a request that names no workspace.
- When the workspace deck list never shows, the failure names the scopes that were sent.
- `_calls_only_the_fake_takes` compares every public callable of the fake with the `TLDWAPIClient` method of the same name: the method exists, is async on both sides or neither, the fake's positional parameters are the real method's first ones, and every other parameter has the real kind and default. The fake may take fewer parameters. Eleven small control classes show what it reports and what it allows.
- `create_flashcard_deck` and `create_flashcard` took `request`; the real client takes `request_data`. Renamed. The service passes it positionally, so nothing was misbehaving.
- `list_flashcards` takes four of the real method's nine keywords (`deck_id`, `q`, `limit`, `offset`), the four the service sends. It now refuses a call without a deck or with a search text, because it models neither.

**Evidence** (local runs: Windows 10, Python 3.12.10, private test profile, 2026-12-04).
- Unchanged dev 41f8b6a4d1: the node fails, 1 of 1, with the `TypeError` from the description. On Linux the same failure is the one red node of "UI Fast Lane (8)" on PR 3993 (job 145099441076: 1 failed, 413 passed).
- Commit 1 alone: the node passes.
- The first push of this branch (d1ab8f5021) on Linux, run 47391859997, job 145257330204, Python 3.12.16: the file 4 passed, its three importers 6, 5 and 2 passed. Its UI Fast Lane was skipped ("No UI source change"), so the node has not run inside its shard on this branch.
- The final test file, on dev c760598803: the file 15 passed. The file, its three importers (`test_study_controls_geometry.py`, `test_study_flashcards_quit_mid_rebuild.py`, `test_study_user_text_literal.py`), `Tests/tldw_api/test_flashcards_client.py`, `Tests/Study_Interop/test_typed_quiz_and_deck_contract.py`, `test_server_study_service.py`, `test_study_scope_service.py` and `Tests/Architecture/test_study_handler_service_keywords.py` in one run: 122 passed, 1 failed. The failure is `test_server_study_service.py::test_server_study_service_from_config_returns_provider_backed_service` (`RecoveryRequired: raw_source_selection_changed`). It fails the same way when its file runs alone, and this change does not touch that file or anything it imports. After the last rebase, onto dev 9c8342b6c3, the file and its three importers were run again: 28 passed.
- Mutations of the product, one at a time, each put back afterwards:

  | Mutation | Shared repair only | Shared repair + first assertion | This change |
  |---|---|---|---|
  | `list_scoped_decks` sends no scope | passes | fails | fails |
  | it sends `include_workspace_items=True` | not run | fails | fails |
  | it sends `workspace_id=None` | not run | fails | fails |
  | it leaves `include_workspace_items` out | not run | fails | fails |
  | only the deck picker's request loses its scope | not run | passes | fails |
  | it sends `include_workspace_items=0` | not run | not run | fails |

  "First assertion" is the one in the first push: every request that names a workspace names this one. The last row passed on this branch until the flag was compared by identity.
- Mutations of the fake: taking `request` again, or `**kwargs` on the deck list, each fails the parameter check.
- Other pull requests. The repair was on 20 of the 135 heads open into dev at about 17:00 UTC. At 18:32 UTC the owner closed ten of those and consolidated them into PR 4002, which carries the repair as well. At 19:49 UTC it is on 11 of 91 open heads: 3877, 3890, 3893, 3895, 3913, 3917, 3920 and 4002 as a one-file commit, 3899, 3909 and 3970 inside larger commits. `git merge-tree --write-tree` of this branch with each of the 11 is clean, and `git cherry` marks the one-file copy on all 8 as already present (heads fetched at 19:48 UTC). Real `git rebase` runs of five of those heads onto this branch's last test commit finished with no conflict, and each ended with this branch's test file: 4002 and 3877 (their one-file copy skipped as "previously applied commit"), 3899, 3909 and 3970.
- `ruff check` and `ruff format --check` (0.16.6, the version CI pins) pass on the file. `./scripts/preflight.sh`: 12 of 13 checks pass. "Canvas Mermaid generated assets" fails on this machine because it requires Python 3.12.11 (`tldw_chatbook/Canvas/mermaid/inputs.json`) and 3.12.10 is installed; this change touches no Canvas file.

**Review.** The review bots skipped the pull request, so a local code review stood in. Its passes, findings and outcomes are recorded in a comment on the pull request, posted with the push that carries these notes.

**Not verified.** The final head has not run on Linux when this was written; the Linux result above is the first push's. The node has not run inside "UI Fast Lane (8)" on this branch at all. GitHub's own mergeability after this merges, and its "update branch with rebase", were not observed for the carrying pull requests; the merge result is from local `git merge-tree`. Whether the lone `test_server_study_service.py` failure also happens on Linux was not checked.

**Decided by the owner (AC #3), 2026-12-04.** AC #3 was first written as "the fake's deck listing answers each scope as the server endpoint does (one workspace's decks for a workspace id, otherwise global decks only unless include_workspace_items is true)". The branch does not meet that wording. Asked "Keep the fake's shared line, with acceptance criterion 3 reworded?", the owner answered "Keep shared line", so the criterion now carries the reworded text and is ticked against it. The two options as they were put, each measured:
- Keep the shared line (chosen). The fake answers a request that names no workspace and leaves `include_workspace_items` out, or sends it as a false value other than `False`, with every deck; the server answers it with global decks only. No passing run can send such a request: all six product mutations above fail. Every open carrier merges cleanly with this branch (11 of 11).
- Use the server's default in the fake (one line, `elif not include_workspace_items`; not chosen). AC #3 would then be met as first written. The first push did this: a three-way merge of each of the 20 heads that carried the repair then conflicted with that tree (20 of 20), and `scripts/merge_queue.py` evicts a conflicting pull request instead of rebasing it. It costs nothing once the carriers have merged or closed.

AC #2 was corrected after review (its last clause misdescribed what the flag does for a request that names a workspace), and #4 and #6 were widened to what the change now does.

Modified: `Tests/UI/test_study_flashcards_real_service_contract.py`, `backlog/docs/lessons-testing-evidence.md`, `backlog/docs/lessons-backlog-hygiene.md`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
