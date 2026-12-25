---
id: TASK-48371
title: Recommended Models section for beginners in Remote Models
status: Done
assignee:
  - '@claude'
created_date: '2026-12-22 17:45'
updated_date: '2026-12-22 17:45'
labels:
  - models
  - ui
dependencies:
  - TASK-20938
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote Models explains which file of a repository to choose, but a first-time user must already know which repository to search for. Show a short list picked by Chatbook, so a beginner can reach a sensible model file without inventing a search. Use only the metadata requests Remote Models already makes, and keep installing an explicit choice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Before any search, Remote Models shows a "Recommended Models" section with one starting pick and Lightweight, Coding and Reasoning alternatives; each entry states its purpose, repository, file type, download size and licence.
- [x] #2 The section is shown without any network request and stays usable after a failed request.
- [x] #3 Choosing an entry opens the existing repository inspection with one metadata request, and marks and selects the exact main GGUF file or the complete shard set, never an auxiliary GGUF.
- [x] #4 If the recommended file or a shard is no longer in the repository, the screen says so and selects nothing.
- [x] #5 Nothing downloads until the user reviews and confirms the install.
- [x] #6 After search results replace the section, the user can bring it back.
- [x] #7 Choosing another repository after a completed install offers its own install action.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
Reason: four static entries in one module; no new provider contract, request, storage or trust boundary.

1. Add the four entries as plain data, with a helper that finds the exact file set among a repository's candidates.
2. Render the entries in the results pane whenever there are no search results, using the existing repository button handler.
3. On resolution, pin, mark and select the recommended file set in the existing variant list.
4. Clear a completed install when another repository is chosen from the list.
5. Test the data, the entry-to-inspection step and shard-set selection; update the User Guide; check the app live.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Remote Models now shows four models picked by Chatbook until search results replace them. Choosing one runs the same repository inspection a search result runs, and its recommended files are pinned first, marked and selected.

- The list is plain data in `Model_Artifacts/recommended_models.py`. Entries name exact files, not a revision: the Qwen repository moved to a new commit between the lineup proposal and this task with the same files, and inspection pins the current commit anyway. A shard set matches only when every shard is present and in order.
- Cards use the existing repository button and its handler, so there is no second inspection path and no extra request. No new CSS.
- Selecting the recommended files does not start anything. Review and install, and then the consent dialog, are still separate steps.
- Whenever a listed repository is inspected, by card, search or typed ID, it is treated the same.
- Fixed on the way, because the cards make both easy to reach: choosing another repository after a completed install kept the finished install's buttons, and selecting or filtering a variant after an install raised `NoMatches`.
- A search that fails or finds nothing now says so above the cards too. In a narrow window the status line is on the hidden side.

Local code review findings, all fixed: an id on the "Show Recommended Models" button raised `DuplicateIds` when the host restored an install started from search results, which left the install lock held; the message for missing files claimed too much for repositories past the 100-file cap; the variant controls after an install; the hidden search outcome, and then that message outliving the next successful choice; test gaps.

Second review, 2026-12-23, by an independent reviewer. Fixed: the filter guard broke two tests in `test_model_variant_filter_debounce.py`, which PR CI does not run; the variant button stayed enabled after an install but did nothing; choosing a card in a narrow window dropped keyboard focus, which now moves to "Back to repositories" (checked in the real app at 80x30). The test for a card chosen during a search now holds a real request open. Left as they are: showing the recommendations clears the search results, and sizes use the app's shared MiB format.

Added 2026-12-24 after another session reported `test_memory_scenario_new_71_search_resets_expanded_details_to_collapsed` failing. It also failed on clean `dev`, and there were two causes. In the app: a memory estimate that arrived before the detail rows were mounted was dropped, so the panel stayed on "Checking local memory…" with no details button. The variant list, which the sort control rebuilds after every inspection, lost it the same way. An estimate that changes while either is mounting is now applied once the rows are there. In the test: it pressed the first result before its second search had started, which with this change is a recommended card; it now waits for its own result.

Verified 2026-12-22 on a branch from `origin/dev` 3386f816d3, in the real app on scratch profiles. With a network: all four cards, the Qwen shard set selected among 8 choices, the review dialog (31373.8 MiB, cancelled, nothing downloaded), and the drill-down at 80x30. With the network blocked: the cards, and a failed choice that keeps them. Repositories, files, sizes and licences were read from Hugging Face the same day.

Bringing the cards back after a search, and installing from a search result, were checked live after TASK-48401 repaired search.

Files: `Model_Artifacts/recommended_models.py` (new), `UI/Screens/model_remote_view.py`, `Docs/User_Guide/lab.md`, `Tests/Model_Artifacts/test_recommended_models.py` (new), `Tests/UI/test_model_remote_recommended.py` (new), `Tests/UI/test_model_remote_view.py`, `Tests/UI/test_llm_screen_lab_adoption.py`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
