---
id: TASK-41043
title: "The local study backend raises AttributeError for flashcard scheduling reset and tag suggestions"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: 2026-11-28 22:10
labels:
- follow-up
- architecture-review-2026-10-25
- bug
- study
priority: low
references:
- tldw_chatbook/Study_Interop/local_study_service.py
- tldw_chatbook/Study_Interop/study_scope_service.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In `Study_Interop/local_study_service.py`, `reset_flashcard_scheduling` and `list_flashcard_tag_suggestions` call methods of the same names on `LearningRepository`. That class has neither method, and neither did `CharactersRAGDB` before TASK-36949.2 moved the learning data out, so both calls raise AttributeError.

`StudyScopeService` forwards both calls to whichever backend is active, and the server backend implements them, so a local profile fails where a server profile works. Nothing in the app calls them yet.

Found by TASK-36949.2 (2026-11-06); re-read on dev ecad404bd4 (2026-11-15).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both methods work against the local learning repository, or refuse with an explicit unsupported-locally error that the scope service passes on
- [x] #2 A test covers each of the two local methods
<!-- AC:END -->

## Implementation Plan

Coordinator ruling (2026-11-28): refuse. Of the two outcomes AC#1 allows, refusing needs no product decision.

1. Base cf788f548e still raises `AttributeError` from both `LocalStudyService` methods: `LearningRepository` has neither operation.
2. Make both local methods raise a server-only `ValueError`, following the study-packs precedent (`_unsupported_study_packs`). `StudyScopeService` forwards without catching, so it passes the refusal on.
3. Add one `_LOCAL_UNSUPPORTED_CAPABILITIES` row per operation, and update the exact-list pin in `test_study_scope_service.py`.
4. New tests: one per operation, through `StudyScopeService` over a real `LocalStudyService(CharactersRAGDB(...))`. Each is shown red at base (`AttributeError`) and green after.
5. Stop `FakeLocalStudyService` in the scope tests from claiming local reset and tag-suggestion success. The real service refuses both.

## Implementation Notes

- AC#1 allows two outcomes: working locally, or refusing with an unsupported-locally error. The coordinator ruled for refusing on 2026-11-28. A local implementation would need product calls: which fields a reset clears (and whether review history goes too), and how tag suggestions match `q` and are ordered.
- `LocalStudyService.reset_flashcard_scheduling` and `list_flashcard_tag_suggestions` raise a server-only `ValueError`, as the study-pack methods do. `StudyScopeService` needed no routing change: it forwards without catching, so the refusal reaches the caller.
- `_LOCAL_UNSUPPORTED_CAPABILITIES` gains one row per operation, with no action ids, as in the study-packs row. The tag list id also gates `get_flashcard_tags`, which works locally, and the update id is the generic flashcard update.
- Review r1: the older `study.flashcard_helpers.local` message also named tag suggestions, though none of its action ids is a tags action. Those words were dropped, so the report lists tag suggestions once. The capability pin was red with only the pin changed, and green after the message changed.
- `FakeLocalStudyService` in the scope tests returned success for both operations, which the real service never could. The fake's two methods and the local routing test's calls to them were removed. The server-mode tests still cover both scope routes.
- Red/green: `test_scope_service_passes_on_the_local_server_only_refusal[...]` (one case per method, through `StudyScopeService` over a real `LocalStudyService` and database) failed before the fix with `AttributeError: 'LearningRepository' object has no attribute ...` (2 failed), and passes after it.
- `Tests/Study_Interop/`: 127 passed, 2 failed. Base cf788f548e: 125 passed and the same 2 failed, both `RecoveryRequired: raw_source_selection_changed`.
- Files: `tldw_chatbook/Study_Interop/local_study_service.py`, `tldw_chatbook/Study_Interop/study_scope_service.py`, `Tests/Study_Interop/test_local_study_service.py`, `Tests/Study_Interop/test_study_scope_service.py`.
