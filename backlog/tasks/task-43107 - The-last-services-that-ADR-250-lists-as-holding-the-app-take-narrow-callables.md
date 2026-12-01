---
id: TASK-43107
title: The last services that ADR-250 lists as holding the app take narrow callables
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29 18:50'
updated_date: '2026-12-01 08:25'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - architecture
dependencies:
  - TASK-41051
priority: low
references:
  - tldw_chatbook/app_service_wiring.py
  - backlog/decisions/250-application-services-bundle.md
  - Tests/Architecture/test_application_services_bundle.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-41051 made the Study, Quiz, Research, Daily Report, briefing, reminder and automation services take narrow callables. ADR-250 lists more services that get the whole app, and they were outside that task:
- the local media and watchlists services, through `notification_app = self`;
- `LibraryLocalRagSearchService(self)`, which the automation handler reaches through its search-service getter;
- the server provider's `credential_store_factory=lambda: self.server_credential_store`, which closes over the app.

`dispatch(notify=...)`, added by TASK-41051, is enough for the first two.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The media and watchlists services and the Library search service take only the members or callables they use
- [x] #2 The credential-store hand-off does not close over the app, or the notes say why a late read needs it
- [x] #3 The narrow-hand-off guard in test_application_services_bundle.py covers each of them, shown red first
<!-- AC:END -->

## Implementation Plan

What each holder reads from the app at base a427772225:

| Holder (site) | Reads |
| --- | --- |
| `local_media_reading_service.notification_app = self` (`app_service_wiring.py:3305`), also reached as the direct Library provider's `_service._media` | `notify`, through `dispatch(app=...)` |
| `local_watchlists_service.notification_app = self` (`:3309`) | `notify`, through `dispatch(app=...)` |
| `LibraryLocalRagSearchService(self)` (`:2439`), also `library_provider(rag)._rag_service` | `notes_user_id`, `notes_scope_service`, `media_reading_scope_service`, `chachanotes_db`, `prompt_scope_service`, and the app's RAG runtime cache through `current_app_rag_service` / `cache_app_rag_service` |
| `credential_store_factory=lambda: self.server_credential_store` (`:1365`) | `server_credential_store`, once, on the provider's first read |

1. Guard first (criterion #3): `NARROWLY_BUILT` in `Tests/Architecture/test_application_services_bundle.py` gains the media, watchlists and Library search services and `RuntimeServerContextProvider`. The AST guard also refuses an assignment in `app*.py` that stores the app on another object; the built-app guard checks the four objects, pins their toasts to `app.notify`, their getters to the app's members and the provider's factory to the app's store. Run it red at base.
2. Media and watchlists: `notification_app` becomes `notify` (constructor argument and attribute), passed to `dispatch(notify=...)` as TASK-41051 did; the wiring assigns `self.notify`.
3. Library search: the constructor takes one late getter per member it reads and two callables for the RAG cache, which the app supplies as bound methods over `semantic_availability`'s helpers (the `_local_automation_health` pattern). A `from_app` classmethod builds the same readers over an app-like double, for the tests, the RAG eval harness and the dated QA probes that build the service over one.
4. Credential store (criterion #2): decide whether the late read needs the app and record why in the notes.
5. Move the tests that pass `notification_app=` or construct the search service over an app to the narrow arguments, with the same meaning. Lower any ratchet the change shrinks.
6. Prove no regression by failing test ids, head against base, over every changed test file and every test file importing a changed module.

## Implementation Notes

- Media and watchlists: `LocalMediaReadingService` and `LocalWatchlistsService` take `notify` (argument and attribute) in place of `notification_app` and pass it to `dispatch(notify=...)`, the TASK-41051 path (`markup=False`, settings checks and fallback unchanged). The wiring assigns `self.notify`, the same bound method on the same thread as before; the two assignment pairs became one loop.
- Library search: `LibraryLocalRagSearchService` takes five late getters (`notes_user_id`, `notes_scope_service`, `media_reading_scope_service`, `chachanotes_db`, `prompt_scope_service`) and a `rag_cache_getter`/`rag_cache_setter` pair. The cache stays app state, because `resolve_semantic_rag_service` (Chat, Search) reads and writes the same attributes, so the app supplies two bound methods over `semantic_availability`'s helpers (`_cached_rag_service`, `_cache_rag_service`), the `_local_automation_health` pattern. The getters stay late-bound, as the attribute reads they replace were. `from_app(app)` builds the same readers over an app-like double, with `getattr(..., None)` as before; tests, the RAG eval harness and the seven dated QA probes under `Docs/superpowers/qa/2026-08-*` that built the service over an app or a double use it (113 test sites in 20 files, 7 probe sites). Production never calls it.
- AC#2, the credential store: the hand-off stays `credential_store_factory=lambda: self.server_credential_store`. The late read needs the app because the app's `server_credential_store` property is the store's one owner. It builds the store on first read, off the boot path (keyring backend discovery, TASK-21111(b), pinned by `test_startup_init_hygiene.py`). It also keeps the unavailable reason beside the store and lets a setter inject one (slots pinned by `test_service_wiring_mixin.py`). The provider memoizes whatever the factory returns, and both sides must hold the same object whichever reads first (`test_runtime_policy_full_app.py`, `test_screen_navigation.py`). A builder that does not reach the app would give the provider a second store and a second keyring discovery. The lambda reads that one member, the narrow-callable shape TASK-41051 uses (`lambda: self.active_server_id`); moving ownership out of the app would rewrite those pins for no change in behaviour.
- AC#3, guards in the laned `Tests/Architecture/test_application_services_bundle.py`: `NARROWLY_BUILT` gains the three services and `RuntimeServerContextProvider`. The AST guard also refuses an assignment in `app*.py` that stores the app on another object. The built-app guard checks all four objects, pins the media and watchlists toasts to `app.notify`, the five search getters to the app's members, the cache pair to the app's bound methods and the provider's factory to the app's store.
  - Red at base code with only the guard changed: the AST guard named `app_service_wiring.py:3305` and `:3309` (`notification_app = self`) and `:2439` (`LibraryLocalRagSearchService(self)`); the built guard reported `LibraryLocalRagSearchService._app`, `LocalMediaReadingService.notification_app`, `LocalWatchlistsService.notification_app`.
  - Under temporary source edits, each reverted: `credential_store_factory=lambda: self` turned both guards red; `service.notify = print`, a getter returning None and a different cache setter each turned the built guard red.
- `test_local_watchlists_service_evaluates_completed_run_alerts_into_notifications` now also checks that the alert toast reaches the `notify` it was given; red with `notify=` removed from the watchlists dispatch call. The media dispatch tests already pin the dispatch keywords; they now pass a `notify` sentinel where they passed an app sentinel.
- No regression, by failing test ids at base a427772225 (detached worktree) and head, over 139 test files: every changed test file, every test file that imports or names a changed module or class, and the RAG eval files that use the harness (`Tests/Architecture` ran separately, serially). Base: 591 failed, 8 errors (595 ids). Head: 596 failed, 20 errors (612 ids); 540 of them are the local `RecoveryRequired` trap. No id failed only at base. 17 failed only at head:
  - 16 in `Tests/RAG_Eval/test_runner_error_paths.py`: its two fake seams replace the harness's `LibraryLocalRagSearchService`, which the harness now builds with `from_app`. The fakes gained that classmethod; the file then passed 17 of 17, as at base.
  - `test_library_shell.py::test_library_lifecycle_explore_persists_without_changing_sections` ("Explore did not reveal the full Library rail") passed alone three times on each side: a load flake.
- The changed files that the local `RecoveryRequired` trap stops plainly (`test_library_keyword_and_then_prefix.py`, `test_library_keyword_cross_seam.py`, `test_library_rag_scope.py`, `test_local_media_reading_service.py`, `test_fts5_match_forms_shared.py`) ran under a temporary module-level `bootstrap_profile` marker on both sides. Each side: 141 passed, 2 failed, the same 2 ids (`test_console_scope_resolution_*` in `test_library_rag_scope.py`). The marker was then removed. `test_profile_switch_mid_session_reroutes_and_renames_the_disclosure` fails alone on both sides (its profile read hits the same trap).
- `Tests/RAG_Eval/test_hyde_probe.py` and `test_granularity_census.py`, which load two of the edited probes: 45 passed on each side. The seven probes parse.
- Gates at head: `Tests/Architecture` serially, 1536 passed, 5 skipped; preflight (Python 3.12) passed; `Tests/lint/ruff_gate.py` passed; `ruff check tldw_chatbook --select F` clean; the two boot-import ratchets passed.
- Ratchets: `app_service_wiring.py` stays at its 3704-line pin; the media service keeps its exact 6911; the app-lookup census is unchanged (`Library` 6).
- Files: `Library/library_local_rag_search_service.py`, `Media/local_media_reading_service.py`, `Subscriptions/local_watchlists_service.py`, `app_service_wiring.py`, the guard file, the moved tests and the seven QA probes.
