---
id: TASK-38726
title: "The Console scope-picker lister gets its data services passed in"
status: Done
assignee:
- '@claude'
created_date: 2026-11-04 02:52
updated_date: 2026-11-29 18:22
labels:
- follow-up
- architecture-review-2026-10-25
- console
priority: low
references:
- tldw_chatbook/Chat/scope_picker_listers.py
dependencies:
- TASK-36944.5
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-36944.5 broke the Chat/Widgets cycle around the scope picker. The lister in Chat/scope_picker_listers.py still imports the DB directly (`fetch_keywords_for_media_batch`) and reaches into the app through getattr strings to find its services. The task description noted both as context; they were out of its scope.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 scope_picker_listers receives the database and app services it uses from whoever builds it, and does no getattr-by-string lookups on the app
- [x] #2 The lister no longer imports tldw_chatbook.DB
- [x] #3 The scope-picker tests show no new failures against dev
<!-- AC:END -->

## Implementation Plan

1. The four objects the listers look up (`media_db`, `chachanotes_db`, `media_reading_scope_service`, `notes_scope_service`) are final before `TldwCli.__init__` publishes the services bundle, and nothing reassigns them afterwards. (`media_db` is assigned on a parallel-init worker thread, and a second time, to `None`, if that init fails after the open; the bundle is published after the parallel init is joined.) A lister lives for one modal, so the builders can take the objects themselves; no call-time getters are needed.
2. The builders take keyword arguments instead of `app`:
   - media: the scope service and a bound keyword fetch (`Callable[[list[int]], Mapping[int, list[str]]] | None`);
   - notes: the ChaChaNotes database, the notes scope service and the user id;
   - tags: the two databases.
3. `ConsoleRetrievalController._console_scope_picker_listers` passes them from the services bundle (ADR-250): `services.media.scope`, `services.notes.scope`, `services.storage`. It binds `fetch_keywords_for_media_batch` to the Media database with `functools.partial`, the same function as before. The `MediaDatabase` method of the same name is not a substitute: it does not filter trashed media or sort the keywords.
4. Every store read stays on `run_finite_local_worker`; the five offloads that `test_finite_db_retirement.py` counts stay five.
5. Tests: extend the laned import guard in `Tests/Chat/test_scope_picker_listers.py` (no `DB` import, no `app` name and no string `getattr` in the lister module), shown red first; change the two test files that build listers from an app fake. Lower the `Chat` row of `app_lookup_census.tsv`.

## Implementation Notes

- The three builders take keyword arguments and hold no app: `build_media_source_lister(service, fetch_keywords)`, `build_notes_source_lister(db, service, user_id)` and `build_keyword_tag_lister(media_db, notes_db)`. The builder, `ConsoleRetrievalController._console_scope_picker_listers`, passes them from `app_instance.services` (ADR-250): `media.scope`, `notes.scope`, `storage.media` and `storage.chachanotes`. Its `notes_user_id` lookup is unchanged; it is not a service.
- The objects are passed, not getters. All four are final before the bundle is published (`media_db` can be assigned twice before that: the open, then `None` if its init fails afterwards), nothing reassigns them later, and each lister lives for one modal, so there is nothing to re-read.
- The keyword fetch is still `Client_Media_DB_v2.fetch_keywords_for_media_batch`, bound to the Media database by the controller with `functools.partial`. The `MediaDatabase` method of the same name does not filter trashed media or sort the keywords, so it would have changed results. Chat may import the DB by the layer map; AC#2 is this task's own rule.
- Every store read stays on `run_finite_local_worker`: the module still has 5 offloads.
- `app_lookup_census.tsv`: `Chat` 173 to 167.
- Red/green: `test_scope_picker_contract_has_no_widgets_or_textual_import` (laned) now also refuses a DB import, an app-named parameter, name or attribute, and `getattr` in the lister module. Before the change it failed on `imports ['tldw_chatbook.DB.Client_Media_DB_v2']`; it passes now.
- AC#3, with the bootstrap-profile marker applied by a scratch plugin: `test_scope_picker_listers.py`, `test_console_scope_row.py`, `test_console_scope_picker_modal.py` and `test_console_workspace_controller.py` gave 17 failed, 194 passed. Base f25b733e25 gave 18 failed, 193 passed: the same 17 plus `test_workspace_rag_scope_button_opens_modal_with_universe_none`, which is timing-dependent. `test_finite_db_retirement.py` passes.
- Two tests in `test_console_scope_row.py` assigned spy services without re-publishing the bundle; they now use `swap_app_aliases`.
- Review r1: the database reads moved out of the tested lister into the controller's builder, where nothing checked them. `test_scope_picker_listers_get_the_bundles_services_and_databases` in `Tests/UI/test_console_retrieval_controller.py` (a whole-file PR-gate entry) now pins both services, the notes database, the keyword fetch and its bound database, the tag databases, and that `media=None` gives no fetch. Red for each of: `fetch_keywords=None`, the tag databases swapped, the notes `db=None`, and a fetch bound to a missing Media database.
- Files: `tldw_chatbook/Chat/scope_picker_listers.py`, `tldw_chatbook/UI/Console_Modules/retrieval.py`, `Tests/Chat/test_scope_picker_listers.py`, `Tests/Backup_Recovery/test_finite_db_retirement.py`, `Tests/UI/test_console_scope_row.py`, `Tests/UI/test_console_retrieval_controller.py`, `Tests/Architecture/app_lookup_census.tsv`.
