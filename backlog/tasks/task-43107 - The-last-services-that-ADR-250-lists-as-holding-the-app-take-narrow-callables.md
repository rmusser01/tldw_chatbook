---
id: TASK-43107
title: The last services that ADR-250 lists as holding the app take narrow callables
status: In Progress
assignee:
  - '@claude'
created_date: '2026-11-29 18:50'
updated_date: '2026-12-01 06:39'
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
- [ ] #1 The media and watchlists services and the Library search service take only the members or callables they use
- [ ] #2 The credential-store hand-off does not close over the app, or the notes say why a late read needs it
- [ ] #3 The narrow-hand-off guard in test_application_services_bundle.py covers each of them, shown red first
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
