---
id: TASK-43107
title: The last services that ADR-250 lists as holding the app take narrow callables
status: To Do
assignee: []
created_date: '2026-11-29 18:50'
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
