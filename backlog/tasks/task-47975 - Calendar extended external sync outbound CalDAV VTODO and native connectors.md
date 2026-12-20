---
id: TASK-47975
title: 'Calendar: extended external sync (outbound CalDAV, VTODO import, native connectors)'
status: To Do
assignee: []
created_date: '2026-12-20 11:55'
updated_date: '2026-12-20 11:55'
labels:
  - calendar
  - sync
  - interop
dependencies:
  - TASK-47970
priority: low
references:
  - backlog/decisions/386-calendar-local-server-interop-and-screen.md
  - Docs/superpowers/specs/2026-12-08-calendar-feature-design.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both `tldw_server#3019` and Chatbook Calendar v1 intentionally limited external sync to read-only CalDAV `VEVENT` import. Extending external sync with opt-in outbound/two-way CalDAV writes, external `VTODO` import, and native OAuth/API connectors (Google Calendar, Microsoft 365, Proton) enables full round-trip calendar workflows once local read-only CalDAV import (TASK-47970) and upstream server parity contracts are established.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An ADR defines outbound write safety, etag precondition (`If-Match`) conflict handling, `VTODO` mapping semantics, and native provider OAuth/token lifecycle boundaries.
- [ ] #2 External sync supports importing CalDAV `VTODO` items into dated todos and opt-in two-way CalDAV synchronization with explicit conflict surfacing when remote etags diverge.
- [ ] #3 Provider adapter seams support native Google/Microsoft/Proton connectors (in local and/or server mode as advertised by capabilities) without weakening SSRF or credential-storage guarantees.
- [ ] #4 Automated unit and mock-transport integration tests verify `If-Match` conflict handling, `VTODO` parsing, OAuth token redaction, and graceful degradation on unsupported servers.
<!-- AC:END -->
