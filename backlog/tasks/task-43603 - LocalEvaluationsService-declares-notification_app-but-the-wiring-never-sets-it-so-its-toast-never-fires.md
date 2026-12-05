---
id: TASK-43603
title: LocalEvaluationsService declares notification_app but the wiring never sets it, so its toast never fires
status: To Do
assignee: []
created_date: '2026-12-01 08:47'
labels:
  - follow-up
  - architecture-review-2026-10-25
dependencies:
  - TASK-43107
priority: low
references:
  - tldw_chatbook/Evaluations_Interop/local_evaluations_service.py
  - tldw_chatbook/app_service_wiring.py
  - Tests/Architecture/test_application_services_bundle.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`LocalEvaluationsService` takes `notification_dispatch_service` and `notification_app`, and its notifications (an evaluation, a dataset or a run created, a dataset updated, a run cancelled) call `dispatch(app=self.notification_app, ...)`. The app's wiring builds it with neither (`_wire_evaluation_services` in `app_service_wiring.py`), and nothing calls `configure_notification_dispatch`. So these notifications never reach the inbox and never toast. It is also the last service that declares a `notification_app`, the app hand-off that TASK-41051 and TASK-43107 removed from the others in favour of `dispatch(notify=...)`. Either the notifications are wanted, and the service gets the dispatcher and a narrow `notify`, or they are not, and the argument and the dead path go.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 `LocalEvaluationsService` no longer declares or holds `notification_app`: it takes the app's `notify` callable instead, or the argument is dropped together with the notification path it serves; the notes give the choice and why
- [ ] #2 If the notifications are kept, the app wires the service's dispatcher and `notify`, and a test through the real dispatch service shows an evaluation notification reaching the inbox and its toast reaching the app's `notify`, red without that wiring
- [ ] #3 The narrow-hand-off guard in test_application_services_bundle.py covers the service: if the notifications are kept, it pins that the service's toast goes to the app's `notify` and is shown red against a wiring that hands over the app; if the argument is dropped, it pins that no listed service declares `notification_app`
<!-- AC:END -->
