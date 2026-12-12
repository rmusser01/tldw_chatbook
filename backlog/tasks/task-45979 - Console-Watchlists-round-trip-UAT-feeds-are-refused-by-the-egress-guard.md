---
id: TASK-45979
title: Console Watchlists round-trip UAT feeds are refused by the egress guard
status: To Do
assignee: []
created_date: '2026-12-12 03:40'
labels:
  - testing
  - follow-up
  - architecture-review-2026-10-25
dependencies: []
priority: medium
references:
  - backlog/tasks/task-45973 - UI-tests-hidden-behind-the-config-redirect-fail-for-other-causes.md
  - Tests/QA/test_console_watchlists_workflow_uat.py
  - tldw_chatbook/Utils/egress.py
  - tldw_chatbook/Subscriptions/local_watchlists_service.py
---

## Description

Found by TASK-45973 (2026-12-12, base dev 2ea33145bc). `Tests/QA/test_console_watchlists_workflow_uat.py::test_console_round_trip_uses_receipts_schedule_and_briefing_provenance` was red on the config redirect (`raw_source_selection_changed`). TASK-45973 gave it the `bootstrap_profile` marker (it only reads config). It now fails later: `Console bridge exceeded 10 seconds`.

The scripted model stalls at stage 5 waiting for the three source checks, and all three runs end `failed` with `connection_failure` ("The source could not be reached."). The fixture feed server on 127.0.0.1 records zero requests. Cause: since cd65558bc9 (2026-10-12, "persist conservative URL provenance across fetches"), a source created by the agent's `watchlists_create_sources` stores `url_provenance: unknown`, and `egress.source_trusted_origins` gives an unknown-provenance URL no self-trust, so the loopback fetch is blocked as `private`. A probe under the same sandbox showed loopback itself reachable, `evaluate_url_policy` blocked for unknown provenance and allowed for `user_entered`.

This is a deliberate security change, so the test has drifted. It needs a re-pin that keeps its evidence, including the peak concurrency measured at the fixture server. Possible routes: select a config whose `[web_security] allowed_hosts` names the loopback host (the user-facing seam, but this path reads config through several modules that bind `get_cli_setting` at import), or serve the fixture feeds from a host the policy treats as public. TASK-45973 left it, because the node is outside its scope and the re-pin is not a one-line change.

## Acceptance Criteria
- [ ] The round-trip node passes with its feed checks really fetched, and still asserts the same evidence, peak check concurrency included
- [ ] The re-pin goes through a supported seam, not by weakening the egress policy for every test
