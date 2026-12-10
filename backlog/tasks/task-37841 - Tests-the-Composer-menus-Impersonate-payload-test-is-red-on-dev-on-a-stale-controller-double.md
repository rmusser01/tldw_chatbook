---
id: TASK-37841
title: 'Tests: the Composer menu''s Impersonate payload test is red on dev on a stale
  controller double'
status: Done
assignee:
- '@codex'
created_date: 2026-10-30 01:31
labels:
- tests
- console
dependencies: []
priority: low
updated_date: 2026-12-10 18:58
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/UI/test_console_composer_menu.py::test_impersonate_payload_obeys_the_provider_contract fails on origin/dev (ed7481a30c) under the plain command with AttributeError: '_maintenance_calls'. Its controller is built with __new__ and lacks an attribute the impersonate path now reads, so the test no longer checks the provider contract it is named for. TASK-35160 and TASK-32084 each recorded it as a known pre-existing red and moved on; TASK-15210 repaired an earlier layer of the same double. Seen again in the review of TASK-37811, where it was the only red in that file on both dev and the branch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test passes under the plain command on dev and still fails if the impersonate payload breaks the provider contract (checked by a mutation)
- [x] #2 The double is built from the real controller seams the impersonate path reads, so the next new attribute fails at a named assertion rather than an AttributeError
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Test setup only. The controller and provider contract keep their existing behavior.
Construct a real controller and in-memory chat store. Record the request at the provider gateway. Verify the existing payload assertions with a passing run and a controlled provider-contract regression.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Replaced the manually initialized controller in Tests/UI/test_console_composer_menu.py with ConsoleChatController, an in-memory ConsoleChatStore, and the existing recording provider gateway. The test now exercises maintenance admission, payload assembly, and completion collection. The composer menu, side-question flow, and companion payload check passed all 43 targeted tests. In separate test processes, omitting the final user turn and including a failed reply each triggered the corresponding assertion. Ruff passed on the edited lines, and repository preflight passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
