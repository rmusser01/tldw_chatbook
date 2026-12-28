---
id: TASK-54387
title: The Console can stop updating after Settings closes
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-28 09:30'
labels:
  - console
  - settings
  - correctness
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_a_blank_chats_settings_draft_survives_its_own_credential_save` times out now and then in the UI Fast Lane (jobs 161312367692, 161296651084, 160857341021 and 160815525322). The test is right: the app can stop.

What a user can notice: after coming back from Settings, the Console no longer updates. An unused chat does not take a new default model, and a Chat settings draft waiting for its credential does not come back. Visiting another screen and returning does not repair it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A control-bar update the Console asks for while another screen covers it still runs when that screen closes at once; the test for this fails on dev d8a2a5b27f
- [ ] #2 With that order forced, the failing test cases (context-elsewhere, during-discovery, during-retry-away-and-back) time out on dev and pass with the fix
- [ ] #3 It is shown whether the wait ends by itself, and whether PR 4524 already repairs it
- [ ] #4 The existing tests of the Console's syncs and of the Settings return pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the four failed jobs and the code from Return to the Console's first full sync.
2. Force each suspected order on the unmodified test, with controls, on dev and on the commit before PR 4524.
3. Repair the cause in the app and add a check that fails without it.
4. Run the forced cases again, then the neighbouring tests and preflight.
<!-- SECTION:PLAN:END -->
