---
id: TASK-47650
title: Client-protocol scan counts a Protocol's annotated attributes
status: Done
assignee:
  - '@claude'
created_date: '2026-12-17 15:14'
updated_date: '2026-12-17 15:14'
labels:
  - architecture-review-2026-10-25
  - ci
  - tests
dependencies: []
priority: high
references:
  - Tests/Architecture/test_server_service_client_protocols.py
  - tldw_chatbook/Prompt_Studio_Interop/server_prompt_studio_service.py
  - tldw_chatbook/tldw_api/client.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Architecture/test_server_service_client_protocols.py::test_service_protocol_lists_exactly_its_client_calls[server_prompt_studio_service.py]` is red on origin/dev 120ee3e63f: "server_prompt_studio_service.py calls client methods its Protocol does not list: ['base_url']". PR #4244 (merge 899cdd5dba, 2026-12-17 13:17Z) made the Studio service read `client.base_url` and listed it in `ServerPromptStudioClient` as `base_url: str`. The scan counts only a Protocol's `def` lines, so the listed attribute reads as unlisted. #4244's own run skipped the architecture lanes (path-based selection), so the red reached dev unseen; it now fails the required "PR Fast Lane (architecture-review tests)" job for every PR that selects the full tier, starting with Roleplay frame B3 (#3981) at the front of the merge queue.

The product code is sound: a Protocol may list a plain attribute. The scan is what is wrong, and this task repairs the scan, not the service.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The protocol test file passes on dev with #4244's Studio service unchanged.
- [x] #2 A Protocol's `name: type` line counts as a listed member: a service that reads it passes, and a listed attribute the service never reads fails as unused.
- [x] #3 A listed attribute must be one `TLDWAPIClient` defines on the class or binds on `self` in `__init__`; any other name fails as a member the client lacks.
- [x] #4 Each rule is pinned by a test that turns red when the rule is removed (mutation-checked).
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the red on dev without any other change, and that no open PR or branch already fixes it.
2. Add tests for the two new helpers (annotated Protocol members; the client's `__init__` attributes) and watch them fail.
3. Count `protocol_members` (methods plus annotated attributes) in the exact-list test; in the defines test, accept an attribute that the class has or that `__init__` binds on `self`.
4. Mutation-check each rule; run the file and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Test-only change in `Tests/Architecture/test_server_service_client_protocols.py`. New helpers: `protocol_attributes` (a Protocol's `name: type` lines), `protocol_members` (methods plus attributes) and `client_instance_attributes` (names `TLDWAPIClient.__init__` binds on `self`, read from `tldw_api/client.py`'s AST, because `hasattr` on the class cannot see an instance attribute such as `base_url`). `test_service_protocol_lists_exactly_its_client_calls` now compares the scan's uses with `protocol_members`; `test_protocol_lists_only_methods_the_client_defines` also checks listed attributes and says "members" in its message. The module docstring states the attribute rule.

The red exists on dev 120ee3e63f (fails alone, 1 failed / 93 passed) and this change fixes it. The service is unchanged.

Evidence (plain pytest, isolated profile):
- Red first: the Studio case plus the two new helper tests fail (`NameError` for the helpers), 3 failed / 93 passed.
- Green: 96 passed.
- M1 (`protocol_members` returns methods only): the Studio case and the members test turn red.
- M2 (attributes checked with `hasattr` on the class only): the Studio defines case turns red (`base_url` is an instance attribute).
- M3 (negative control; `ssl_verify: bool` and `not_on_client: str` added to the Studio Protocol): both are reported as never read, and only `not_on_client` as a member the client lacks. Each mutation was restored with an edit; only the test file differs from dev.
<!-- SECTION:NOTES:END -->
