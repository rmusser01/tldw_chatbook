---
id: TASK-47529
title: App lookup census UI pin is one above the measured count on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-16 19:03'
updated_date: '2026-12-16 19:03'
labels:
  - tests
  - dev-red
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Architecture/test_app_string_lookup_census.py::test_app_string_lookups_match_their_pin[UI]` is red on dev
`9ce034a4ec`: "UI: 1308 lookups, pinned 1309. Lower the pin to 1308". A dev merge after the pin's last change
(`0a70f5450a`, #4012) removed one literal app lookup under `tldw_chatbook/UI` without lowering the pin. Tests/Architecture
runs only in the nightly tier, so the PR merged green.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The census pins the measured UI count, and the census test passes on dev
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Lowered the `UI` row of `Tests/Architecture/app_lookup_census.tsv` from 1309 to 1308. A ratchet only moves down, so no
review of the removed lookup is needed. Before: 1 failed, 67 passed. After: 68 passed (run.sh, CI-like, dev
`9ce034a4ec` + this branch).

**Rebased onto dev `5abc365452` (2026-12-16).** #4097 moved the pin to 1307, but dev then measured 1306 ("UI: 1306 lookups, pinned 1307"), so the row is now pinned at 1306. This branch changes no UI code, so dev's measurement is the branch's.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
