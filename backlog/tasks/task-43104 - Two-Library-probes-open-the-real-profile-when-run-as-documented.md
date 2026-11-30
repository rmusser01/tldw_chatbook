---
id: TASK-43104
title: Two Library probes open the real profile when run as documented
status: To Do
assignee: []
created_date: '2026-11-29 12:35'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
  - library
dependencies: []
priority: medium
references:
  - Helper_Scripts/library_switch_teardown_probe.py
  - Helper_Scripts/library_restyle_attribution_probe.py
  - Helper_Scripts/library_click_probe.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-41761 made `library_click_probe.py` isolate itself: run as documented, it used to open and write the profile under the caller's HOME. `library_switch_teardown_probe.py` and `library_restyle_attribution_probe.py` have the same shape, by reading; neither was run for this.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Run as documented with only HOME pointing at a decoy, each probe leaves the decoy byte for byte unchanged, shown red first
- [ ] #2 Each probe refuses to run on a profile outside its own sandbox
<!-- AC:END -->
