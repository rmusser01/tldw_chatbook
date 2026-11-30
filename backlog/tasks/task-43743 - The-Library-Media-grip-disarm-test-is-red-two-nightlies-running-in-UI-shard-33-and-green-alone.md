---
id: TASK-43743
title: "The Library Media grip-disarm test is red two nightlies running in UI shard 33, and green alone"
status: To Do
assignee: []
created_date: '2026-11-30 23:42'
updated_date: '2026-11-30 23:42'
labels:
- follow-up
- ci
- library
- flaky
priority: medium
references:
- Tests/UI/test_library_rail_switch_keeps_reader_and_note.py
- tldw_chatbook/UI/Screens/library_screen.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 30 (2026-11-30, TASK-43741) while reading why the nightlies failed. `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py::test_a_users_own_move_to_a_grip_disarms_the_list_entry[tab-media]` failed in UI Fast Lane shard 33 on both the 2026-11-29 nightly (run 46248510745, job 141304791643) and the 2026-11-30 one (run 46395676822, job 141777363486): "AssertionError: media entry never settled: Button(id='library-media-type-filter' ...". Each was the shard's only red, so it made "UI Fast Lane result: failure" and failed the required aggregate.

On plain dev a1e85a8fc9 the whole function (4 params) passed 4 of 4, twice, serially under the scratch-profile wrapper at load ~19. So it depends on what ran before it in the shard, or on CI speed. TASK-42473 (Done 2026-11-23) changed this focus handler.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause is found with evidence: the shard's earlier files (replay that shard's order locally) or a timing budget
- [ ] #2 The test or the product is fixed and the node passes in its shard order several times in a row
<!-- AC:END -->
