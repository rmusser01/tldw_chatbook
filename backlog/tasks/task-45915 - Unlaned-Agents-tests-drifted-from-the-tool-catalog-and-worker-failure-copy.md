---
id: TASK-45915
title: Unlaned Agents tests drifted from the tool catalog and worker-failure copy
status: To Do
assignee: []
created_date: '2026-12-11 12:27'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies:
  - TASK-45911
priority: medium
references:
  - Tests/Agents/test_library_name_reservation.py
  - Tests/Agents/test_library_tool_provider.py
  - Tests/Agents/test_local_tools_integration.py
  - Tests/Agents/test_denial_provenance.py
  - Tests/Agents/test_canvas_tool_provider.py
  - Tests/Agents/test_local_tool_worker_failure_copy.py
  - Tests/Agents/test_workflow_launch_freshness.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45911 (sweep of unlaned test directories, dev 2bb0e6277d, 2026-12-11). These files are on no pull-request lane, so nothing caught them; the config-redirect red (raw_source_selection_changed) hid some of them until TASK-45911 removed it. Each reproduces alone.
- test_library_name_reservation.py::test_library_reservation_is_one_derived_immutable_union and test_library_tool_provider.py::test_direct_catalog_lists_all_24_descriptor_tools: 21 Library descriptors, the tests expect 24.
- test_local_tools_integration.py (7): five find_load_path / todo_create nodes see tool lists that now lead with find_tools/load_tools; two watchlists_progressive_disclosure nodes fail a '' == ' — ' copy pin.
- test_denial_provenance.py::test_new_tool_result_field_does_not_shift_subclass_positionals: a new positional ToolResult field shifts subclass positionals.
- test_canvas_tool_provider.py::test_real_review_batch_does_not_trust_invalid_canvas_owners[copied|lookalike|disabled|stale]: reviewed == [], expected [('canvas_create',)].
- test_local_tool_worker_failure_copy.py::test_goal_stops_after_a_worker_failure_without_confirmed_effects (14): permission_refused, expected unknown_effect (these also raise the config-redirect red; enrolling the file leaves the same 14 red).
- test_workflow_launch_freshness.py::test_exclusion_after_native_preparation_retains_original_unknown_custody: the child exits 1 without the expected marker.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each red node has a named cause, with the commit that changed the behaviour, and the task notes say whether the product or the test is wrong
- [ ] #2 Every listed node passes; a product defect is fixed red first with a negative control, and a test re-pin keeps the property the test was written for
- [ ] #3 The files run on a pull-request lane, or the task notes say why not
<!-- AC:END -->
