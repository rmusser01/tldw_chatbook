---
id: TASK-41038
title: "The reviewed metadata-only diagnostic list still pins two diagnostics in the files #3480 moved them out of"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: '2026-11-28 20:44'
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- architecture
- diagnostics
priority: medium
references:
- Tests/Architecture/test_persistent_diagnostic_inventory.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Architecture/test_persistent_diagnostic_inventory.py::test_reviewed_diagnostic_changes_are_metadata_only` fails on dev ecad404bd4 (2026-11-15). `REVIEWED_METADATA_ONLY_DIAGNOSTICS` expects two diagnostics in files that no longer contain them:
- "on_child_settled consumer raised" is expected in `Agents/agent_service.py`, but now lives in `Agents/agent_native_execution.py:1515`.
- "Failed to flush Console roleplay context on first persist" is expected in `Chat/console_chat_store.py`, but now lives in `Chat/console_store_first_persistence.py:142`.

Both diagnostics moved in 6125fbc5b8 (2026-11-08, #3480). The test is one of the three Tests/Architecture failures on dev's own baseline. Every architecture-review PR has subtracted it by hand since 2026-11-12, and while it is red it cannot catch a reviewed diagnostic that starts logging more than metadata.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The reviewed list names each diagnostic's current owning file, with its metadata-only fields still checked
- [x] #2 The test passes on dev serially
<!-- AC:END -->

## Implementation Notes

**2026-11-18 (round 16).** Still red at the round-16 wave-1 stack top (dev 97f8c58c0c plus wave 1): `test_persistent_diagnostic_inventory.py` 1 failed / 79 passed serially, on "agent_service.py: expected one diagnostic containing 'on_child_settled consumer raised', found 0". No new task was filed (a duplicate filed in round 16 was dropped in review).

Round-17 sighting (2026-11-19): still red on dev e446ab06eb (seen by TASK-41711 and TASK-41714). A duplicate filed in round 17 was dropped in review.

**Closed 2026-11-28 (architecture-review follow-up burn-down): already fixed on dev.** Evidence is from triage `fu-triage-T4.md` (dev 2df861ec7d), re-checked at dev cf788f548e. No code change.

- **AC#1.** `c0f146afe5` (TASK-42147, 2026-11-21) moved both rows to their current owners, with their metadata-only fields kept (`test_persistent_diagnostic_inventory.py:70-73` and `:124-127`):
  - "on_child_settled consumer raised" is under `Agents/agent_native_execution.py`, with `("type(exc).__name__",)`;
  - "Failed to flush Console roleplay context on first persist" is under `Chat/console_store_first_persistence.py`, with `()`.

  The diagnostics sit at `agent_native_execution.py:1515` and `console_store_first_persistence.py:142`.
- **AC#2.** `run.sh ... pytest -p no:xdist --timeout=2400 Tests/Architecture/test_persistent_diagnostic_inventory.py::test_reviewed_diagnostic_changes_are_metadata_only` at cf788f548e gave 1 passed. The coordinator's serial `Tests/Architecture` run at the same base had no failures.
