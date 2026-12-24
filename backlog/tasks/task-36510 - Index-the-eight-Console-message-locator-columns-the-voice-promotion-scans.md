---
id: TASK-36510
title: Index the eight Console message-locator columns the voice promotion scans
status: Done
assignee:
  - '@codex'
created_date: '2026-10-23 22:44'
updated_date: '2026-12-21 18:21'
labels:
- follow-up
- performance
- database
priority: medium
references:
- Tests/Performance/test_speculative_voice_latency.py
- Packaging/speculative_voice_history_gate.py
- scripts/index_plan_pin_census.tsv
dependencies:
- TASK-36390
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-36390 and its review (2026-10-23). The speculative-voice history gate promotes a completed pair by probing every message-locator column with `SELECT 1 ... WHERE <column> IN (?, ?)`. On a database with no `sqlite_stat1` (no DB module here runs `ANALYZE`, so this is every user's database), eight of those columns have no index that leads with them, and each probe scans its table:
- `console_hook_continuation_receipts`: `assistant_message_id` and `parent_assistant_message_id`
- `console_machine_followup_receipts`: `assistant_message_id` and `parent_assistant_message_id`
- `console_response_rule_drafts.message_id`, `console_response_rule_fixtures.message_id` and `console_response_rule_validations.message_id`
- `console_response_rule_assessments.message_id`. Its only index, `idx_response_rule_assessments_source`, is `(conversation_id, message_id)`.

The measured fresh-commit median paired delta is 5.1 ms, against the gate's 2.0 ms limit. A probe that indexed seven of the columns brought the gate's scan count to 0 and the delta to 0.06 ms.

The gate under-reports. It runs `ANALYZE` after seeding and leaves `conversation_id` all-NULL, so the planner skip-scans the assessments index, and the gate counts 14 scans (7 x 2) instead of 16.

TASK-36390 marks the history node `xfail(strict=True)` on this task.

The columns are `REFERENCES messages(id) ON DELETE CASCADE` children, so the indexes probably also help message deletes. Nobody has measured that.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 On a fresh schema with no sqlite_stat1, each of the eight columns is searched through an index rather than scanned, by a schema migration
- [x] #2 Each new index has a query-plan pin captured with sqlite_stat1 absent
- [x] #3 The voice history gate reads its query plans before any ANALYZE, so a locator column without a leading index fails it
- [x] #4 The history node's strict xfail is removed and the node passes
<!-- AC:END -->

## Implementation Plan

ADR required: no
ADR path: backlog/decisions/338-low-latency-speculative-duplex-voice-pipeline.md
Reason: Restore the existing benchmark and verify the shipped v88 migration (TASK-42517). No schema or threshold change.

1. Verify all eight existing index pins against fresh and upgraded databases without statistics.
2. Remove ANALYZE from seeding and test that both histories remain free of statistics.
3. Remove the strict xfail, compare against the current pinned inventory and verify both timing limits and scan counts.

## Implementation Notes

TASK-42517 shipped the eight leading indexes in v88 and their named plan pins. The v72 migration test passed for fresh, v87 and v88 databases without sqlite_stat1. No additional migration or ADR was needed under ADR-338.

Removed ANALYZE from Packaging/speculative_voice_history_gate.py and the strict xfail from Tests/Performance/test_speculative_voice_latency.py. Both histories now check 33 plans, zero scans, absent sqlite_stat1 and the existing timing limits. The new statistics assertion failed against the original seeding code. On in-memory copies of each seeded history, dropping idx_response_rule_assessments_message yielded SCAN. ANALYZE then hid the regression with a skip-scan on idx_response_rule_assessments_source.

The initial wall-clock measurements missed the fresh-commit large p95 limit of 100 ms under load (103.982709 ms and 192.19025 ms isolated). TASK-38712 keeps the release wall gate and checks CPU scaling on shared runners. Its ten indexed runs passed, and dropping the assessments index failed all ten controls. All 16 targeted tests passed, including the release manifest checks, and Ruff checks and formatting passed.
