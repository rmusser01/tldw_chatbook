---
id: TASK-46172
title: Watchlists release usability
status: In Progress
assignee: [Codex]
created_date: '2026-12-11'
labels: [watchlists, ux]
dependencies: []
---

## Description

Implement the December Watchlists UX review and evaluate the result with LLM agents.

## Acceptance Criteria

- [ ] Address WL01–18 with targeted evidence and documented limitations.
- [x] Preserve existing numeric routes and durable ownership boundaries.
- [x] Record independent agent validation separately from human research.

## Implementation Plan

ADR required: yes
ADR path: backlog/decisions/402-watchlists-goal-navigation-and-safety.md
Reason: Reader layout, scope and cross-view interaction contracts change.

1. Trace the assigned review scenarios against the existing implementation and tests.
2. Implement the corresponding section D recommendations within ADR-402.
3. Exercise affected paths using isolated targeted tests and agent walkthroughs, then record evidence and remaining limits.

## Implementation Notes

The four workstreams implement [ADR-402](../decisions/402-watchlists-goal-navigation-and-safety.md) in the Watchlists destination, panes, scoped local queries and scheduled briefing receipts. See the [validation report](../../Docs/UAT/2026-12-11-watchlists-agent-validation.md) for three agent walkthroughs, Pilot captures, the large SQLite undo exercise and outstanding release gates. The 18 review entries have corresponding work and evidence gaps. Native accessibility and live service checks remain open.

[Draft PR 4148](https://github.com/rmusser01/tldw_chatbook/pull/4148) targets dev. The follow-up covers exact Library retrieval, confirmation-bound Console staging, scheduled notification and kept-copy retention, page continuation and ignored recovery. Keep the release gates open until native accessibility and live service behavior are verified.

2026-12-12 · ADR-402. Nine more finding-specific release checks passed in targeted offline validation. WL18 has partial evidence. Native accessibility and representative human testing remain open. See Docs/UAT/2026-12-11-watchlists-agent-validation.md.

2026-12-22 · Rebased onto dev `3be33fae3c` as one commit. Dev had since shipped its own versions of several parts, so these were dropped in favour of dev's: the next-briefing input preview, Turn off and Settings buttons in Briefings, the missing-provider copy, the source-summary retry, the replacement `?` panel, the pause choice in the source dialog and the empty-Read layout. New code moved out of the screen into `reader_actions.py`, `source_edit.py`, `activity_evidence.py` and `article_transfer.py`, which load on use, so no size limit was raised. The validation report's December 11 and 12 results describe the branch before this rebase.
