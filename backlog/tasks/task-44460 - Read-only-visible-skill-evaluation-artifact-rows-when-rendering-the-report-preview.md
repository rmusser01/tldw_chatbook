---
id: TASK-44460
title: Read only visible skill-evaluation artifact rows when rendering the report
  preview
status: Done
created_date: 2026-12-02 18:06
priority: medium
references:
- tldw_chatbook/UI/Evals/skill_eval_detail.py
- tldw_chatbook/Evals/skill_eval/storage.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:15
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding UX-02 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Open a completed skill evaluation with a long evidence list, then expand its initial 12-line preview. The UI thread materializes every stored result again for each expansion. Work grows with the entire run even while nearly all evidence is hidden.

Reached through EvalsScreen renders SkillEvalDetail for the selected skill-evaluation run group (UI/Screens/evals_screen.py:3618). Affected code is SkillEvalDetail.compose; storage.iter_artifacts.

Evidence (measured). In the mounted detail over real SQLite, 12, 120 and 1,200 saved artifacts caused 1, 2 and 13 calls to get_run_results and fetched 12, 120 and 1,200 underlying rows on initial compose. Expanding the 120- and 1,200-row views read the full 120 and 1,200 rows a second time, to show at most 36 lines. Exact-multiple pages include an empty sentinel query. Warm provider latency is absent from this workload.

Smallest improvement. Use a count and a bounded ordered preview, then fetch the next visible page on demand. Keep cached rows tied to their selected run, and invalidate on new results.

Related work. Checked artifact preview, full materialization, result paging and SkillEvalDetail. Done TASK-32891 delivered expandable evidence and did not address its per-compose read cost.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A 1,200-artifact initial preview renders its accurate total and 12 matching rows without fetching the other payloads.
- [x] #2 One expansion shows the next 24 in storage order with bounded additional reads; file-backed tests check both row volume and query count for small and large runs.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Verify the mounted artifact preview reads only visible payloads, preserves storage order, and obtains its total without materializing hidden artifacts.

ADR required: no
ADR path: N/A
Reason: Preserve existing evaluation, storage and UI contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Counted artifacts without reading hidden payloads and kept only visible display text on the mounted detail. The 1,200-row trace read 12 rows at launch and 24 additional rows on expansion; a count change invalidates the preview. The six targeted test files passed (79 cases). The repository Ruff ratchet passed. No new ADR.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
