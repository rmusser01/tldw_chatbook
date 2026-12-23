---
id: TASK-46125
title: Show actual Library search coverage, outcomes and available actions
status: Done
assignee: [codex]
created_date: 2026-12-11 22:00
labels: [library, ux]
dependencies: []
---

## Description

Address the December 11 Library review so users can verify what happened and continue their work.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Word search names its supported families and exclusions. Generation and staging have distinct consequences.
- [x] #2 Compact searches show the outcome and reachable evidence while preserving query and source selection. Footer reflects action gates.
- [x] #3 Verify with agent walkthroughs and focused regressions.
- [ ] #4 F6 moves from the rail into the Search page: to the first evidence card, or to the query box when there is no evidence.
<!-- AC:END -->

## Implementation Plan

ADR required: no
ADR path: N/A
Reason: Presentation fixes and tests preserve existing contracts including ADR-212, ADR-299 and ADR-371.

1. Compare the review with the latest dev behavior and existing regression coverage.
2. Exercise the acceptance criteria using isolated fixtures, then adjust the affected Library surfaces and tests.
3. Verify focused paths, review the diff and record validation evidence and outstanding limits.

## Implementation Notes

Search names the four types it covers and where the others live. RAG Answer names the retrieval method of the active profile. After a run, **N matches · Go to …** on the Run row moves focus to the first evidence card. The footer shows `o` only on a card and `u` only when there is evidence to stage. A resize keeps the evidence in view while the rail search box has focus. F6 crosses from the rail to the first evidence card, or to the query box before there are results; before, Search had no F6 target and the key returned to the rail.

Rebased on 2026-12-22 over TASK-34000.34, which had reworked the same panel. Kept from dev: the **Run** label, the per-mode placeholders and the provider line. Dropped from this task: the separate "Search words" and "Ask with sources" labels, and hiding the panel's query box in short terminals, because dev moves focus to that box.

The line naming the excluded types sits under the evidence, not above the source toggles: there it pushed the Evidence and Answer headings off an 80x24 screen, which this task originally avoided by hiding the query box. The evidence is re-anchored only when the panel's own size changes with focus already in the rail box. Textual sends `Resize` for content changes too, and re-anchoring then hid the paid-provider line that a repeated rail Enter had just revealed.

The agent walkthrough and its limits are in Docs/QA/library-ux-agent-validation-2026-12-11.md.
