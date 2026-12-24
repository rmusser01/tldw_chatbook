---
id: TASK-48664
title: Explain each stuck run once in the Console transcript
status: To Do
created_date: 2026-12-24 20:44
labels:
- console
- agents
priority: low
updated_date: 2026-12-24 21:21
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A stuck run's reason appears twice in the Console transcript: once as the error step's warning row and again in the System row. This happens for empty-reply stops and the other stop types, sometimes in different words. TASK-48402 already fixed it for a reply cut off inside a tool call; the other stops still repeat themselves. The empty-reply stop also writes nothing to the run log, so "View full log" and the model's search_run_log have no record of why it stopped. The emergency-stop, unoffered-tool and denial stops write one, and so does a cut-off reply since TASK-48402.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each stop is explained once in the Console transcript, live and after resume
- [ ] #2 Inspect keeps the step that recorded each stop
- [ ] #3 An empty-reply stop writes its error to the run log, as the other stops do
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found in A1 review round 14 / live UAT, 2026-12-24
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
