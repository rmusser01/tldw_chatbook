---
id: TASK-45342
title: run_citation_db_call repeats run_owned_db_call_to_end's shield-and-wait loop
status: To Do
created_date: 2026-12-06 20:57
labels:
- follow-up
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat/citation_key_first_use.run_citation_db_call carries its own copy of the loop that DB/base_db.run_owned_db_call_to_end (TASK-44744) now provides: shield the owned call, keep waiting through cancellation, retrieve a late error, re-raise. Two copies of a cancellation contract drift apart; one should delegate to the other.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 run_citation_db_call keeps its memory-database inline path and otherwise delegates to run_owned_db_call_to_end, with no second copy of the loop
- [ ] #2 The existing citation-key cancellation tests pass unchanged
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
