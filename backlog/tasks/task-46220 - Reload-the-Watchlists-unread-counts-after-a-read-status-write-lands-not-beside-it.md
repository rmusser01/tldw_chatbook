---
id: TASK-46220
title: Reload the Watchlists unread counts after a read-status write lands, not beside it
status: Done
assignee:
  - '@claude'
created_date: '2026-12-12 18:00'
updated_date: '2026-12-12 18:25'
labels:
  - watchlists
  - ux
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Opening an unread article, or pressing `m`, writes its read status on a worker thread and reloads the sidebar's unread counts 0.6 s later. The 0.6 s started when the write was dispatched. When the write took longer, on a slow disk or a busy machine, the counts were read before it landed, and nothing read them again. The sidebar went on showing the article as unread, or as read after `m`, until some other action reloaded it.

Found on 2026-12-12 by TASK-46080's load runs: `test_last_unread_item_keeps_contextual_feed_and_reader_pinned` waited a full 20 s for a count that never came.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After an article is opened or toggled with `m`, the sidebar's unread counts match the stored status however long the write took, shown by a test that fails on the current product
- [x] #2 A fast run of `j`/`k` still costs one count reload per pause, not one per keystroke
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a status write held past the debounce.
2. Start the debounced reload where every status write completes, and drop the two dispatch-time calls.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`_update_item_status`, which every single-item status write passes through, now starts the debounced reload once the write has landed. `_drain_item_status` starts it when the write is refused, because a refusal means the backend already holds another status than the row showed; without that, the first version lost a correction dev did make (found by the review). `_mark_item_read_on_open` and `action_toggle_read_selected` no longer start it themselves. The debounce is unchanged, so a burst of `j` still collapses into one reload. The star, mark-all-read and undo paths already reloaded after their writes.

`test_unread_counts_follow_a_status_write_slower_than_their_debounce[open|m]` holds the write for twice the debounce and waits for the reload that used to run early. On dev both cases time out with the old count.
`test_a_refused_read_mark_still_brings_the_unread_count_up_to_date` covers a refusal. `test_a_run_of_opened_items_costs_one_count_reload` opens three articles in a row and sees one reload, after the third write.
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Watchlists sidebar no longer keeps a wrong unread count when marking an article read or unread takes longer than 0.6 s: the counts are reloaded after the write instead of beside it.
<!-- SECTION:FINAL_SUMMARY:END -->
