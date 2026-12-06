---
id: TASK-32503
title: >-
  Library Notes: a saved note's row keeps its stale age until the next refetch
status: Done
assignee: []
created_date: '2026-09-11 10:30'
updated_date: '2026-12-02T08:21:34Z'
labels:
  - library
  - notes
  - rider
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Saving an in-canvas note edit and pressing Back updates that row's TITLE in
the folder tree but not its AGE: the row still reads the age it had before
the edit until the authoritative refetch lands.

Reproduction (dev ff2dc03145 + the task-32201 fixture repair, which is what
first let this assertion run):
`Tests/UI/test_library_shell.py::test_library_shell_note_save_then_back_refreshes_list_title_and_age`
->

    assert ['Reading list (edited)', '9w'] == ['Reading list (edited)', 'now']

The title half is right, so the in-place patch runs. `_patch_library_note_
list_from_session` passes `modified_at=baseline.modified_at` into both
`patch_note_records_after_save` and `patch_notes_tree_branches_title`, so the
stamp it patches WITH is the session baseline's -- which the save path does
not advance, since the local save reply carries no new modified time. The
row therefore re-renders with the seeded stamp and the age label is
unchanged.

Left unfixed by task-32185 deliberately: the row label (and the projection
age that feeds it) is owned by the Library ▸ Notes list/tree work stream,
and a wave-3 group was editing that code in parallel.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Saving an in-canvas edit and returning to the list shows that note's age as just-saved, without waiting for the refetch (`test_library_shell_note_save_then_back_refreshes_list_title_and_age` passes)
- [x] #2 The stamp the row shows comes from the save that actually happened (the client's own save time or a modified time the save path returns), not from a baseline the save leaves untouched
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: existing [ADR-293](../decisions/293-portable-database-note-session-coordinator.md) and [ADR-086](../decisions/086-library-adaptive-reader-shell.md)
Reason: The existing versioned save acknowledgement supplies the timestamp. This work verifies how the Notes tree displays it before the next read.

1. Hold the existing snapshot refresh in `test_library_shell_note_save_then_back_refreshes_list_title_and_age`. Verify the cached browse row after a rename and the matched row after a body-only edit under an active filter.
2. Fix whichever cached projection still renders an old timestamp. Preserve the existing query and rename rules and use the timestamp from the successful save.
3. Restore the regression to the dev push shard and run the affected Notes session, tree and save-to-list tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**2026-11-12 (round-13 closeout).** Still red at the round-13 stack top 8b633d0101 (run.sh, `-n 4`, load ~13): `['Reading lis...ited)', '18w'] == ['Reading lis...ited)', 'now']`. TASK-39152 classified it as a product defect (the title is patched; the age and the tree branch are not, for 2.4 s or more after Back). The node is deselected from the `library-shell-dev` push job; its line in `scripts/library_shell_push_deselect.txt` names this task, and leaves when this lands. TASK-32185 AC#3 names the same node.

**2026-11-30 follow-up.** On dev `702260c9c3`, holding the Back snapshot refetch confirmed that the ordinary browse row already uses the saved timestamp. A body-only save left the older timestamp in the active filter window. The save patch now updates the timestamp on that note's cached filter placements in place within the existing query order. The existing rename behavior still clears a filter whose results include the renamed note.

The real local save reply omits `last_modified`. The mounted filtered case exercises that fallback, and the browse case exercises an explicit save timestamp. With the original projection restored, the filtered row displayed `21w` while refetch was held. The fixed projection displayed `now` before the same release. Both cases are back in the existing Library shell push shards. ADR-293 and ADR-086 apply.

**PR #3849 verification.** The saved-age regression checks browse and filtered rows against the save receipt while the next fetch is held. The mounted cases passed, and the original regression is included in the existing dev push selection.

The independently reviewed source commit `601c2d14bd` passed CI preflight, dev smoke and affected contracts, all 17 UI shards, the required aggregate, both lint gates, and Perf Guard on their first automatic attempts. [Required CI](https://github.com/rmusser01/tldw_chatbook/actions/runs/46832743235/job/143315810390) · [Lint](https://github.com/rmusser01/tldw_chatbook/actions/runs/46832743010) · [Perf Guard](https://github.com/rmusser01/tldw_chatbook/actions/runs/46832743045)
<!-- SECTION:NOTES:END -->
