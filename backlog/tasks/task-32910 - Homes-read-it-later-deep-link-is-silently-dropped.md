---
id: TASK-32910
title: Home's read-it-later deep link is silently dropped
status: Done
assignee: []
created_date: '2026-09-22 01:40'
updated_date: '2026-12-15 04:51'
labels:
  - tier2-review
  - review-dead
dependencies: []
parent_task_id: TASK-32899
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while deleting dead code (TASK-32899), and **pre-existing** — not caused by those deletions.

Home's `review_read_later` suggestion emits a navigation context intended to land the user directly on their
saved-reading queue (`UI/Screens/home_screen.py:126`):

```python
return {MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW: MEDIA_BROWSE_SUBVIEW_READ_IT_LATER}
```

The **only** consumer of `MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW` was `MediaScreen.apply_navigation_context`. That
route does not resolve to `MediaScreen` — verified by *running* `resolve_screen_route()` over all 52 route
targets, none of which reaches it — it resolves to `LibraryScreen`, which reads `LIBRARY_NAV_CONTEXT_MODE`
keys instead and ignores this one.

So the user clicks the suggestion, navigates, and lands on the generic Library view rather than their
read-it-later queue. No error, no log line. Repo-wide, the key now appears in exactly three places: its
definition (`Constants.py:87`), its import, and its emission — **zero readers**.

This is a small UX defect with an outsized lesson: the deep link broke when the screen behind the route was
shadowed, and nothing caught it because a producer with no consumer is not a type error, not a test failure,
and not something any existing guard looks for.

## Fix

Translate the intent to whatever `LibraryScreen` actually reads, so the suggestion lands where it says it
will. Then either delete `MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW` or give it a reader — do not leave a constant
that only gets written.

Worth considering as part of TASK-32906's remit: a check for navigation-context keys that are emitted and
never read is narrow, mechanically decidable, and would have caught this.

Source: tier-2 code review 2026-09-21, found while implementing TASK-32899.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The read-it-later suggestion lands the user on the read-it-later view
- [x] #2 A test asserts the landing view, not merely that navigation occurred
- [x] #3 `MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW` either has a reader or is deleted
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Delivered as Task 3 of TASK-34000.36 (polish-4b, owner ruling 2026-12-13 that folds this task in), on branch fix/task-34000-polish-4b, rebased onto dev 042fd3b149 (2026-12-15). Plan: Docs/superpowers/plans/2026-12-13-task-34000-polish-4b-skills-collections.md, Task 3; the full record (fix rounds, rulings, live evidence) is in TASK-34000.36's Implementation Notes.

- **AC#1, the suggestion lands on the read-it-later view.** Home's emission is unchanged. Library now reads the context it really receives, the merged `{mode: "media", browse_subview: "read-it-later"}` (`app_navigation` lays the `media` alias default under Home's key and applies it before `switch_screen`). `_apply_navigation_context_state` (`UI/Library_Modules/library_unavailable_navigation.py`) sets `_pending_library_read_later_review`, which `LibraryScreen` consumes on mount and after source admission, so a mounted, a not-yet-mounted and a reused (suspended) Library all open Library ▸ Media with the Read later items as a review set in the Reader ("Reviewing: Read later — 1 of N"), the same set Media ▸ Sets ▸ "Review read-later (N)" opens. The door resumes the one rolling Read later set after catching it up with the store, stands down if the user moves on first, and the Media list beside it loads its page.
- **AC#2, tests assert the landing view.** `Tests/UI/test_library_read_later_findable.py`: `test_home_read_it_later_link_lands_on_the_read_later_set[mounted|before-mount|reused-suspended]` (real merged context, real `MediaDatabase` and review-set store; asserts the Media row, the Reader's item and the review banner), the failure notice, Home's count agreeing with the opened set (trashed items excluded), and the stand-down pins. Home's own pin, `test_home_read_it_later_primary_lands_on_queue_subview`, is unchanged.
- **AC#3, `MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW` has a reader** (planner ruling R1, controller-confirmed 2026-12-13): the Library reader above. The stale MediaScreen comment in `Constants.py` is corrected.
- **Live (2026-12-15):** Home "Read-it-later: 1 item" after two saves and one trash; the link lands as above on the reused Library (120x36) and from a fresh launch that opens Home first (160x45). Captures: Docs/QA/notes-library-ux-review-2026-10-02/fixes/task-34000.36/ (07-09, 19-20).
- Not done here: the producer-without-consumer check for navigation-context keys suggested above (TASK-32906's remit), listed as a TASK-34000.36 follow-up.
<!-- SECTION:NOTES:END -->
