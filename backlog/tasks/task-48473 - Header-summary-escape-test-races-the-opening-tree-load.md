---
id: TASK-48473
title: Header summary escape test races the opening tree load
status: Done
created_date: 2026-12-24 16:20
assignee:
- '@claude'
labels:
- test
- watchlists
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_the_header_summary_escapes_an_untrusted_source_name` sometimes fails with an empty header summary: on PR #4372 (run 51502655775), whose change cannot affect it, and in the runs recorded in TASK-47796. Find the cause, and decide whether a click made while the Watchlists screen is opening can be lost.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The failure is reproduced by forcing the order, not by repeating the test.
- [x] #2 It is settled, with a forced run, whether a user's click made while the screen is opening can be lost.
- [x] #3 The test fails under the forced order before the change and passes under the same order after it.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Hold the first items load, then the first tree load, and post the scope in between.
2. Repeat with a source that existed before the screen opened, as a user would have.
3. Fix the screen if that click is lost, otherwise the test.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only fix: after adding its source, the test now reloads the tree (`await screen._load_tree_data().wait()`) before it moves the scope. The five other tests in the file that add sources after mount and then post a move to a watchlist or source already did this.

Cause: the test adds its source to the database after the screen has mounted, without telling the screen. The opening tree load reads on a thread. If it reads before the insert and lands after the scope was posted, `_reconcile_tree_navigation` finds a scope whose source is not in the snapshot, and goes back to All Sources. That snapshot has no sources, so the header shows its "No Watchlists sources yet" actions, which contain no summary line, and nothing loads again. Hence the empty string for the whole wait. The reload supersedes the older load, so its result is dropped.

Forced orders (2026-12-24, dev 45427609ce, macOS):

- First `wc_items` load held, scope posted: the scope commits. The two items loads meeting is not the cause.
- First tree read held, source added after it, scope posted, read released: the scope goes back to All and the summary stays empty. Same with the scope still pending or already committed when the read lands.
- Source added before the screen opened, scope posted while the opening tree read is held and an items load is running: the scope commits and stays. This posts the move directly; the rail has no such row to press yet.
- So a click made while the screen is opening is not lost, and the screen is unchanged. Until the opening load publishes, the rail has only its fixed entries (All, Unread and so on), which no snapshot can invalidate. Later, a row that came from a snapshot cannot be newer than a load that starts after it.
- Not covered, found by reading in review and not reproduced: sources under an expanded watchlist are read live. Outside opening, a source added elsewhere while a tree reload is running could be clicked and then reset to All by that reload.
- The real test, with the order forced from a pytest plugin kept outside the repo: fails before the change with CI's message (`assert '[bold red]Not Actually Bold[/bold red]' in ''`), passes after it.

The rail, tree, scope and header tests in the file pass (48 passed). After the rebase onto dev a594361877, the forced-order run of the fixed test and the same 48 tests pass again.

Changed: `Tests/Watchlists/test_watchlists_collections_screen.py`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
