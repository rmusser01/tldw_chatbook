---
id: TASK-64893
title: Start again with a subscriptions database last used before 11 August 2026
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 04:00'
labels:
  - bug
  - db
  - watchlists
dependencies: []
priority: high
references:
  - tldw_chatbook/DB/Subscriptions_DB.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A user who opened Watchlists once in release 0.1.8.0 cannot start the app after an update. The app ends at start with "no such table: briefing_items". Every version from 0.1.8.1 to 0.2.3 has the failing step, and so has `dev`; it was seen with 0.2.3 and `dev`. The subscriptions database is opened while the app starts, so nothing else of the app can be used either. The file is left as it was.

The file has schema version 1. Tables were added in July 2026 and a column on 11 August without a new version number, so there are version 1 files with and without them. The step from version 1 to 2, added on 26 August, expects all of them. It fails for files last used before 30 July (missing tables) and from 30 July to 10 August (missing column `effective_date`).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A subscriptions database written by 0.1.8.0 opens, and the app starts with it
- [x] #2 The same holds for files written by the code of late July and early August 2026
- [x] #3 Sources, items, runs, briefings and site settings of these files are kept
- [x] #4 Files that already opened are upgraded as before, in one step that either completes or changes nothing
- [x] #5 A version 1 file that is not a subscriptions database is refused and left unchanged
- [x] #6 Two starts at the same moment do not leave a file that can never be opened again
- [x] #7 Tests in a file that the nightly runs fail when one of these points breaks
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write old files with the old code itself (8 July, 27 July, 30 July, 7 August, 29 August), with and without site settings.
2. Open them with `dev`, with 0.2.3 and in the running app, and note what a user sees.
3. Let the step from version 1 to 2 handle only the tables that a file has.
4. Add tests to a file that the nightly runs and see them fail without the repair.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`_migrate_from_v1_to_v2` now looks which of `briefing_items`, `local_watchlist_runs` and `briefings` the file has and upgrades only those. The start-up code that follows already creates whatever is missing. The date of a briefing's item is calculated with the expression of the generated column instead of being read from it.

`_initialize_schema` runs the steps 1 to 2 and 2 to 3 in one transaction and reads the version again once it holds the lock. The review asked for both:

- Without the shared transaction, a version 1 file of another store would now pass the first step, be stamped 2 and fail in the second. Before this change it was left alone.
- Two starts within about 10 ms could leave a file that no later start could open ("Inconsistent briefing clock schema"; on `dev` too: 2 of 400 with a full version 1 file). Now all open again, 400 of 400 of that kind and 400 of 400 from 0.1.8.0. One of the two starts can still end with an error, as before; the next start works.

Checked:

- The three cases for old files and the two for the transaction are in `Tests/Subscriptions/test_local_watchlists_service.py`. On `dev` four of the five fail; the fifth guards against the fault that the first version of this change had, and fails without the shared transaction.
- For two starts at the same moment, the test lets the second opener finish the whole upgrade between the first one's look at the version and its lock: the moment that broke the file, hit every time. The 400 pairs of real starts above were run by hand and are not in the suite.
- `Tests/DB/fixtures/subscriptions_0_1_8_0.sql` is a dump of a file that 0.1.8.0's own code wrote.
- For eleven files from five dates every row was compared before and after, also with a crash between the steps. The differences noted then were the version number and `url_provenance`, which the step from 2 to 3 sets on purpose.
- The step from 1 to 2 also changes rows on purpose, and that comparison did not list this apart. It copies the title, address, dates and source of each briefing's item into `briefing_items`. Of several unfinished checks of one source, or unfinished briefings of one watchlist, it marks all but the newest as failed. The file from 0.1.8.0 has two such checks: after the upgrade they are `failed` and `queued`.
- App start in a scratch profile with a file from 0.1.8.0: 0.2.3 and `dev` end with exit code 1; with the repair the app starts and Watchlists shows the source.

Not covered: the backup still refuses such an upgraded file (TASK-64894). Not run on Linux or Windows.
<!-- SECTION:NOTES:END -->
