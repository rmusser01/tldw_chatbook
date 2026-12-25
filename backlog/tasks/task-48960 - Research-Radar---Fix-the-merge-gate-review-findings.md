---
id: TASK-48960
title: Research Radar - Fix the merge-gate review findings
status: Done
created_date: 2026-12-23 17:50
labels:
- research-radar
- watchlists
priority: high
references:
- Docs/User_Guide/watchlists.md
- backlog/decisions/433-research-radar-source-ownership.md
assignee:
- '@claude'
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The review that gates PR 4323 found that a watch can pause itself in server mode, that one bad record can hold up a provider in every later window, that a busy watch falls further behind with the default settings, and that several report and form texts are wrong. CI also failed on a file picker that crashes when it is answered before it has finished opening. Several unrelated branches hit the same crash.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A check that the real runtime policy denies waits for the next interval, records no failure and never pauses the watch.
- [x] #2 A malformed Crossref or OpenAlex record of any shape can be skipped, and a skipped record does not hold up later windows. An unreadable arXiv journal DOI is ignored.
- [x] #3 Finding the stored item for a collected record does not read the whole history of the watch.
- [x] #4 A new watch keeps up with 40 papers a day per provider, Runs says what to change when pages keep remaining, and changing only the page size keeps the completed dates.
- [x] #5 A reopened report keeps a reviewed comparison that two watches share, and the app's withheld message is not labelled as model text.
- [x] #6 Trends give no direction when the previous period has fewer than three matches, and the stop after three malformed replies follows the order in which they finished.
- [x] #7 Control characters in provider titles, authors and abstracts are removed before they are shown or stored.
- [x] #8 A file picker dismissed while it opens does not end the app.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no, amends ADR-433 (skipped records and page size changes).

1. Confirm each finding in the code.
2. Fix it in the shared function and add a regression that fails on the old code.
3. Rebase onto dev and run the Radar, briefing, picker and repository checks.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Two local reviews replaced Qodo and CodeRabbit, one for analysis and screens and one for collection, storage and backup. Each fix below has a regression that fails on the old code, in `Tests/Subscriptions/test_radar_landing_review.py` or `Tests/UI/test_enhanced_file_dialog_mount.py`, apart from the untitled-paper fallback and the help entry.

- **Policy:** `authorize` turns the runtime policy's `PolicyDeniedError` into the `PermissionError` that a denied check already handles.
- **Malformed records:** the window after a skipped record starts with `skip_invalid`. Crossref and OpenAlex records are built one at a time, so any malformed one can be skipped. An unreadable arXiv journal DOI becomes no DOI.
- **Lookup:** `_EXISTING_ITEM` fixes the join order. Without statistics SQLite started from the watch and read its whole history for every record.
- **Page size:** new watches read 50 records per page. In a 25-day simulation at 40 papers a day, 10 per page ended ten days behind and 50 kept up. At 60 a day, 50 per page was one day behind. Changing only the page size restarts the pages and keeps the completed dates.
- **Reports and trends:** publication and reopening use the same comparisons. The withheld message has its own heading. A trend needs three matches in the previous period.
- **File picker:** the menus use `PruneSafeSelect`. That class moved from `Widgets` to `Utils`, because the picker library may not import from the widgets layer.

A third review covered these fixes. It found that changing only the page size cleared the record of a skipped entry, so Runs reported complete coverage and the entry held up the next three checks. A finished window now stays as it is, and an unfinished one restarts without losing its skip. The page size no longer counts as a new trend scope, separators such as a carriage return become a space, organization and author choices are cleaned like titles, and a withheld report without live sources gets the same re-check as other reports.

The startup import list gained four modules that opening the notes database already loaded on dev.

Not changed:

- Evidence saved by earlier builds of this branch can show one false revision if its text held control characters.
- While a skipped record stays in the overlap, any other malformed record is skipped at once too.
- **Backup size:** the restore check refuses about 22,000 papers. PR 4355 fixes that separately. With both changes, 30,000 papers passed.
- Deleting a watch gets slow as its history grows, as on dev.
- A long check holds the sequential scheduler during its pauses between pages.
- Identifier conflicts cannot be dismissed, and provider responses have no size limit.
- A report withheld because its evidence changed still uses up its papers.

Checked on 2026-12-23, rebased on dev `e476f17315`: the Radar, layer, size-limit and startup-import tests pass, as do the repository preflight checks, Ruff and mypy. The briefing and file picker tests passed before that rebase. The machine ran at load 120, so five Radar dialog tests needed longer waits, with their assertions unchanged. Two tests fail the same way on a clean copy of dev: `test_destination_action_buttons_explain_their_outcome[watchlists_collections]` and, in this local setup, `test_confirm_coalesces_recent_and_last_dir_into_one_write`.

Rebased again on 2026-12-25, on dev `7c141bbab4`. The Subscriptions migrations moved to dev's `Backup_Recovery/sqlite_adapters.py`, and the `scan` switch now passes through `_check_details`. Dev had made the same `PruneSafeSelect` move, so its version is used. A review of the rebased branch found three problems, all fixed with a regression that fails on the old code:

- **Emergency stop:** `/emergency-stop` did not hold paper analysis, so its paid calls went on once a minute. The queue now checks the stop before it claims a paper and again just before the charge, and the summary names it.
- **Backups:** listing a workspace's Library sources kept a database lease on a pool thread, which dev's backup admission waits for. It now uses `call_research_local`, as dev's workspace adapter does.
- **Closing the Library review:** closing it while it was working crashed the app, because Textual keeps `is_mounted` true after a screen is removed. The Radar dialogs now check `is_attached`.

Six Radar offloads gained rows in dev's store offload census. Five use the Subscriptions database, whose helper closes its own connection, and one ranks text in memory.

On this base, 28 `Tests/Subscriptions` tests and `test_successful_retry_refreshes_rows_and_drops_cta`, `test_confirm_coalesces_recent_and_last_dir_into_one_write` and `test_mounted_app_drives_console_approvals_receipts_and_navigation` also fail on a clean copy of dev.
<!-- SECTION:NOTES:END -->

## Renumbering provenance

This task held TASK-48426 until 2026-12-25, and its commits still name that id. The older "Read retained media without asking for the whole archive limit" (created 2026-12-23 16:58) keeps the number.
