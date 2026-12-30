---
id: TASK-64894
title: >-
  Let upgraded subscriptions databases from before 30 July 2026 pass the backup
  check
status: To Do
assignee: []
created_date: '2026-12-30 04:00'
labels:
  - bug
  - backup-recovery
  - watchlists
dependencies:
  - TASK-64893
priority: medium
references:
  - tldw_chatbook/Backup_Recovery/sqlite_validation.py
  - tldw_chatbook/DB/recovery_operations.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A subscriptions database that was created before 30 July 2026 opens since TASK-64893, but the check that every backup makes still answers `unsupported_schema`. By the code in `capture.py`, one refused database stops the whole backup; that was read, not tried.

The check compares the full text of every table with stored layouts. All columns are there, but the text of an upgraded file differs, measured with files that the old code wrote:

- `subscriptions`: `change_threshold` has the default 0.1, today 0.0.
- `url_snapshots`: `extraction_fingerprint` stands behind `created_at`, today before it, and a comment is missing.
- Files of 0.1.8.0: two triggers have a space at the end of the first line. Tables that its service created on demand (`local_watchlist_runs`, `local_watchlist_alert_rules`) may differ too; not measured.
- Files whose site settings were used before 27 July: `site_configs` and its index have other indentation. In 0.1.8.0 opening the old Subscriptions tab was enough. That tab also put the chat tables of that time (version 17) into the file, empty except for the default character, and nothing upgrades them there.

Chat databases of the same age are refused by the same kind of comparison, and they do not even open. Whatever is decided for them (further stored layouts, or rewriting the tables once) should be used here too, and before that such a user cannot make a backup in any case.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A backup of a profile with an upgraded 0.1.8.0 subscriptions database completes and can be restored with its sources and items
- [ ] #2 The same holds when that file also contains the old site settings and chat tables
- [ ] #3 A file with an unknown table, column or trigger is still refused and left unchanged
<!-- AC:END -->
