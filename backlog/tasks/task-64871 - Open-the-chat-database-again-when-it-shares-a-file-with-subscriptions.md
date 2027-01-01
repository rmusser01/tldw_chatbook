---
id: TASK-64871
title: Open the chat database again when it shares a file with subscriptions
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 03:00'
labels:
  - bug
  - db
  - watchlists
dependencies: []
priority: high
references:
  - tldw_chatbook/DB/chachanotes_history.py
  - backlog/decisions/401-converge-native-sync-schema-histories.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A profile may keep chats and subscriptions in one file; ADR-401 names that as a supported case. On `dev` the first start of such a profile works and every later start refuses the chat database ("unsupported installed catalog"). The app still opens, but the chat list is empty and the history says "History is unavailable.", so the chats look lost. They are not: the file is left as it was.

The fault came to `dev` with PR 4537 on 2026-12-29 at 18:01 UTC. No test that a pull request runs opens a shared file twice, so nothing stopped it. The last nightly run had started seven hours earlier. No release contains the fault.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A file that holds chats and subscriptions opens on every later start with its chats, at each supported older chat version and at the current one
- [x] #2 A file with anything unknown in it, or with a subscriptions version that does not match its tables, is still refused
- [x] #3 A file that holds chats and only the site settings table still opens (TASK-51953)
- [x] #4 A test that every pull request runs fails when a shared file cannot be opened again
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the fault on the current `dev`, and that no open pull request repairs it.
2. Find a test file that pull requests really run, add the test there and see it fail.
3. Give the shortened list only to the comparison that needs it.
4. Run the tests around it on the old and the new code, and start the app on one shared file with both.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The two comparisons with a shared file get the full list of tables again. Only the comparison with a plain chat database leaves out the site settings table, as TASK-51953 meant it.

**Cause.** `installed_history` opens a file only when its tables match a stored layout exactly. `SiteConfigManager` puts its one table next to the chat tables, so TASK-51953 (3293b180ed) left that table out of the comparison with a plain chat database. Commit c5b677df5e then handed the shortened list to `subscriptions_chachanotes_history` and `subscriptions_history_versions` too. All 112 stored shared layouts, and all 948 Subscriptions layouts, contain the table, so a list without it matches none of them.

**The removed test.** c5b677df5e also added `test_installed_history_strips_site_configs_on_subscriptions_fallback`. It replaced the comparisons with stand-ins and checked that they get the shortened list, which is the fault itself. It fails on the repaired code. `test_native_shared_history_requires_matching_watchlist_stamp` checks the same place with real layouts.

**The new test** is in `Tests/test_smoke.py`. `scripts/ci/tier_policy.py` runs that file for every pull request, also for one that changes only `chachanotes_history.py`, and the nightly runs it too. The nightly already had 14 cases that see this fault, in the v77, v78 and v79 migration files, but a nightly speaks up only after the merge.

**Results** (macOS, `dev` f5181ba7aa, 2026-12-30):

| Tests | `dev` | With the change |
|---|---|---|
| `Tests/test_smoke.py` with the new test | 1 failed (the new one), 16 passed | 17 passed |
| `Tests/Backup_Recovery/test_chachanotes_history_restore.py` | 2 failed, 24 passed | 26 passed |
| `Tests/DB/test_chachanotes_history_convergence.py` | 24 passed | 23 passed (one test removed) |
| `Tests/Subscriptions/test_site_config_manager.py` (TASK-51953) | 5 passed | 5 passed |
| The two site setup tests of TASK-51953 | 2 passed | 2 passed |
| `Tests/DB/test_chachanotes_v78_…` and `…_v79_…` (nightly) | 10 failed, 20 passed | 30 passed |
| `Tests/DB/test_chachanotes_v77_…` (nightly) | 4 failed, 46 passed | 50 passed |

- Older versions: files with chat versions 89 to 101 (eleven histories) and subscriptions tables. `dev` refuses all eleven and leaves each file unchanged. With the change all open, reach version 101 and keep their note.
- Still refused with the change: an unknown table, an extra trigger or index on the site table, a missing site index or table, a wrong subscriptions version.
- The real app, with both paths set to one file in a scratch profile. The first start works. On a later start `dev` shows "History is unavailable." The changed code lists the saved chat of the same file.
- Preflight and `Tests/lint/ruff_gate.py` pass; the mypy gate was left to CI, because mypy is not installed here. Not run on Linux or Windows.

**Wider than reported.** `SiteConfigManager` opens the chat schema on `subscriptions.db`, so on `dev` it is refused in default profiles too, at its first use. Nothing in the app uses it today. This change repairs that as well.

**Seen, not changed here.**
- `Tests/Subscriptions/test_site_config_manager.py` protects the shortened list. No pull request check names it, so it runs only in a pull request that changes it or a module it samples. The nightly run that is on (`regression-nightly.yml`) does not name it either; `nightly-deep.yml` would run every test, but the owner switched it off on 2026-09-27 (`branch-protection-baseline.md`).
- The plain comparison leaves out objects by name only. A view called `site_configs` in a chat file is accepted, before and after this change.
- A `subscriptions.db` last opened before 2026-07-30 cannot be opened by today's code: the step from version 1 to 2 expects the table `briefing_items`, which came that day. Its site settings table also has other spacing, which the exact comparisons refuse, and so does the backup's check of the file.

**Files.** `tldw_chatbook/DB/chachanotes_history.py`, `Tests/test_smoke.py`, `Tests/DB/test_chachanotes_history_convergence.py`.
<!-- SECTION:NOTES:END -->
