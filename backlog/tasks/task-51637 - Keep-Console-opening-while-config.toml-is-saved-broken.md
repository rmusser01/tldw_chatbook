---
id: TASK-51637
title: Keep Console opening while config.toml is saved broken
status: Done
assignee:
- '@claude'
created_date: 2026-12-27 15:49
updated_date: 2026-12-27 17:13
labels:
- console
- config
- bug
priority: high
references:
- tldw_chatbook/config.py
- tldw_chatbook/Backup_Recovery/profile_paths.py
- Tests/App/test_console_after_a_broken_config_save.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When another program saves config.toml broken while the app runs (an editor's autosave half-way through an edit), the Console no longer opens, unless it was open before in that run. It shows "This screen failed to load. TOMLDecodeError: Expected ']' at the end of a table declaration", then a Console worker raises the same error and the app ends by itself.

TASK-34700 had promised the opposite: a save that does not parse keeps the running settings, and the Console opens. Before the Console opens its agent run store, it checks that no selected database belongs to an incompatible preview build. Since PR 3345 that check parses config.toml from disk again, although the running app has its settings and the paths of its open databases. The test for the promise fails since then, and no PR or nightly job names it, so nobody noticed.

Seen on dev 183d6a5712 on 2026-12-26 in the running app, and again on dev e78891a8fa on 2026-12-27.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With the app running, the Console opens after an outside save of config.toml that does not parse or that the running app refuses, and no Console worker ends the app (a forced re-read of the broken file, which empties the running settings, stays with TASK-34700.2)
- [x] #2 The same holds when the workspace database could not be opened at start-up
- [x] #3 A start with a broken config.toml behaves as before
- [x] #4 The check still refuses incompatible databases at start-up, when the workspace services are wired and when the Console opens
- [x] #5 A pull request that changes the files this failure came through runs the test, or the reason why not is recorded here
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce it on current dev in the running app and list every reader of config.toml while the Console opens.
2. Let the check take its paths from the running settings, which survive a broken outside save, instead of parsing the file.
3. Compare dev and the fix: the Console with a broken and with a refused save, with and without a workspace database; a start with a broken file; incompatible databases on all three routes.
4. Add the missing cases to the tests, and let the light CI job run the app test for the files involved.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`config.preflight_selected_console_stores` now takes the paths from the running settings (`load_cli_config_and_ensure_existence`) instead of parsing config.toml. The running settings survive a broken or refused outside save (TASK-34700), and the database path functions use the same ones, so the check looks at the files the app opens. One call changed, and `config.py` stays at 9,632 lines, its limit.

Not chosen: "read the file only when a path is missing". Console passes no workspace path when that database did not open at start-up, so it would still have failed there.

Compared on dev e78891a8fa and with the change, in scratch profiles, on 2026-12-27:

- Real app, file cut inside a table header, first visit to Console: dev shows the error and ends by itself. With the change Console opens, and the app still ran after more than 2.5 minutes with the file broken.
- Console also opens without a workspace database and with `users_name = 3`. dev fails on both, on the second with `invalid_profile_name`.
- A Console that was open before in the same run never failed: the check runs until it has passed once.
- A start with a broken file shows the same recovery screen and leaves the same files.
- Incompatible databases are still refused at start-up, at the wiring and when Console opens. With the file broken, the check now refuses them with its own message instead of the parse error. One gap closed: when the file named another workspace path and that database was not open, dev checked the other path and let an incompatible database through.

Tests on this Mac: the app test (3 cases), the broken-save file (56), the store check (38) and the CI selection, size and store contracts (612) pass. Without the repair the app test fails when a table header is cut, with and without a workspace database, and so do the refusal test and the two broken-save cases named in CI.

CI: PRs that change `config.py` now run the app test, the refusal test and two of the broken-save cases, and so does the nightly run. PRs that change only `Chat/console_runtime.py`, `Backup_Recovery/profile_paths.py`, `app.py` or `app_service_wiring.py` do not. The strict read sat in `config.py`, and the first matching key wins, so a key for `console_runtime.py` would have to repeat the `Chat/` list and stay in step with it. The four files had 12 merges without `config.py` in the two weeks before; the nightly run covers those.

Left as it was:

- A forced re-read of a broken file still empties the running settings, and Console then fails as before (TASK-34700.2, where Speech Lab and the Speech settings are now listed too).
- While the file is broken, a send opens "Review hooks" with "Hook configuration or permission state unavailable; retry.", which does not name the file.

Files: `tldw_chatbook/config.py`, `scripts/ci/tier_policy.py`, `Tests/App/test_console_after_a_broken_config_save.py`, `Tests/test_config_external_edit_in_place.py`, `Tests/Backup_Recovery/test_mobile_preview_lineage.py`, `Tests/CI/test_tiered_ci.py`, `Docs/Architecture/backup-recovery.md`, `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:NOTES:END -->
