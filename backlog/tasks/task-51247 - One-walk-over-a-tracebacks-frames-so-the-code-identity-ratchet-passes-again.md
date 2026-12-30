---
id: TASK-51247
title: One walk over a traceback's frames, so the code-identity ratchet passes again
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 16:40'
labels:
  - tests
  - architecture
  - diagnostics
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_package_identity_reads_do_not_rise` and `test_one_new_site_trips_the_pin` in `Tests/Architecture/test_code_identity_ratchet.py` fail on plain `dev`. The package has 27 `f_code` reads (limit 26) and 14 `f_globals` reads (limit 13). The light checks on pull requests to `dev` do not run this file, so the failure merged unseen; the architecture-review step of a full CI run stays red.

TASK-49707 (PR #4488, commit 88247a7bff) added the two reads. They name where an error was raised, for a log line, which ADR-356 rule 4 does not forbid. The package already had the same loop three times, so this was a fourth copy rather than a new need.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every test in `Tests/Architecture/test_code_identity_ratchet.py` passes, with no limit raised
- [x] #2 The log records that name where an error was raised keep the same fields and values
- [x] #3 `test_every_exception_type_token_in_the_package_is_reviewed`, red on `dev` since the same commit, passes
- [x] #4 `_exception_frames` can still be imported from `app_keep_alive`, because two open pull requests do so
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Move the existing `_exception_frames` helper from `app_keep_alive.py` to `Utils/persistent_diagnostics.py`, where every caller can import it.
2. Use it in `persist_failure`, `app_lifecycle._handle_exception`, `MCPTools` and the first-run wizard's error guard, and delete the copies.
3. Lower the two limits to the measured counts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`exception_frames` in `Utils/persistent_diagnostics.py` is now the one walk that turns a traceback into `(module, function, line)` frames. It is the old `app_keep_alive._exception_frames`, moved down because `Utils` cannot import from the app layer. `persist_failure`, `app_lifecycle._handle_exception`, the MCP character write error path and the first-run wizard's error guard use it, and the four copies are gone.

- Counts: `f_code` 27 to 24, `f_globals` 14 to 11. Both limits went down to match, with a dated note in the ratchet file.
- `MCPTools` calls the helper inside its existing `try`, so a fault in the diagnostics cannot hide the storage error from the caller.
- `_raise_site` in `app_keep_alive.py` keeps its own walk. It writes qualified names in one string, which is a different format.
- `app_keep_alive` keeps `_exception_frames` as an alias. PR #4540 merges with this change without a conflict, and its test file would otherwise fail at import. PR #3981 imports the same name and conflicts with this change in `first_run_step_guard.py`; keep the `exception_frames` side there. Remove the alias once both have landed.
- `persist_failure` gets its row in the `exception_type` census. The row is the same line PR #3981 adds.
- The log records keep their fields. The production diagnostic inventory did not change either, but it does not cover `persist_event` calls, so the module tests are the check on those fields.

Checked 2026-12-28: the ratchet file, the Ruff gate and preflight on `dev` fa318394fb, and the tests of each changed module there or on 7384c676e6, before a rebase that brought in only PR #4489 (three Console modules). In the running app, on a scratch profile, a navigation click made to fail wrote its raise site and Chatbook site to the log without the error's text, and the app stayed open. One test of a changed path fails the same way on plain `dev`: `test_an_app_level_handler_exception_still_reports_the_failure` in `Tests/ProductionApp/test_app_unhandled_exception_keepalive.py`. It gets the notice "Another copy of tldw is already using this profile"; its log-record assertions pass.
<!-- SECTION:NOTES:END -->
