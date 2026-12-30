---
id: TASK-51187
title: >-
  Repair the Roleplay activation and Character navigation tests that fail on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 17:05'
labels:
  - tests
  - roleplay
  - console
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two UI test files fail on plain dev. CI runs every test file a pull request changes, so they turn unrelated pull requests red, and they hide whether opening a character chat from Roleplay still undoes itself correctly when it fails.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 It is settled whether the app's rollback or the tests are at fault, with evidence
- [x] #2 `Tests/UI/test_personas_workbench.py` passes whole in one plain pytest process
- [x] #3 `Tests/UI/test_character_navigation_screen_reuse.py` passes whole in one plain pytest process
- [x] #4 No assertion is removed or weakened, and product code is unchanged
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the failures on current origin/dev in a scratch profile.
2. Compare the test stand-ins with the code they replace, and fix one cause at a time.
3. Run both files whole without any helper plugin.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The app's rollback works; the tests were out of date. Only test files changed.

**Workbench file, stale stand-ins (6 cases).** Since 40dc6c053a (2026-12-07) the real open step returns a `ConsoleSavedSessionCleanup`, and the store removes a restored chat only for the holder of its owner token. The stand-ins still returned a bare session, so the rollback refused it and the chat stayed. Production never passes a bare session. Fixed in the two reported tests and in the four cases of `test_app_owner_cancellation_after_commit_waits_for_atomic_settlement`, which failed on dev for the same reason.

**Workbench file, a race.** `test_exact_deep_link_rejects_changed_snapshot_before_selection[stale]` checked before Retry had finished its reads on threads. It now waits for Retry to return, in all three cases. With each link check slowed by 0.3 s it failed before the change and passes after it. It also failed once alone and once in a whole-file run without the slowdown.

**Navigation file (7 cases).** Each test pointed `TLDW_CONFIG_PATH` at its own file after the config had been bound, so the guard refused with `raw_source_selection_changed`. `bootstrap_profile` cannot fix that, because the redirect happens inside the test, and the tests change `app.app_config`. They now use `private_profile_test`, as `test_console_navigation_decisions.py` does. Two failures appeared behind the guard:
- The repair test ended as soon as Roleplay was current, which quit the app while Roleplay was still opening. It now also asserts that Roleplay finished opening. The error itself is an app bug, recorded as TASK-51233 and not fixed here.
- The unavailable-route test looked up the Character search box while a redraw had removed it. Its wait loop now retries on that; the checks after the loop are unchanged.

**Verified** on 2026-12-26 on dev 183d6a5712, each file whole in one plain pytest process with a scratch profile: workbench 486 passed, navigation 7 passed.

Three files with the same in-test config redirect were not run or changed: `test_console_screen_reuse.py`, `test_library_screen_reuse.py` and `test_screen_reuse.py`.
<!-- SECTION:NOTES:END -->
