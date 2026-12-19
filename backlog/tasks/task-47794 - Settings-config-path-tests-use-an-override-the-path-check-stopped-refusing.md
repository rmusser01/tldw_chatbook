---
id: TASK-47794
title: Settings config-path tests use an override the path check stopped refusing
status: Done
created_date: 2026-12-19 00:02
assignee:
- '@claude'
labels:
- test
- settings
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two Settings tests have failed on dev since 2026-11-06. Both set TLDW_CONFIG_PATH to a name containing "$(" and expect it to be refused, but TASK-38227 made the path check accept shell characters because they are legal in a file name. A third test uses the same name and passes for any override, so it proves nothing. The tests should use an override the check still refuses, and each should fail when the override is valid.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The storage check and config-path tests use an override the path check refuses, and pass on dev.
- [x] #2 The advanced-config save test fails when the override is valid (negative control) and passes when it is refused.
- [x] #3 No test in the file creates a file outside its temporary or private profile.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The two tests used `unsafe$(touch bad).toml` as their invalid override. Since TASK-38227 (94b6cf0713, 2026-11-06) `validate_path_simple` accepts shell characters, which are legal in a file name. Both tests have failed on dev since then; TASK-38732 and TASK-47104 noted them but filed nothing.

- Every override goes through `profile_paths.lexical_path` (`abspath` plus `expanduser`), so `../..` and a leading `~` are gone before the check runs. A `~/` left inside the path is still refused by the pattern scan, before any filesystem access. The storage check and config-path tests now use `unsafe~/config.toml`. Each failed on dev, which serves as their negative control.
- `test_settings_advanced_config_save_reports_invalid_env_override` passed for ANY override: outside a private profile, even an existing valid config file fails to read, so save is always blocked. It is now `@private_profile_test` with the refused override. Negative control: with the override removed, the profile's own config saves ("Saved; backup created.") and the test fails (`assert not True`).
- No test can create a file at the refused path: `validate_path_simple` raises on the pattern scan before `Path()`, `exists()` or `resolve()`, and the advanced-config adapter validates before `read_cli_config_snapshot`. After the whole-file run the worktree had no new file, untracked or otherwise.
- Verified 2026-12-19 (UTC) on dev d0ba78b6bb (macOS, through the scratch wrapper): the 3 tests pass. The whole file gave 458 passed, 2 failed; the 2 failures are the TASK-47795 red, fixed in the same PR. No file was created in the worktree.
- Changed: `Tests/UI/test_settings_configuration_hub.py`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
