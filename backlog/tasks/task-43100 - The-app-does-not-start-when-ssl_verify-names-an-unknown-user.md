---
id: TASK-43100
title: "The app does not start when ssl_verify names an unknown ~user"
status: Done
assignee:
- '@claude'
created_date: 2026-11-29 08:35
updated_date: '2026-11-29 08:41'
labels:
- follow-up
- architecture-review-2026-10-25
- bug
- network
priority: medium
references:
- tldw_chatbook/Utils/tls_trust.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`tls_verify_setting` (`Utils/tls_trust.py`) says it never raises. It expands the configured path outside its `try`, so `[network] ssl_verify = "~nosuchuser/ca.pem"` raises `RuntimeError`. The Console's provider gateway builds its HTTP client through it at startup, so the app does not start. A user cannot repair the value in Settings, because Settings needs the app to run. Found during TASK-41050's live check; it predates that task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 tls_verify_setting never raises for a string it cannot expand: it returns True (verification stays on) and logs the same kind of error as a missing file, shown red first
- [x] #2 The app starts with ssl_verify = "~nosuchuser/ca.pem" saved, checked live in a scratch profile, and shown not to start before the fix
- [x] #3 No other value's result changes (a table test over the values it already handles)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check on Python 3.12 which strings can still raise: `expanduser` and the `is_file` after the validator.
2. Tests first: the strings that raise (red), and a table over the values the function already handles, with each result pinned (green before and after).
3. Move `expanduser`, and `is_file` if it can raise, into the function's existing `try`, and catch `RuntimeError` beside `ValueError` and `OSError`. The result stays `True` with the existing error line; never `False` and never a path.
4. Live check in a scratch profile: not starting before the fix, starting after it.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`tls_verify_setting` now expands the path inside its existing `try`, which also catches `RuntimeError`. The result is `True` with the existing "path rejected (…); falling back to default certificate verification." error. No other function changed.

- **What raised.** An unknown `~user` and an over-long one (`RuntimeError`), and a NUL inside `~user` (`ValueError`).
- **`is_file` stays outside the guard.** On Python 3.12 no string makes it raise there: the validator has already called `exists()`, which does the same `stat` and turns `OSError` and `ValueError` into a rejection. The table test includes a symlink loop, a NUL, an over-long name and a lone surrogate. Only a file system that changes between the two calls could raise.
- **The startup route.** Console screen sync → `ConsoleRuntime.ensure_provider_gateway` → `ConsoleProviderGateway.__init__` → `build_httpx_async_client` → `httpx_verify` (seen in the live traceback).
- **Where the tests live.** `Tests/UI/test_settings_network_defaults.py`, a whole-file census entry. `Tests/Utils/test_tls_trust.py` is on no PR lane, and two of its nodes stop at RecoveryRequired locally.

**Evidence**
- Criterion 1: `test_client_setting_keeps_verification_on_for_an_unexpandable_path[no-such-user|nul-user|over-long-user]`, red with `RuntimeError`, `ValueError`, `RuntimeError`; green after.
- Criterion 2, live (vfa.sh, scratch HOME, `ssl_verify = "~nosuchuser/ca.pem"`): before, the app exited with that `RuntimeError` through the route above. After, it starts on the Console, logs the error line, and Settings ▸ Network shows "Choose a mode"; one pick of Verify plus **s** wrote `true`.
- Criterion 3: `test_client_setting_results_for_every_other_value` pins 35 values with the result, its type and the error line. Green before and after the fix.
- `Tests/Utils/test_tls_trust.py`: 38 passed (bootstrap profile).

Files: `tldw_chatbook/Utils/tls_trust.py`, `Tests/UI/test_settings_network_defaults.py`.
<!-- SECTION:NOTES:END -->
