---
id: TASK-51871
title: Name config.toml when Console refuses a message because the file is broken
status: Done
assignee:
  - '@claude'
created_date: '2026-12-27 18:17'
updated_date: '2026-12-27 18:17'
labels:
  - console
  - hooks
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When another program saves config.toml broken while the app runs, for example cut off inside a table header, Console keeps running on its settings but refuses to send. That is intended: every send checks the saved hooks first, and hooks fail closed.

The "Review hooks" window then says only "Hook configuration or permission state unavailable; retry." It names no file, so the user cannot know what to repair, and a retry without a repair cannot help.

Seen in the running app on dev e78891a8fa on 2026-12-27.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 While config.toml does not parse, the "Review hooks" window names the file, says what is wrong and where, and says to repair and save it
- [x] #2 After "Retry refresh" with the file still broken, the window names the file with the error it has now
- [x] #3 After the file is repaired, "Retry refresh" closes the window and the kept message can be sent
- [x] #4 The send stays refused while the file is broken, and the text for every other cause is unchanged
- [x] #5 Text the parser quotes from the file cannot act as markup where the reason is shown
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce it in the running app: open Console, break the file, send, "Retry refresh" before and after a repair.
2. In `HookPermissions.snapshot()`, build the reason from the caught parse error, not from `config.get_config_load_failure()`: the strict hook read does not record a failure, so for up to a second after the save there is none to use.
3. Let `HookPermissions.recover()` return that state while the file still does not parse, so a retry shows the current error.
4. Tests for the owner and for the Console window, then the same steps in the running app.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A send that is refused because `config.toml` is broken now names the file, what is wrong and where, and what to do. The refusal itself is unchanged.

- `HookPermissions.snapshot()` builds the reason from the caught `TOMLDecodeError` or `UnicodeDecodeError`. There, only reading `config.toml` can raise these: the store read and its lock turn their own errors into a state. `config.get_config_load_failure()` was not used, because the strict hook read records nothing in it, so for up to a second after the save it is empty.
- `HookPermissions.recover()` ("Retry refresh") used to raise while the file was still broken, so the window kept the first error. It now returns `snapshot()`, which reads the file again.
- A file cut inside a character uses the words `config.py` already has for it ("not UTF-8 text at byte N: ..."), which show no byte of the file.
- The reason is escaped once, where it is built. Keep that: the toasts for Resend, Retry and Continue show it with markup on. The window and Settings show it with `markup=False`, so a table name that contains `[` has a backslash before it there.
- Every other cause (an unreadable file, a value of the wrong type, a file that moved) keeps the old sentence and still raises from `recover()`.

Checked in the running app with a scratch profile, 2026-12-27. On dev d8a2a5b27f plus this change: a cut table header, a half repair, a file cut inside a character, then the repair. On dev e78891a8fa plus this change: `["[/]"]` twice, from Resend and Settings > Hooks too; and once with PR #4538 applied and the file broken before the first Console visit. As before this change, the first Enter after a repair ends in "Chat or settings changed while preparing Send. Your draft was kept; send again.", and the second Enter sends.

The window test is in `Tests/UI/test_console_initial_hook_review.py`, not in `test_console_hooks_review.py`. No PR lane lists either file, but the light job runs a changed test file whole, and four tests of the second file fail on dev without this change: they await a refused Send in a worker and expect it to return, but it raises "Send cancelled; draft kept."

Files: `tldw_chatbook/Agents/hook_permissions.py`, `Tests/Agents/test_hook_permissions.py`, `Tests/UI/test_console_initial_hook_review.py`, `Docs/User_Guide/console.md`, `Docs/User_Guide/console/agent-runs-and-tools.md`.
<!-- SECTION:NOTES:END -->
