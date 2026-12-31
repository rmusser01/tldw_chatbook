---
id: TASK-71837
title: The Claude-subscription Send test fails at random
status: Done
assignee: []
created_date: '2026-12-30 21:30'
labels:
  - tests
  - console
  - flaky
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_console_send_refreshes_expiry_and_renews_stale_snapshot_without_edits` fails at random in CI on `assert not send.disabled`. It turned PR #4596 red with no fault in that PR. Pull requests should not be blocked by a test that depends on how fast the runner is.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With another Console sync running when the test asks for its own, the test fails before the change and passes after it
- [x] #2 Other tests in the file that assume the credential read has started or finished by a certain moment wait for it instead
- [x] #3 No application code changes, and a pressed Send does not rely on the button: it works out readiness again (checked by reading the code)
<!-- AC:END -->

## Implementation Plan

1. Reproduce on unchanged `dev`: force an overlapping sync, and separately delay the credential read before it starts and after it has read.
2. Replace each assumption about timing with a bounded wait for the state the test needs.
3. Repeat the forced runs, then the whole file and preflight.

## Implementation Notes

**Cause.** The test switched to the Claude subscription, asked for a Console sync, waited for Send to be enabled and paused 0.3 s. A sync that finds another one running is only queued (`_sync_native_console_chat_ui`), so Send could still be enabled for the previous provider and turn off while the credential was being read.

**Change (test file only).**
- `_wait_for_send_ready` waits until the credential poll has published this credential as ready and Send is enabled. The Send test then lets queued syncs finish, so that only the poll can show the expiry it checks.
- `chat_on` in the "reads the credential only while…" test also waits for queued syncs. Before, the last phase could check "reads nothing" while the subscription was still selected.
- `wait_for_reads` waits for the read to be published, not just counted. A `lapse()` in between left a fresh snapshot and no second read.
- `assert entered.is_set()` became a bounded wait: "Checking Claude" shows as soon as the reader thread starts.

**Evidence**, with temporary pytest plugins that are not committed and the test bodies run in-process, on dev `f56e9d40ee` (the whole file was run again after the rebase onto `002dc5783c`):

| Forced delay | Before | After |
| --- | --- | --- |
| Another sync running when the test asks for its own | Send test fails on the CI line | passes |
| Credential read starts 0.4 s late | "unblocks" test fails on `entered` | passes |
| Credential read publishes 0.4 s late | both "only while" cases see 1 read, not 2 | pass |
| The running sync takes 1 s (tried on the first version of this change) | one "only while" case reads 3 times, not 2 | passes |

Negative control: with another sync running and a poll that no longer notices expiry, the Send test still fails.

No application bug was found. Pressing Send does not rely on the button's state: the dispatch calls `_console_send_gate`, which works out readiness from the session's current settings.

**Modified:** `Tests/UI/test_console_subscription_readiness.py`.
