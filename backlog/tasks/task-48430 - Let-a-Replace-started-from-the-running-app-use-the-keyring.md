---
id: TASK-48430
title: Let a Replace started from the running app use the keyring
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 19:30
updated_date: 2026-12-24 19:55
labels:
- backup
- recovery
- credentials
- bug
priority: high
references:
- tldw_chatbook/Backup_Recovery/recovery_restart.py
- tldw_chatbook/Backup_Recovery/isolated_restore.py
- backlog/decisions/126-complete-local-backup-and-recovery.md
- Docs/Backup-and-Recovery.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace existing stored data, started from the running app, can never restore an encrypted backup that contains a saved server password. The app restarts into recovery mode, and that restart always forces the null keyring, so the restore stops with a generic message. For the same reason Personal Context stays locked after such a Replace on a machine with a working keyring, and the safety copy keeps none of the current passwords. The same restore from the command line works. The owner decided on 2026-12-23 to let recovery mode use the user's keyring: Replace writes restored passwords only into new entries, the safety copy may keep the current ones, and isolated profiles still get no keyring. ADR required: yes, an amendment to ADR-126, written before the code. It answers the question filed as TASK-34100.16.1.10 on the branch of PR 4078.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An encrypted backup with a server password can be restored with Replace through the app's own restart into recovery mode: the password is in a new keyring entry and the old entry is unchanged
- [x] #2 The same Replace leaves Personal Context readable when the keyring works
- [x] #3 The safety copy of that Replace keeps the current server password, with no omission to acknowledge for it
- [x] #4 An isolated profile has no keyring, also when it is opened from recovery mode, and recovery mode started from an isolated profile has none either
- [x] #5 The restart still passes on no provider API key
- [x] #6 On a machine without a usable keyring, the refusal says so and says what to do
- [x] #7 The backup guide and ADR-126 describe the new behaviour
- [x] #8 The same Replace restores a calendar (CalDAV) password into a new keyring entry, leaves the current entry unchanged, and keeps the current password in the safety copy
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Amend ADR-126 with the owner's decision
2. Write a test that goes through the real restart with a stand-in keyring, and see it fail on dev for the reported reason
3. Give the recovery restart its own environment: no forced null keyring, plus the variables that select the user's keyring; leave the isolated and portable environments as they are
4. Give `credential_store_unavailable` its own message
5. Update the tests that pin the old environment, and the backup guide
6. Run the recovery, credential and keyring-isolation tests, preflight and the Ruff gate
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Approach.** The recovery restart no longer uses the environment of an isolated profile. `isolated_restore._recovery_launch_environment()` starts from the same allowlist, names no keyring of its own, and passes on what selects the user's: the backend, `KEYRING_PROPERTY_*`, the macOS keychain path, the folder of keyring's settings file, and the D-Bus session and desktop. `recovery_restart.restart()` is its only caller. Isolated profiles and the portable relocation host keep `_launch_environment()`, which still names the null keyring.

**Decisions.**
- The selectors are passed on, instead of only dropping the null pin. An isolated or portable profile's own process names the null keyring, so recovery mode started from it stays without one; dropping the pin would have opened the user's keyring there.
- `TLDW_CONFIG_PATH` is passed on only when it names the default configuration. The app stores a server password under the configuration path once that variable is set, so without it a restored password would get a name the app does not read. For any other path the reviewed target already says so.
- `credential_store_unavailable` has its own message. A later rollback raises the same error but offers neither a separate profile nor a choice of groups, so it gets its own text, which `rollback_credential_store_unavailable` now has too.

**Tests.** `test_recovery_restart_keyring.py` goes through the real `restart()` with a stand-in keyring that both processes find by its name (`secretservice_standin.py`); no store is patched. On dev's code `server` fails in staging, `personal_context` with `personal_context_key_install_unavailable`, and `isolated` because the new function does not exist: it guards behaviour that was already right. The two tests that pinned the null keyring for the restart now check that it is passed on. The stand-in is the only keyring used; the real macOS keychain, Windows Credential Manager and a real D-Bus keyring were not tested.

**Calendar passwords (added 2026-12-24).** PR 4338 has merged and fixed the other reason why a Replace with a calendar (CalDAV) password stopped, so the restart test now has a `calendar` scenario. It changes the password after the backup as the app does, so the entry that the backup names is gone. It fails in staging without this task's change (`credential_store_unavailable`) and without PR 4338's (`backup_operation_failed`), and passes with both.

**Not included.** PR 4078 shows a message that says recovery mode has no keychain; that text needs a change there.
<!-- SECTION:NOTES:END -->
