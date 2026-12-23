---
id: TASK-48430
title: Let a Replace started from the running app use the keyring
status: In Progress
assignee:
- '@claude'
created_date: 2026-12-23 19:30
updated_date: 2026-12-23 19:30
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
- [ ] #1 An encrypted backup with a server password can be restored with Replace through the app's own restart into recovery mode: the password is in a new keyring entry and the old entry is unchanged
- [ ] #2 The same Replace leaves Personal Context readable when the keyring works
- [ ] #3 The safety copy of that Replace keeps the current server password, with no omission to acknowledge for it
- [ ] #4 An isolated profile has no keyring, also when it is opened from recovery mode, and recovery mode started from an isolated profile has none either
- [ ] #5 The restart still passes on no provider API key
- [ ] #6 On a machine without a usable keyring, the refusal says so and says what to do
- [ ] #7 The backup guide and ADR-126 describe the new behaviour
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
