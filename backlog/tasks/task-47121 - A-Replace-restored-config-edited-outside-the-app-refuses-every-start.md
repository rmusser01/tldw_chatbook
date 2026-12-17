---
id: TASK-47121
title: A Replace-restored config edited outside the app refuses every start
status: To Do
assignee: []
created_date: '2026-12-14 07:00'
labels:
  - backup-recovery
  - config
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
This is the lockout TASK-47104 fixed for the app's own config writers, reached instead by editing the file by hand.

After **Replace selected stored data**, the profile's config is bound with a fingerprint: the SHA-256 of the file's bytes (`bootstrap._fingerprint`). If anything outside the app changes those bytes (a text editor, a copied file, even a comment), then:
- `bootstrap._binding` returns None for the selector, because the fingerprint no longer matches (`bootstrap.py`:520-524);
- `config.py` runs `installation_client_id()` at import (line 261), which reaches `activation.replacement_data_identity`. A restored generation's activation witness is present, so it requires a current binding and raises `RecoveryRequired('replacement_identity_unverified')` (`activation.py`:654-667);
- so every start refuses. No unbind or re-fingerprint path exists; only putting back the file's exact previous bytes recovers.

Evidence (TASK-47104 probe, 2026-12-14, real CLI Replace from the native package at the default data root, child processes with an isolated HOME, XDG dirs and `TLDW_CONFIG_PATH`):
- after the Replace, a fresh `import tldw_chatbook.config` started on the restored user dir;
- after `users_name` was changed from `default_user` to `bob` by writing the file directly, the next import refused with `replacement_identity_unverified`;
- after the exact original bytes were written back, the next import started again.

By code reading the same holds for any byte change, a comment included, since the fingerprint covers the whole file. A restored isolated profile edited this way no longer opens from **Restored profiles**: `test_config_binding_writes.py`'s `external_preimage` case asserts that `_launch_descriptor` refuses.

TASK-47104 added a warning to the User Guide (First Run Setup ▸ Restore a backup ▸ known problems). That is mitigation, not a fix.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A child-process test, after a real Replace or with the same activation witness and committed journal, edits the restored config outside the app and pins today's refusal as the fix's negative control
- [ ] #2 The user has a way back that does not need the exact previous bytes (for example an explicit, confirmed re-fingerprint of the current file through the recovery launcher, with the checks ADR-126 requires), or the owner records that there is none
- [ ] #3 The start refusal says what happened and what to do, not only the reason code
<!-- AC:END -->
