---
id: TASK-47120
title: Decide whether a restored profile's data folder can ever change
status: To Do
assignee: []
created_date: '2026-12-14 07:00'
updated_date: '2026-12-14 07:35'
labels:
  - backup-recovery
  - config
  - owner-decision
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47104 made the config owner refuse, before anything is written, any app write that would change the data folder (`[general] users_name`, `data_dir` under `[paths]` or `[Paths]`) of a bound profile: one a backup Replace bound once past its checks, even one later aborted, or one an isolated restore created. That refusal is the interim answer, and ADR-126's startup contract settles it: `backlog/docs/backup-recovery-startup.md` rules out a silent remap ("No config edit silently remaps storage") and leaves "explicit mapping refresh and existing-binding replacement" to "a later owner protocol".

What the contract leaves open is whether that later protocol should exist. Today a restored profile's folder can never change:
- bindings are never removed (`bind_profile` never overwrites an existing binding);
- an app write that changes the folder is refused (TASK-47104);
- an edit outside the app stops every start (TASK-47121);
- renaming through a Replace is refused too. A real CLI Replace with `--profile-name carol` was refused at review (`owner_relocation_unverified`) with the data mapped under the current user dir, and at publication (`replacement_destination_parent_required`) with the data mapped under a new `carol` folder.

This is an owner decision between three options.

**Option A: an explicit, user-confirmed rebind or move flow.** A recovery-owned action (Settings ▸ Backup & Restore or the recovery launcher) holds maintenance admission over the profile's namespaces. It enrols the new folder, or moves the data into it, and replaces the binding after the user confirms.
- For: users can rename themselves or move their data after a restore.
- Against: this is new recovery authority and needs an ADR-126 amendment. It must keep the restored generation's activation witness and the earlier Replace's later rollback verifiable, since both check the binding's namespaces (`activation.py` `replacement_data_identity`, `_rollback_installation_id`; `later_rollback.py` `_builtin_stage_names`). It must define move versus new-empty-folder semantics, and it must be qualified on macOS, Linux and Windows like the rest of ADR-126.

**Option B: the folder is fixed for the life of the restored profile.** Keep the refusal, and state in the copy and the User Guide that it is permanent. A user who wants another name chooses it at restore time: an isolated restore lets them name the new profile, but that profile is bound too, so its folder is just as fixed afterwards. The other alternative is a separate profile with its own config file.
- For: no new authority code, and nothing to qualify.
- Against: a permanent restriction that users meet only when they try to rename; the refusal copy has to carry the explanation.

**Option C: retire the binding once the restore is accepted.** After the user accepts the restored generation, the profile becomes an ordinary, unbound one through an explicit action. For example, the action is offered once the recovery copies are deleted and every activation owner has been reviewed. A rename then works as on any profile (a new folder), and an edit outside the app no longer locks the profile out (TASK-47121).
- For: no permanent restriction, and no rebind protocol; it also removes TASK-47121's lockout for accepted restores.
- Against: this is not trivial.
  - It also needs an ADR-126 amendment: `bind_profile` never overwrites or removes a binding, and decision 8 keeps the later rollback available until the recovery copies are explicitly deleted.
  - The activation witness also supplies the installation identity. `config.py` sets `CLI_APP_CLIENT_ID = installation_client_id()`, which comes from `activation.replacement_installation_id()`; that constant has 29 references in 8 modules. Retiring the binding (and its activation pair) changes that identity back to the ordinary default, unless the retirement preserves it explicitly.
    - An identity reset trips the Open profile check: `Backup_Recovery/profile_open.py:120` compares `config.CLI_APP_CLIENT_ID != expected.installation_id`.
    - `Notes/recovery_review.py:85` calls `installation_client_id()` directly too.
  - A reset also changes the `client_id` stamped on new database rows (for example `app.py:2189` opens the media DB with `client_id=CLI_APP_CLIENT_ID`, and `app_service_wiring.py` does the same for other stores), so rows written before and after the retirement would carry different installation ids.
  - The registered namespaces and roots stay in the admission registry, so how an unbound process coexists with them needs defining.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The owner's choice (A, B or C) is recorded in an ADR-126 amendment or a new ADR, with its scope
- [ ] #2 If A: through an explicit, confirmed flow, a Replace-restored profile's data folder changes, and the next start, in a child process, succeeds on the new folder; the earlier Replace's activation identity and later rollback still verify; nothing is enrolled without confirmation; each test has a negative control
- [ ] #3 If B: the refusal copy and the User Guide say the folder is fixed for the life of the restored profile and name the supported alternative; a test pins the copy
- [ ] #4 If C: after the user accepts the restore (recovery copies deleted, activation owners reviewed), an explicit action retires the binding. The next start, in a child process, runs unbound; a `users_name` change then saves and starts on the new folder; the installation identity is the one the ADR chose (kept or reset), pinned by a test; and an edit outside the app no longer refuses a start. Each test has a negative control
<!-- AC:END -->
