---
id: TASK-47120
title: Decide whether a restored profile's data folder can ever change
status: To Do
assignee: []
created_date: '2026-12-14 07:00'
labels:
  - backup-recovery
  - config
  - needs-owner-decision
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47104 made the config owner refuse, before anything is written, any app write that would change a bound (restored) profile's data folder (`[general] users_name`, `data_dir` under `[paths]` or `[Paths]`). That refusal is the interim answer, and ADR-126's startup contract settles it: `backlog/docs/backup-recovery-startup.md` rules out a silent remap ("No config edit silently remaps storage") and leaves "explicit mapping refresh and existing-binding replacement" to "a later owner protocol".

What the contract leaves open is whether that later protocol should exist. Today a restored profile's folder can never change:
- bindings are never removed (`bind_profile` never overwrites an existing binding);
- an app write that changes the folder is refused (TASK-47104);
- an edit outside the app stops every start (TASK-47121);
- renaming through a Replace is refused too. A real CLI Replace with `--profile-name carol` was refused at review (`owner_relocation_unverified`) with the data mapped under the current user dir, and at publication (`replacement_destination_parent_required`) with the data mapped under a new `carol` folder.

This is an owner decision between two options.

**Option A: an explicit, user-confirmed rebind or move flow.** A recovery-owned action (Settings ▸ Backup & Restore or the recovery launcher) holds maintenance admission over the profile's namespaces. It enrols the new folder, or moves the data into it, and replaces the binding after the user confirms.
- For: users can rename themselves or move their data after a restore.
- Against: this is new recovery authority and needs an ADR-126 amendment. It must keep the restored generation's activation witness and the earlier Replace's later rollback verifiable, since both check the binding's namespaces (`activation.py` `replacement_data_identity`, `_rollback_installation_id`; `later_rollback.py` `_builtin_stage_names`). It must define move versus new-empty-folder semantics, and it must be qualified on macOS, Linux and Windows like the rest of ADR-126.

**Option B: the folder is fixed for the life of the restored profile.** Keep the refusal, and state in the copy and the User Guide that it is permanent. The supported alternatives are restoring as an isolated profile under the chosen name, or starting a separate profile with its own config file.
- For: no new authority code, and nothing to qualify.
- Against: a permanent restriction that users meet only when they try to rename; the refusal copy has to carry the explanation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The owner's choice (A or B) is recorded in an ADR-126 amendment or a new ADR, with its scope
- [ ] #2 If A: through an explicit, confirmed flow, a Replace-restored profile's data folder changes, and the next start, in a child process, succeeds on the new folder; the earlier Replace's activation identity and later rollback still verify; nothing is enrolled without confirmation; each test has a negative control
- [ ] #3 If B: the refusal copy and the User Guide say the folder is fixed for the life of the restored profile and name the supported alternative; a test pins the copy
<!-- AC:END -->
