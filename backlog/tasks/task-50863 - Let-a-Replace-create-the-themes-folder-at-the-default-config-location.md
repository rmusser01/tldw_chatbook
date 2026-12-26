---
id: TASK-50863
title: Let a Replace create the themes folder at the default config location
status: Done
assignee:
- '@claude'
created_date: 2026-12-26 21:30
updated_date: 2026-12-27 00:00
labels:
- backup
priority: high
dependencies:
- TASK-49867
references:
- tldw_chatbook/Backup_Recovery/replacement.py
- tldw_chatbook/Backup_Recovery/effective_roots.py
- Tests/Backup_Recovery/test_created_owner_rollback.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A user who saved a theme on one computer cannot restore that backup on another computer that has no saved theme. At the default config location (`~/.config/tldw_cli`) the Replace fails as a whole with `replacement_destination_parent_required`, and nothing is restored. The same happens with custom tokenizers.

The default config folder also holds the recovery records, so a restore may never take over that folder. That protection must stay.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 At the default config location, a Replace from a backup with a saved theme completes when the profile has no `themes` folder, and the theme is there afterwards
- [x] #2 The same holds for the custom tokenizers folder
- [x] #3 A later rollback removes the created folder again, and the app still starts
- [x] #4 The config folder and the recovery records in it are never enrolled as storage that a restore may write
- [x] #5 A missing folder that a restore did not register this way still stops admission, as an unmounted drive must
- [x] #6 `Docs/Backup-and-Recovery.md` describes the behaviour
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the refusal with real restores at the default location, for `themes` and `tokenizers`.
2. Let publication fence the one new folder itself, when its parent is the default config folder and it overlaps no recovery record and no registered root.
3. Record where that folder is created, so its removal by a later rollback is told apart from an unmounted drive.
4. Add the tokenizers folder to the created folders that a later rollback removes.
5. Test the whole round trip, the refusals that must stay, and the app's start after each step. Update the documentation.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A Replace at the default config location now creates the `themes` and `tokenizers` folders the profile lacks, and a later rollback removes them again.

**Cause.** A Replace fences a new file or folder through its parent folder. The default config folder holds the recovery records, so it may never be that fence, and the Replace was refused.

**Fix.** Publication registers only the one missing folder as a root of its own, before it exists (`_new_default_config_folder` in `replacement.py`, `Admission.register(..., absent_folder=True)`). It must be a direct child of the default config folder, must not exist, must be a folder the backup holds, and must overlap neither the recovery records nor any registered root. The config folder itself is still never registered.

**Later absence.** Registration records the inode of the parent folder (`folder:<inode>:<path>`). The TASK-42115 rule that tells a deleted file from an unmounted drive accepts that evidence, so the app starts after a later rollback removed the folder. A missing folder registered in any other way still stops admission.

**Leftovers.** A Replace that fails after registering leaves a root with no folder. It no longer blocks the profile's first Replace, nor a later one after the user made the folder.

**Tokenizers.** `tokenizers.custom` joined the created folders that a later rollback removes. All profiles use that one folder, so the review refuses when another profile exists.

**Evidence** (macOS, 2026-12-26, base 0d8904e605):
- Without the fix, real restores with `themes` and with `tokenizers` both end `failed` with `replacement_destination_parent_required`.
- With it, `test_a_default_location_replace_creates_a_config_folder` passes for `themes`, `tokenizers` and `left-behind`: Replace, app start, later rollback, app start. `themes` also undoes that rollback.
- A Replace that creates `themes` and is killed after publication recovers by finish and by rollback.
- Related Backup_Recovery files: 337 passed, 4 failed on time limits on a busy machine. The same 4 pass when run again on their own.
- Preflight, the Ruff gate and the module size check pass.

**Limits.**
- If another profile's Replace created `tokenizers`, the default profile's first Replace is still refused, as for any folder two profiles share.
- Single files beside the config at the default location were not changed or checked here.
- Seen in a probe, not in the app: once a profile at the default location is bound (a Replace does that) and has no `themes` folder, storage admission refuses its first theme file (`storage_scope_not_enrolled`). That is a separate problem, older than this change.
<!-- SECTION:NOTES:END -->
