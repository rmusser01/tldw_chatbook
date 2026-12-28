---
id: TASK-46332
title: The Windows private-file layer accepts device names with a space before the extension, such as CON .txt
status: Done
assignee:
  - '@claude'
created_date: '2026-12-12 13:49'
labels:
  - security
  - windows
  - backup-recovery
  - bug
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Utils/windows_files._component` (line 150-173 on origin/dev 87e7233194) is the one name check behind the Windows file facade `platform_files.os` (`WindowsOS`). Backup and Recovery, private paths, file durability, config and other modules use that facade (92 modules import `platform_files`). Its device-name rule takes `name.split(".", 1)[0].upper()` (line 164) without stripping spaces before the dot. So `CON .txt`, `aux .md`, `NUL .json`, `COM1 .x`, `CONIN$ .txt` and `LPT³ .x` all pass, as does `CON  .txt`. The rest of the rule holds: `CONIN$`, `CONOUT$` and the superscript ports are already refused, and so are names with `:` or a trailing dot or space.

Checked by name only, 2026-12-12, Windows 10 19045 (no device was opened):
- `_component` accepted all six forms above.
- `GetFullPathNameW` maps each of them to a `\\.\` device (`\\.\CON`, `\\.\aux`, `\\.\NUL`, `\\.\COM1`, `\\.\CONIN$`).
- It does **not** map `COM0` or `LPT0` here. The chatbook rule refuses those anyway, so refusing them is for consistency rather than a mapping this build applies.

What a device-named component does in this layer, from reading the code:
- Components are opened one at a time with `NtCreateFile` relative to a pinned parent handle (line 641), which does not apply Win32's device mapping. A name like `CON .txt` therefore becomes an ordinary NTFS file or folder. Anything that later reaches it by full path through a Win32 API (Python's `open`, Explorer, another tool) gets the device instead, so it cannot be read, copied or deleted normally. Preventing that is the reason the layer refuses reserved names.
- Paths reach `_component` through:
  - `_parent`: the leaf only, with `dir_fd` (line 1135-1140); otherwise the whole path (line 1141-1151);
  - `_split_local` (line 771-776);
  - the pin's `open` (line 1216-1227);
  - `stat_many_for_admission` (line 1443-1465).
- In the full-path forms, `ntpath.abspath` runs first. It maps a device-named last component to `\\.\CON`, so the drive check refuses it, with the misleading code `local_absolute_drive_path_required`. A device-named folder in the middle of a path, and any leaf given with `dir_fd` or through the pin's `open`, reaches `NtCreateFile`.

PR #4162 adds the chatbook rule this should match (`Chatbooks/archive_paths.is_windows_device_name`): strip trailing dots and spaces, take the part before the first `.` or `:`, strip trailing spaces again, and compare case-insensitively.

Source: PR #4162 security review, pass 2, 2026-12-12; re-checked against dev by name only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `_component` refuses every name the chatbook rule refuses. The rule: strip trailing dots and spaces, take the part before the first `.` or `:`, strip trailing spaces again, and match case-insensitively against CON, PRN, AUX, NUL, CONIN$, CONOUT$, COM0-9, LPT0-9 and COM¹²³/LPT¹²³
- [x] #2 A table test covers the space-before-extension forms (`CON .txt`, `aux .md`, `NUL .json`, `COM1 .x`, `CONIN$ .txt`), COM0/LPT0, and ordinary names that must still pass
- [x] #3 No caller of the layer can create or open a device-named component, whether as a leaf or as a folder in the middle of a path
- [x] #4 The table test fails on dev and passes with the fix
<!-- AC:END -->

## Implementation Plan

1. Give the package one device-name rule (with TASK-46333) and call it from `_component`.
2. Test the rule by table, and each native entry point with a layer that fails on any open.
3. Prove the tests fail on dev.

## Implementation Notes

`Utils/windows_files._component` now asks `Utils/path_validation.is_windows_device_name`, the rule the chatbook code already used. It drops the spaces before the first `.` or `:`, so `CON .txt` is refused as `reserved_windows_component`.

- **Coverage of the layer (AC #3).** Every path reaches `_component` before a native open: `_parent` (with and without `dir_fd`, which covers open, mkdir, rename, link, unlink and rmdir), `_split_local`, the admission pin's `open` and `stat_many_for_admission`. The facade passes names it does not define (`remove`, `makedirs`, `truncate`) to the standard `os`, unchecked; no module calls those through it today. Tests drive each entry point with a native layer that fails on any open, for a leaf and for a folder in the middle of a path.
- **Left as is.** A full path that ends in a device name is still refused earlier, with `local_absolute_drive_path_required`, because `ntpath.abspath` has already turned it into `\\.\CON`.
- **Side effect on existing files.** The layer can no longer open or remove a file named like `CON .txt`, `COM0.txt` or `LPT0`, whoever created it. One such file also makes Backup report its whole folder as `unavailable` without naming the file, which blocks a complete backup until the file is renamed. Both already held for `CON.txt`. Windows 10 treats `COM0` and `LPT0` as ordinary names, so another program can create one. TASK-56171 covers the backup report.
- **Checked against Windows.** For 192 name forms, `GetFullPathNameW` (Windows 10 19045) mapped none to a device that the rule accepts. No device was opened.

Files: `tldw_chatbook/Utils/windows_files.py`, `tldw_chatbook/Utils/path_validation.py`, `Tests/Utils/test_windows_device_names.py`, `Tests/Utils/test_windows_component_memo.py`.
