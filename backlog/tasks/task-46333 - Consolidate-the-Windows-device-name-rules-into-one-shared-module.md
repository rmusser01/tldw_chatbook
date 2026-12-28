---
id: TASK-46333
title: Consolidate the Windows device-name rules into one shared module
status: Done
assignee:
  - '@claude'
created_date: '2026-12-12 13:49'
labels:
  - security
  - windows
  - tech-debt
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The rule "does Windows open a device for this file name?" exists in many private copies, and they disagree. Some miss `CONIN$`/`CONOUT$`, the superscript ports, COM0/LPT0, or names with a space before the extension (TASK-46332). A fix to one copy leaves the others wrong.

Copies on origin/dev 87e7233194 (found with `git grep -i -E "\bprn\b|CONIN|LPT[0-9]"`):
- `Utils/windows_files._component`, line 164-168 (TASK-46332);
- `Persona_Visual/assets.py:44-46` and `Persona_Visual/importer.py:77-79`;
- `Plugins/package_files.py:32`, a regex with no COM0/LPT0, superscripts or `CONIN$`;
- `Actor_Packs/contracts.py:42`, `Canvas/models.py:46`, `Model_Artifacts/service.py:59` and `TTS/audio_cpp_guided_config.py:42`;
- weaker checks in `Utils/path_validation.validate_filename` (line 420-441) and `Tools/remote_worker_bundle.py:388`;
- outside the package: `Packaging/check_manifest.py:146` and `scripts/check_backlog_task_ids.py:51`. These scripts may need to stay standalone; decide per script.

Copies in open PRs:
- PR #4162 adds `Chatbooks/archive_paths.is_windows_device_name`, with the full rule. Its docstring says it is to be consolidated with PR #4160's equivalent rule once both land.
- PR #4160 (head 315948b228) adds `Chatbooks/bundle_names.py`, with `is_windows_device_name` (line 60) and its `WINDOWS_DEVICE_STEMS` table, plus `bounded_item_id` (line 33). Its rule and #4162's were shown equivalent on 368,420 and 2,027,044 generated strings.
- PR #4116 adds `_WINDOWS_DEVICE_STEMS` to the chatbook creator.

This waits for PRs #4160 and #4162 to land, so that their rules can be folded in rather than copied again.

Source: PR #4162 security review, pass 2, 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One stdlib-only implementation of the device-name rule exists, and every product caller imports it
- [x] #2 One shared table test covers the rule, including the space-before-extension forms, COM0/LPT0, superscripts and `CONIN$`/`CONOUT$`
- [x] #3 For each caller, the Implementation Notes say whether its behaviour is unchanged or deliberately strengthened
- [x] #4 An architecture guard or grep test fails when a new private copy of the device-name list appears in `tldw_chatbook/`
<!-- AC:END -->

## Implementation Plan

1. Put the rule where every caller can import it, including the remote worker bundle.
2. Replace each private copy; record what changes per caller.
3. Merge the two chatbook table tests into one shared table; add an architecture guard.

## Implementation Notes

The rule is `is_windows_device_name` in `Utils/path_validation.py`. A new module was not used: `path_validation` is already stdlib-only, already ships in the remote worker bundle, and `scripts/check_backlog_task_files.py` loads it by file path without the package, where an import of a second module would fail.

| Caller | Behaviour |
|---|---|
| `Chatbooks/archive_paths`, `bundle_names`, `chatbook_importer`, `chatbook_creator` | Unchanged; their copies already had the full rule |
| `Utils/windows_files._component` | Strengthened: space before the extension, COM0/LPT0 (TASK-46332) |
| `Utils/path_validation.validate_filename` and its copy in the generated `Tools/remote_worker_bundle.py` | Strengthened: spaces, a `:` suffix, COM0/LPT0, superscripts, `CONIN$`/`CONOUT$` |
| `Persona_Visual/assets`, `Persona_Visual/importer`, `Plugins/package_files`, `Canvas/models` | Strengthened: spaces before the extension, COM0/LPT0, `CONIN$`/`CONOUT$`, superscripts (the persona importer already refused non-ASCII) |
| `Actor_Packs/contracts`, `Model_Artifacts/descriptors`, `TTS/audio_cpp_guided_config` | Strengthened by COM0/LPT0 only; their character sets exclude the other forms |
| `Chat/attachment_metadata.portable_name` | Strengthened as `Canvas/models`. Also a sync check: see below |
| `Sync_Interop/research_studio_files` | Strengthened: COM0/LPT0, superscripts, `CONIN$`/`CONOUT$` (it already dropped the spaces). Also a sync check |

`attachment_metadata`, `research_studio_files` and `Model_Artifacts/descriptors` had copies this task did not list.

- **Sync.** The two sync checks also run on names a peer sends. A peer with the older rule can send a file named, for example, `COM0.png` or `CON .png`; this client now holds it, as it already did for `CON.png`.
- **Scripts left alone.** `Packaging/check_manifest.py` and `scripts/check_backlog_task_ids.py` run without the package, and the second has tests that accept `LPT0.md` on purpose.
- **Guard.** `Tests/Architecture/test_windows_device_name_single_copy.py` fails when a string literal in `tldw_chatbook/` outside the owner names `PRN`, which every copy did.

- **Architecture tests.** `Utils/windows_files` now loads `path_validation` on Windows, so that module joined the reviewed cold-import list of the recovery bootstrap (it imports only the standard library). The generated worker bundle grew by 19 lines and its size row by the same.

Files also changed: `Tests/Chatbooks/test_chatbook_archive_extraction_anchors.py` and `test_chatbook_item_id_containment.py` (their tables moved into `Tests/Utils/test_windows_device_names.py`).
