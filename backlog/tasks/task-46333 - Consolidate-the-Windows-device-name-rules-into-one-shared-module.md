---
id: TASK-46333
title: Consolidate the Windows device-name rules into one shared module
status: To Do
assignee: []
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
- [ ] #1 One stdlib-only implementation of the device-name rule exists, and every product caller imports it
- [ ] #2 One shared table test covers the rule, including the space-before-extension forms, COM0/LPT0, superscripts and `CONIN$`/`CONOUT$`
- [ ] #3 For each caller, the Implementation Notes say whether its behaviour is unchanged or deliberately strengthened
- [ ] #4 An architecture guard or grep test fails when a new private copy of the device-name list appears in `tldw_chatbook/`
<!-- AC:END -->
