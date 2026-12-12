---
id: TASK-46306
title: Hand-edited provider tables with a non-canonical name are read inconsistently
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - config
  - providers
  - provider-readiness
  - umbrella
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A user who hand-edits config.toml and spells a provider table in another case or form, such as `[api_settings.OpenAI]` or `[api_settings.MISTRAL]`, gets different answers from the readers of that table. On origin/dev 87e7233194:
- Console readiness (`config.provider_settings_for_key`, line 1570-1647) takes the first table whose normalized name matches.
- The legacy-key bridge (`_normalize_legacy_provider_api_key`, lookup at line 1827) and the exact-key chat handlers read `api_settings.<provider>` exactly.
- Settings' provider setup (`Chat/provider_setup_persistence._configured_section_key`, line 2505-2522) finds another spelling only if it is listed in `_ALIASES` (line 164-210).

The user can see a provider reported Ready that cannot spend, a key they wrote that is never used, or Settings showing the provider unconfigured.

TASK-2523's PR #4125 (open) makes the bridge read the table readiness reads. It does not change the handlers, Settings or the template merge. The subtasks describe dev's code and say where #4125 changes it. This is a hand-edit-only path today (the shipped template and Settings write canonical names).

Source: local review of PR #4125 (TASK-2523), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every subtask is Done, or closed with the owner's recorded decision
<!-- AC:END -->
