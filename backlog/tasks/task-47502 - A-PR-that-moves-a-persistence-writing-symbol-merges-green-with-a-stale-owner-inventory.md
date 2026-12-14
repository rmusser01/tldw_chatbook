---
id: TASK-47502
title: A PR that moves a persistence-writing symbol merges green with a stale owner inventory
status: To Do
assignee: []
created_date: '2026-12-14 13:30'
labels:
  - ci
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Architecture/test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row` compares every persistence-writing symbol under `tldw_chatbook/` with its reviewed row in `backlog/docs/backup-recovery-owner-inventory.md`. A PR that adds, moves or removes such a symbol without updating the inventory fails it. In CI the test runs only in `derived-artifacts.yml`'s `architecture-guards` job, gated on `needs.preflight.outputs.full == 'true'`; `backup-recovery-qualification.yml`, which also names it, is `workflow_dispatch` only. Under the light tier (owner decision: dev PRs run sanity checks, full CI runs nightly and at release), `scripts/ci/tier_policy.select_changes` does not select it, so such a PR merges green and the next full run goes red, far from its cause.

Incident: TASK-47109's commit ac9f308edc moved `PersonasScreen._write_text_file`'s body to `UI/Persona_Modules/character_avatar_helpers.py`. The test then reported `added | UI/Persona_Modules/character_avatar_helpers.py | write_text_to_chosen_path | write_text | 1` and `gone | UI/Screens/personas_screen.py | PersonasScreen._write_text_file | write_text | 1`, and that PR's light selection held no target that would see it. A reviewer caught it by running the whole `Tests/Architecture` (TASK-47109 review r4). TASK-47501 is the sibling gap for the remote worker bundle check.

Suggested fix, inside the tiered-CI decision: have `select_changes` add the owner-inventory test as a light-job target when a changed `.py` file appears in `backlog/docs/backup-recovery-owner-inventory.md`, or contains a persistence writer the inventory scanner recognises.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A PR that moves a persistence-writing symbol without updating the owner inventory fails its light job
- [ ] #2 No new full-tier cost: PRs that touch no inventoried or persistence-writing file select nothing new
<!-- AC:END -->
