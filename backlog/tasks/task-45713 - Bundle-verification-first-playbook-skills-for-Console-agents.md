---
id: TASK-45713
title: Bundle verification-first playbook skills for Console agents
status: To Do
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - console
  - agents
  - skills
  - verification
dependencies: []
references:
  - Docs/Architecture/tool-catalog.md
  - Docs/Architecture/console-file-authority.md
  - pyproject.toml
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Users operating Console agents on coding and research tasks often write ad-hoc instructions in `AGENTS.md` to stop agents from guessing, skipping reproduction, or declaring completion without proof. Bundling a small set of composable, verification-first playbook skills (inspired by `pstack` workflows) gives `tldw_chatbook` users disciplined, reusable agent routines out of the box while respecting the existing untrusted-skill and tool-authority boundaries.

Add reviewed bundled playbook skills under `tldw_chatbook/assets/skills/` covering reproduce-first debugging, evidence-backed verification before completion, and independent diff/escape-hatch auditing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Reviewed built-in playbook skills (reproduce-first bugfix, verify-with-evidence before completion, and independent diff/escape-hatch audit) are added under `tldw_chatbook/assets/skills/` and included cleanly in packaging metadata (`pyproject.toml` and wheel/manifest checks).
- [ ] #2 Each bundled skill follows existing skill metadata/schema conventions, discovers and loads through `LocalSkillsService` without error, and grants no extra tool or filesystem authority beyond active session permissions.
- [ ] #3 Skills explicitly require concrete observed evidence (command outputs, failing-then-passing reproductions, or diff checks) and avoid prose bloat or provider-specific lock-in.
- [ ] #4 Packaging and skill-discovery tests pass, confirming all bundled skills load cleanly in a fresh profile and wheel build.
<!-- AC:END -->
