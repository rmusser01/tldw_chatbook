---
id: TASK-45713
title: Bundle verification-first playbook skills for Console agents
status: Done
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
- [x] #1 Reviewed built-in playbook skills (reproduce-first bugfix, verify-with-evidence before completion, and independent diff/escape-hatch audit) are added under `tldw_chatbook/assets/skills/` and included cleanly in packaging metadata (`pyproject.toml` and wheel/manifest checks).
- [x] #2 Each bundled skill follows existing skill metadata/schema conventions, discovers and loads through `LocalSkillsService` without error, and grants no extra tool or filesystem authority beyond active session permissions.
- [x] #3 Skills explicitly require concrete observed evidence (command outputs, failing-then-passing reproductions, or diff checks) and avoid prose bloat or provider-specific lock-in.
- [x] #4 Packaging and skill-discovery tests pass, confirming all bundled skills load cleanly in a fresh profile and wheel build.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- **Design spec:** `Docs/superpowers/specs/2026-12-14-verification-playbook-skills-design.md`
- **Implementation plan:** `Docs/superpowers/plans/2026-12-14-verification-playbook-skills.md`
- **ADR required:** `no` (`ADR path: N/A`) — reuses the existing SHA-256-pinned built-in skill architecture (`TASK-32954`, `tldw_chatbook/Skills_Interop/builtin_skills.py`, `Packaging/check_manifest.py::BUILTIN_SKILL_RESOURCE_PATHS`) with zero schema, trust-rule, or permission-boundary changes.
- **Deliverables:**
  - Bundled three LF-only, concise (61–65 lines each), vendor-neutral, evidence-first `SKILL.md` playbooks under `tldw_chatbook/assets/skills/`: `reproduce-first-bugfix`, `verify-before-done`, and `independent-diff-audit` (with `{{args}}` propagation + blank-fallback guidance and narrowing-only read-only `allowed_tools` on `independent-diff-audit`).
  - Pinned SHA-256 digests in `tldw_chatbook/Skills_Interop/builtin_skills.py::BUILTIN_SKILL_DIGESTS`, registered all three paths in `Packaging/check_manifest.py::BUILTIN_SKILL_RESOURCE_PATHS`, and added `recursive-include tldw_chatbook/assets/skills *.md` to `MANIFEST.in`.
  - Updated `Tests/Skills/test_builtin_skills.py` (scoped `BUILTIN_SKILL_DIGESTS` in `_package_copy`; updated disabled-builtin blanket-seed assertion for multi-builtin registry).
  - Updated `Tests/Packaging/test_builtin_skill_packaged.py` to derive all bundled skill paths dynamically from `BUILTIN_SKILL_DIGESTS` and verify lockstep with `check_manifest.BUILTIN_SKILL_RESOURCE_PATHS`, wheel/sdist requirements, `pyproject.toml`, `MANIFEST.in`, offline setuptools `build_py` wheel package-data selection, and offline setuptools `manifest_maker` sdist selection.
  - Added `Tests/Skills/test_verification_playbook_skills.py` covering SHA-256 pinning, zero scripts, LF/`.gitattributes`, frontmatter schema & token budget, `{{args}}` presence & substitution (non-empty and blank), vendor neutrality, explicit evidence mandates, `LocalSkillsService` fresh-profile lifecycle & customize/override/`disabled_builtins`, real `_BridgeSkillRunner.run` end-to-end `args` propagation & `allowed_tools` narrowing, registered tool specs (`@pytest.mark.bootstrap_profile`), workspace/permission-store invariance, and `capture_skill_context_maximum` compactness.
- **Verification:**
  - `Tests/Skills/test_verification_playbook_skills.py`: 19 passed.
  - `Tests/Packaging/test_builtin_skill_packaged.py`: 21 passed.
  - `Tests/Skills/test_builtin_skills.py -k "not test_app_wires_loader_to_in_memory_config"`: 26 passed, 1 skipped (the excluded test has a pre-existing unrelated failure on base branch `feat/task-45705-lint-suppression-hardening`: `AttributeError: 'types.SimpleNamespace' object has no attribute '_build_plugin_service'` in `tldw_chatbook/app_skill_wiring.py:1096`).
  - `Tests/Chat/test_console_skill_capture_builtin.py`: 2 passed.
  - `Tests/UI/test_library_skills_builtin_rows.py`: 17 passed.
  - `Tests/Performance/test_app_import_weight.py -k module_count`: 1 passed (`687 / 688` boot modules, 0 boot regression).
  - `Tests/Architecture/test_layer_direction.py`: 5 passed.
  - Combined targeted pytest run: `91 passed, 1 skipped` (0 failed).
  - `ruff check` on all 5 touched/added Python files: All checks passed.
  - `Tests/lint/suppression_gate.py`: SUPPRESSION RATCHET OK (3615 suppressions across 931 pairs; cap 3619).
  - `scripts/check_backlog_task_files.py`: All 6697 task files in `backlog/tasks` readable.
<!-- SECTION:NOTES:END -->
