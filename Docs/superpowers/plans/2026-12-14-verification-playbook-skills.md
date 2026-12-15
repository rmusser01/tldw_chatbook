# TASK-45713 Implementation Plan: Bundled Verification-First Playbook Skills

```text
ADR required: no
ADR path: N/A
Reason: Direct addition of three markdown-only built-in skills using the existing SHA-256-pinned built-in skill architecture (TASK-32954, Skills_Interop/builtin_skills.py, Packaging/check_manifest.py) with zero changes to storage schemas, trust rules, or permission boundaries.
```

> **Worktree:** `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-45713-verification-playbook-skills`
> **Branch:** `feat/task-45713-verification-playbook-skills` (branched from `feat/task-45705-lint-suppression-hardening`)
> **Python invocation rule:** Always invoke pytest/python from the worktree root with `PYTHONPATH=.` using `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest`.
> **Design spec:** `Docs/superpowers/specs/2026-12-14-verification-playbook-skills-design.md`

---

## Task 1: Author Playbook Skills, Pin SHA-256 Digests & Wire Packaging Manifests (ACs #1–#3)

**Files:**
- Create: `tldw_chatbook/assets/skills/reproduce-first-bugfix/SKILL.md`
- Create: `tldw_chatbook/assets/skills/verify-before-done/SKILL.md`
- Create: `tldw_chatbook/assets/skills/independent-diff-audit/SKILL.md`
- Modify: `tldw_chatbook/Skills_Interop/builtin_skills.py`
- Modify: `Packaging/check_manifest.py`
- Modify: `MANIFEST.in`

**Steps:**
1. Author the 3 LF-only, concise (< 90 lines each), provider-agnostic, evidence-first `SKILL.md` files under `tldw_chatbook/assets/skills/` following `character-creator/SKILL.md` frontmatter conventions (`name`, `description ≤ 120 chars`, `argument_hint ≤ 45 chars`, `user_invocable: true`, `disable_model_invocation: false`; narrowing-only read-only `allowed_tools` on `independent-diff-audit`, omitted on the other two).
2. Compute exact SHA-256 digests and pin all 3 in `tldw_chatbook/Skills_Interop/builtin_skills.py::BUILTIN_SKILL_DIGESTS`.
3. Register all 3 `tldw_chatbook/assets/skills/<name>/SKILL.md` paths in `Packaging/check_manifest.py::BUILTIN_SKILL_RESOURCE_PATHS`.
4. Add `recursive-include tldw_chatbook/assets/skills *.md` to `MANIFEST.in`.
5. Verify: `verify_builtin_skill(...) is None` for all 4 built-in skills, `git check-attr text` returns `text: unset` on all 3 new files, `ruff check` clean.

---

## Task 2: Packaging, Discovery, Authority & Hygiene Tests + Backlog Closeout (ACs #1–#4)

**Files:**
- Modify: `Tests/Skills/test_builtin_skills.py`
- Modify: `Tests/Packaging/test_builtin_skill_packaged.py`
- Create: `Tests/Skills/test_verification_playbook_skills.py`
- Modify: `backlog/tasks/task-45713 - Bundle-verification-first-playbook-skills-for-Console-agents.md`

**Steps:**
1. Update `Tests/Skills/test_builtin_skills.py::_package_copy` to scope `BUILTIN_SKILL_DIGESTS` to `{NAME: bs.BUILTIN_SKILL_DIGESTS[NAME]}` so `test_customize_refuses_a_modified_builtin(names=None)` stays isolated to `character-creator`.
2. Update `Tests/Packaging/test_builtin_skill_packaged.py` to parametrize over ALL `(name, rel)` entries in `BUILTIN_SKILL_DIGESTS` (verifying wheel acceptance, wheel & sdist requirement, `pyproject.toml` `package-data` match, `MANIFEST.in` coverage, and real setuptools package-data / wheel build verification).
3. Create `Tests/Skills/test_verification_playbook_skills.py` verifying:
   - Exact SHA-256 pin match, zero script files, LF line endings, `.gitattributes` `-text` attribute, valid frontmatter, compactness (`< 90` lines, `description ≤ 120` chars, `argument_hint ≤ 45` chars), zero provider/model lock-in, and explicit evidence mandates.
   - Fresh-profile `LocalSkillsService` discovery, listing (`source == "builtin"`), reading, execution (`rendered_prompt`), customize/user override, and `[skills] disabled_builtins` opt-out without calling `trust_service`.
   - Tool/filesystem authority safety: executing or loading the skills grants zero extra permissions, `independent-diff-audit`'s `allowed_tools` strictly narrows (`intersection_update`) and contains zero mutating tools, and every backticked tool name referenced in the 3 skills is a real registered tool name.
   - `capture_skill_context_maximum` includes all 3 cleanly with compact per-turn token footprint.
4. Run full verification matrix:
   - `Tests/Skills/test_verification_playbook_skills.py`
   - `Tests/Skills/test_builtin_skills.py`
   - `Tests/Packaging/test_builtin_skill_packaged.py`
   - `Tests/Chat/test_console_skill_capture_builtin.py`
   - `Tests/UI/test_library_skills_builtin_rows.py`
   - `Tests/Performance/test_app_import_weight.py -k module_count` (must stay ≤ 687/688)
   - `Tests/Architecture/test_layer_direction.py`, `Tests/lint/suppression_gate.py`, `scripts/check_backlog_task_files.py`, `ruff check`.
5. Close `backlog/tasks/task-45713 - Bundle-verification-first-playbook-skills-for-Console-agents.md` (`status: Done`, ACs `#1`–`#4` checked, link spec/plan and exact verification results).
