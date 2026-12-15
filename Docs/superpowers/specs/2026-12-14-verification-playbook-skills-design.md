# Design Spec: Bundled Verification-First Playbook Skills (TASK-45713)

- **Task:** `backlog/tasks/task-45713 - Bundle-verification-first-playbook-skills-for-Console-agents.md`
- **ADR required:** `no` (`ADR path: N/A`) — uses the existing read-only, SHA-256-pinned built-in skill architecture (`TASK-32954`, `tldw_chatbook/Skills_Interop/builtin_skills.py`, `Packaging/check_manifest.py::BUILTIN_SKILL_RESOURCE_PATHS`) without modifying storage schemas, trust rules, or permission/tool boundaries.
- **Status:** Approved

## 1. Goals & Non-Goals

### Goals
- Ship three crisp, reviewed, verification-first built-in playbook skills under `tldw_chatbook/assets/skills/`:
  1. `reproduce-first-bugfix` — reproduce-first debugging & root-cause bugfixing.
  2. `verify-before-done` — fresh post-edit evidence verification before completion claims.
  3. `independent-diff-audit` — strictly read-only diff, caller-context, and escape-hatch audit.
- Pin exact SHA-256 digests in `tldw_chatbook/Skills_Interop/builtin_skills.py::BUILTIN_SKILL_DIGESTS` so integrity checks run on every load without touching `SkillTrustService`.
- Ensure packaging lockstep across `pyproject.toml` (`"assets/skills/*/*.md"`), `MANIFEST.in` (`recursive-include tldw_chatbook/assets/skills *.md`), `Packaging/check_manifest.py` (`BUILTIN_SKILL_RESOURCE_PATHS`), and `.gitattributes` (`tldw_chatbook/assets/skills/** -text`).
- Keep per-turn Console prompt-context token overhead minimal (`description ≤ 120` chars, `argument_hint ≤ 45` chars) and zero extra tool or filesystem authority granted.

### Non-Goals
- No executable scripts inside bundled skill directories (`verify_builtin_skill` forbids all script extensions).
- No provider/model lock-in or vendor-specific prompt syntax.
- No changes to `LocalSkillsService` trust semantics, Console permission floors, or boot-path import count (`687 / 688`).

## 2. Skill Contracts

| Skill | `description` (≤120 chars) | `argument_hint` (≤45 chars) | `allowed_tools` | Core Evidence Mandate |
|---|---|---|---|---|
| `reproduce-first-bugfix` | Reproduce a bug with observed failure output before editing, isolate root cause, and prove the fix green. | `[bug report or failing command]` | `None` (session tools) | Observed red repro before edits; targeted regression test; fresh green run output; no silent exception/lint suppressions. |
| `verify-before-done` | Verify finished work with fresh post-edit commands, diff hygiene checks, and observed output before claiming done. | `[scope or files changed]` | `None` (session tools) | Fresh post-edit test/lint/diff commands with exact exit codes & counts; explicit disclosure of unrun/blocked checks; respects session & one-way-door permissions. |
| `independent-diff-audit` | Audit a diff read-only for escape hatches, suppressed checks, boundary bugs, and missing test evidence. | `[diff range or file paths]` | `["fs_read", "fs_list", "fs_glob", "fs_grep", "git_status", "git_diff", "git_log", "git_blame", "git_branches"]` (narrowing-only!) | Read-only inspection of diff + surrounding callers/tests; ranked Critical/Important/Minor findings with `file:line` citations; zero file mutations. |

Every `SKILL.md` file:
- Uses LF line endings only (verified via `.gitattributes` `text: unset`),
- Carries valid YAML frontmatter (`name`, `description`, `argument_hint`, `user_invocable: true`, `disable_model_invocation: false`),
- Stays concise (`< 90` lines / `< 4.5 KB`),
- Mentions only real registered Chatbook tool names when referencing tools in backticks,
- Contains zero scripts, zero provider/model names, and zero instructions claiming elevated permissions.

## 3. Packaging & Testing Contract
- `tldw_chatbook/Skills_Interop/builtin_skills.py`: add SHA-256 entries for `reproduce-first-bugfix`, `verify-before-done`, and `independent-diff-audit` in `BUILTIN_SKILL_DIGESTS`.
- `Packaging/check_manifest.py`: add all 3 `SKILL.md` paths to `BUILTIN_SKILL_RESOURCE_PATHS`.
- `MANIFEST.in`: add `recursive-include tldw_chatbook/assets/skills *.md`.
- `Tests/Skills/test_builtin_skills.py`: scope `BUILTIN_SKILL_DIGESTS` in `_package_copy` to `{NAME: bs.BUILTIN_SKILL_DIGESTS[NAME]}` so the multi-builtin `seed_builtin_skills(names=None)` tamper test stays isolated to `character-creator`.
- `Tests/Packaging/test_builtin_skill_packaged.py`: parametrize over ALL `BUILTIN_SKILL_DIGESTS` entries to prove wheel acceptance, wheel/sdist requirement, `pyproject.toml` `package-data` selection, and `MANIFEST.in` inclusion (plus a real setuptools `sdist`/`build_py` file-selection test!).
- `Tests/Skills/test_verification_playbook_skills.py`: verify SHA-256 pinning, zero scripts, LF line endings & `.gitattributes`, frontmatter limits & narrowing-only `allowed_tools` semantics (`agent_models.py` intersection check), fresh-profile `LocalSkillsService` discovery/load/execute/customize/`disabled_builtins`, `capture_skill_context_maximum` token-budget compactness, zero trust-service calls, and zero extra tool/filesystem authority granted.
