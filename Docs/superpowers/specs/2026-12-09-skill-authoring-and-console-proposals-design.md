# Skill Bundle Authoring & Console New-Skill Proposals — Design Spec

Date: 2026-12-09
Status: Draft (awaiting user review)
Governance:
- `ADR required: yes`
- `ADR path: backlog/decisions/376-console-new-skill-proposals-and-bundle-authoring.md`
- `Reason: Extends ADR-106 (previously read-only update proposals for managed skills) and interacts with ADR-009 (local skill trust boundary) by permitting foreground-approved creation of untrusted local skill bundles from Console while keeping trust signing strictly owned by Library.`

Related ADRs & docs:
- [ADR-009](../../../backlog/decisions/009-local-skill-trust-boundary.md) (local skill trust boundary)
- [ADR-106](../../../backlog/decisions/106-human-reviewed-agent-lesson-promotion.md) (foreground approval & human-reviewed promotion)
- [ADR-150](../../../backlog/decisions/150-design-token-system-and-design-language.md) & [ADR-161](../../../backlog/decisions/161-component-pattern-library.md) (design tokens & component patterns)
- [ADR-154](../../../backlog/decisions/154-agent-denial-streak-boundary.md) (consecutive denial streak boundary)
- [ADR-285](../../../backlog/decisions/285-native-phased-agent-workflows.md) (workflow task scope)
- [ADR-299](../../../backlog/decisions/299-tui-keybinding-and-footer-hint-conventions.md) (TUI keybindings)
- [ADR-300](../../../backlog/decisions/300-local-agent-tool-permission-boundary.md) & [ADR-302](../../../backlog/decisions/302-local-agent-process-execution-boundary.md) (tool & process execution boundaries)
- [ADR-314](../../../backlog/decisions/314-indefinite-human-approval-waits.md) (indefinite human approval waits)
- [Docs/Architecture/tool-catalog.md](../../Architecture/tool-catalog.md)

---

## 1. Goal & Scope

Enable users to create executable script-backed skills (and supporting reference files) inside Chatbook through two coordinated surfaces:

1. **Slice 1 — Library → Skills Supporting-File & Script Authoring (Option A):**
   - Author, edit, and delete text supporting files (`scripts/*`, `references/*`, etc.) directly inside the Library → Skills editor in both Create and Edit modes.
   - Commit `SKILL.md` and staged supporting-file deltas atomically in one `create_skill` / `update_skill` call, preserving any existing binary files and pruning emptied subdirectories on delete.
   - Surface honest script-runnability indicators (derived from `_INTERPRETER_MAP` + `resolve_interpreter()` + `sandbox_supported()`) and a clear post-save Trust CTA matching the live trust posture.
2. **Slice 2 — Console Runtime Tool `propose_new_skill` (Path 3A):**
   - Allow the foreground primary Console agent to propose a brand-new local skill bundle (structured metadata + body + optional supporting text files) behind an exact foreground `approve_once` / `deny` review card.
   - On approval, create the skill **untrusted** (`trust_approved=False`) via `LocalSkillsService.create_skill` and provide a direct deep-link handoff to open that exact skill in **Library → Skills** for review and trust approval.

### Out of Scope (Non-Goals)
- Auto-trusting skills or performing passphrase-rooted trust signing inside Console.
- Mid-run hot-registration of new tools into an active run's `ToolCatalogRegistry`.
- Overwriting or updating existing skills via `propose_new_skill` (updates remain owned by ADR-106's `prepare_managed_skill_promotion` and the Library editor).
- Editing binary supporting files in-app, setting arbitrary executable permissions (`chmod +x`), or changing `skill_script_runner.py`'s POSIX-only scrubbed-PATH sandbox.
- Authoring server-remote skills when the user is in server-only skills scope.

---

## 2. Architecture Overview

The work decomposes into four cohesive units with clean boundaries:

1. **Skills Schema & Local Storage Hardening (`tldw_api/skills_schemas.py`, `Skills_Interop/local_skills_service.py`)**
   - Reject NUL bytes (`\x00`) in text supporting files and case-folded duplicate paths (`path.lower()`) at validation time.
   - Prune empty ancestor subdirectories inside `skill_dir` when deleting supporting files via `_apply_supporting_files`.
   - Expose a small pure/host helper `describe_supporting_file_runnability(path: str)` backed by `_INTERPRETER_MAP`, `resolve_interpreter()`, and `sandbox_supported()`.
2. **Library Skills Editor State, Canvas & Controller (`Library/library_skills_state.py`, `Widgets/Library/library_skills_canvas.py`, `UI/Library_Modules/library_skills_controller.py`, `UI/Screens/library_screen.py`)**
   - Pure supporting-file staging, delta computation, starter templates, and dirty-state helpers in `library_skills_state.py`.
   - Render-safe inline supporting-files panel + in-place file editor in `library_skills_canvas.py`.
   - Controller orchestration for file switching without recompose, in-flight save edit preservation, atomic saves, post-save Trust CTA, and `skill_name` deep-link navigation in `LibraryScreen`.
3. **New-Skill Proposal Gate & Console Runtime Tool (`Agents/skill_proposal_gate.py`, `Agents/tool_catalog.py`, `Agents/agent_models.py`, `Agents/agent_runtime.py`, `Agents/first_request_schemas.py`, `Agents/workflow_task_scope.py`)**
   - Dedicated `NewSkillProposalGate` (mirroring `ManagedSkillProposalGate`) enforcing foreground primary actor checks, create-only/non-shadowing/governance pre-review, structured `compose_skill_markdown()` synthesis, canonical SHA-256 digest stamping, and per-run proposal caps.
   - Runtime tool `runtime:propose_new_skill` wired through `agent_runtime.py` and `first_request_schemas.py`, registered in `RUNTIME_TOOL_NAMES` and `_SHADOWED_BUILTIN_NAMES`.
4. **Console Approval Card, Bridge Wiring & Library Handoff (`Chat/console_interrupt_rounds.py`, `Chat/console_agent_preparation.py`, `Chat/console_agent_reply.py`, `Chat/console_agent_bridge.py`, `UI/Console_Modules/approval_details.py`)**
   - Hook `NewSkillProposalGate` into the existing `request_approvals([MCPPendingCall])` / `ChatApprovalCard` pipeline with `options=("approve_once", "deny")`.
   - Verify `ApprovalDetailsController` displays every proposed file untruncated from the structured `{path, bytes, sha256, content}` list.
   - Surface a non-authorizing handoff cue/action in Console that navigates to `TAB_LIBRARY` with `{"destination": "skills", "skill_name": <name>}`.

---

## 3. Slice 1 — Library → Skills Supporting-File & Script Authoring

### 3.1 Schema & Service Hardening

**`tldw_chatbook/tldw_api/skills_schemas.py`**
- In `_validate_supporting_files(value, *, allow_deletes)`:
  - Reject any non-`None` text content containing `"\x00"` (`ValueError("Supporting file <path> cannot contain NUL bytes")`) so written files can never silently disappear from `_read_supporting_files()`.
  - Track `seen_lower: dict[str, str]` across keys in `value`; reject case-folded duplicates (`ValueError("Supporting file paths collide case-insensitively: <a> vs <b>")`).
- Add a pure domain helper `render_skill_markdown(*, name, description, body, argument_hint=None, allowed_tools=None, user_invocable=True, disable_model_invocation=False, context="inline", model=None) -> str` (using `yaml.safe_dump(..., sort_keys=False)`). Both `Library/library_skills_state.py::compose_skill_markdown()` and `Agents/skill_proposal_gate.py` call this single helper so `Agents/` never couples to `SkillEditorState`.

**`tldw_chatbook/Skills_Interop/local_skills_service.py`**
- In `create_skill()`:
  - Refuse if `skill_dir.exists()` even when absent from `index.json` (prevents silently merging into orphaned directories on disk).
  - Pre-validate all supporting-file paths and case-folded collisions before creating `skill_dir`.
  - Wrap `skill_dir` creation, `SKILL.md` write, `_apply_supporting_files`, `_metadata_from_content`, and `_save_index` so any failure before `_save_index()` commits cleans up the newly created `skill_dir` (`shutil.rmtree(skill_dir, ignore_errors=True)`), eliminating half-written orphan directories.
- In `update_skill()` and `_apply_supporting_files(skill_dir, supporting_files)`:
  - Validate every path and check existing files in `skill_dir` for case-folded collisions against a *different* exact relative path **before** writing or unlinking any file so a validation error on file #3 never leaves files #1–2 mutated.
  - When `content is None` unlinks `path`, walk `parent = path.parent` upward while `parent != base` and `base in parent.parents`, calling `parent.rmdir()` until a non-empty directory is reached (ignoring `OSError` when non-empty).
- Add `describe_supporting_file_runnability(relative_path: str) -> tuple[bool, str]` (using `_INTERPRETER_MAP`, `resolve_interpreter()`, and `sandbox_supported()`):
  - On Windows (`not sandbox_supported()`): `(False, "Reference file (script execution is POSIX-only)")`.
  - When suffix is in `_INTERPRETER_MAP` and `resolve_interpreter(interp)` resolves to `resolved`: `(True, f"Runnable via {resolved} (stdlib, POSIX sandbox)")`.
  - When suffix is in `_INTERPRETER_MAP` but interpreter is missing on `/usr/bin:/bin`: `(False, f"Not runnable here ({interp} not found on /usr/bin:/bin)")`.
  - Otherwise: `(False, "Reference / supporting file")`.

### 3.2 Pure State Contracts (`tldw_chatbook/Library/library_skills_state.py`)

- Extend `SkillEditorState` with:
  - `supporting_file_contents: MappingProxyType[str, str] = MappingProxyType({})` — committed UTF-8 text map populated from `detail.get("supporting_files")` in `build_skill_editor_state()`.
- Add pure staging helpers (no Textual/IO imports):
  - `SkillSupportingFileDraft` (frozen dataclass):
    - `baseline: MappingProxyType[str, str]`
    - `staged_contents: MappingProxyType[str, str]` (current text map of all non-deleted text files)
    - `deleted_paths: frozenset[str]` (baseline paths marked for deletion)
    - `binary_files: tuple[SkillEditorSupportingFile, ...]` (read-only view of binary manifest entries)
    - `selected_path: str` (`""` when none selected)
  - Pure transitions:
    - `stage_add_supporting_file(draft, raw_path, content) -> SkillSupportingFileDraft`: validates via `validate_supporting_file_path()`, rejects case-folded collisions against existing non-deleted text or binary paths, rejects `\x00`, enforces `MAX_SUPPORTING_FILES_COUNT` and byte caps, selects the new path.
    - `stage_update_supporting_file(draft, path, content) -> SkillSupportingFileDraft`: updates text for an existing non-deleted text path (rejects `\x00`).
    - `stage_remove_supporting_file(draft, path) -> SkillSupportingFileDraft`: removes an added path or marks a baseline path deleted, clearing `selected_path` to the next remaining text file (or `""`).
    - `supporting_file_delta(draft) -> dict[str, str | None]`: computes minimal delta (`added`/`modified` → text, `deleted` → `None`; empty dict when clean).
    - `supporting_file_draft_dirty(draft) -> bool`: `bool(supporting_file_delta(draft))`.
  - Starter templates (`SKILL_STARTER_TEMPLATES`):
    - `"scripts/tool.py"`: minimal `#!/usr/bin/env python3` stdlib CLI template reading `sys.argv[1:]` and printing JSON/text to stdout.
    - `"scripts/tool.sh"`: minimal `#!/bin/sh` + `set -eu` template.
    - `"references/guide.md"`: minimal reference markdown stub.
    - Quick-add picks the base name (`scripts/tool.py`) or increments (`scripts/tool-2.py`, …) if already present in the bundle.

### 3.3 Canvas UI (`tldw_chatbook/Widgets/Library/library_skills_canvas.py`)

Follows ADR-150 / ADR-161 and this canvas family's documented render-safety contract:
- Replace the read-only `#library-skill-supporting` block with an inline **Supporting files** section visible in both **Create** and **Edit** modes (hidden for plugin-owned read-only skills, which retain their existing read-only summary):
  - Section label: `Static("Supporting files & scripts", classes="library-prompt-field-label", markup=False)`.
  - File rows container (`Vertical(id="library-skill-files-list")`):
    - Empty hint when no files exist: `"No supporting files yet — add a script (scripts/tool.py) or reference file below."`
    - One compact `Button` per text file (`id="library-skill-file-row-<index>"`, carrying `file_path` attribute, `classes="library-canvas-action"`, `markup=False`) displaying: `<selected marker> <path> (<size>) [<new|edited|runnable>]`.
    - Read-only `Static` row per binary file (`<path> (<size>, binary — view-only)`) and per staged deletion (`<path> (will be deleted on save)` + `Restore` action or re-add).
  - **Add file controls** (strictly stacked so a `1fr` `Input` NEVER shares a `Horizontal` with compact `Button`s):
    - Full-width `Input(placeholder="Relative path, e.g. scripts/tool.py or references/api.md", id="library-skill-file-path-input")`.
    - Separate `Horizontal(classes="ds-toolbar library-skills-actions h-auto")` with:
      - `Button("Add file", id="library-skill-file-add", compact=True)`
      - `Button("+ Python script", id="library-skill-file-new-py", compact=True)`
      - `Button("+ Shell script", id="library-skill-file-new-sh", compact=True)`
      - `Button("Remove file", id="library-skill-file-remove", compact=True, disabled=not has_selected)`
  - Inline error/runnability line: `Static("", id="library-skill-file-hint", classes="library-prompt-field-hint", markup=False)` — shows live validation errors (invalid path, case collision, NUL byte) or the selected file's `describe_supporting_file_runnability()` status.
  - Inline file content editor:
    - `Static("", id="library-skill-file-editor-label", classes="library-prompt-field-label", markup=False)` (`"Editing: scripts/tool.py"`).
    - `TextArea("", id="library-skill-file-editor")` (hidden via `display = False` when no text file is selected).

### 3.4 Controller & Navigation (`library_skills_controller.py`, `library_screen.py`)

- **No-recompose file switching:** Selecting a file row snapshots the current `#library-skill-file-editor` text into `_library_skill_file_draft`, sets `_library_skill_file_editor_suppress = True`, updates `#library-skill-file-editor.text`, updates the editor label and runnability hint, and clears the suppress flag via `call_after_refresh` — avoiding spurious dirty flips or full canvas recomposition.
- **Dirty tracking & in-flight save preservation:**
  - `_library_skill_text_fields_match_state()` checks `not supporting_file_draft_dirty(self._library_skill_file_draft)` alongside the `SKILL.md` fields.
  - `_save_library_skill()` snapshots the live `#library-skill-file-editor` text, computes `delta = supporting_file_delta(draft)`, and passes `supporting_files=delta or None` into `create_skill(..., mode="local")` (for create, only non-None values) or `update_skill(..., mode="local", expected_version=base_state.version)`.
  - If edits arrive while save I/O is in flight, both `SKILL.md` edits and newer staged supporting-file edits are preserved on top of the committed version/baseline (matching existing lines 2184–2210).
  - **Discard changes** and **Conflict Reload** reset `_library_skill_file_draft` to the committed baseline.
- **Editor keybindings (ADR-299):** `ctrl+s` saves the complete skill bundle (both `SKILL.md` and staged supporting files) even when focus is inside `#library-skill-file-editor`, and `Escape` honors the existing dirty-state guard so unsaved supporting-file edits are never silently discarded.
- **Post-save Trust CTA:**
  - After a successful create or edit save, if `saved_state.trust_status != "trusted"`, the save status line explicitly states why the skill cannot run yet and reuses the existing Trust panel's exact posture copy (`"Saved — set up skill trust below before running."` / `"Saved — unlock skill trust below to review and approve."` / `"Saved — review and approve in the Trust panel below before running."`), ensuring the Trust panel is visible and scrolled into view.
- **Deep-link navigation contract (`LibraryScreen`):**
  - Extend `LibraryScreen`'s navigation-context handling for `{"destination": "skills", "skill_name": "<name>"}`:
    - Switches the Library destination to `"skills"` (respecting existing dirty-editor exit guards if the user currently has unsaved work in another Library editor — if vetoed, surfaces the existing exit-veto notice instead of discarding work).
    - Refreshes the Skills list if needed, sets `selected_skill_name = skill_name`, opens the skill editor/detail via `_refresh_library_skill_detail(skill_name)`, and focuses the Trust/review section if the skill is currently trust-blocked.

---

## 4. Slice 2 — Console Runtime Tool `propose_new_skill`

### 4.1 Tool Schema & Registration

**Constants & Reserved Names**
- `Agents/agent_models.py`: `PROPOSE_NEW_SKILL_TOOL_NAME = "propose_new_skill"`; add to `RUNTIME_TOOL_NAMES`.
- `Library/library_skills_state.py`: add `"propose_new_skill"` to `_SHADOWED_BUILTIN_NAMES` (keeps the 4-source drift guard green).

**Schema (`Agents/tool_catalog.py`: `PROPOSE_NEW_SKILL_TOOL_SCHEMA`)**
- `id = "runtime:propose_new_skill"`, `name = "propose_new_skill"`.
- Description explicitly states:
  - Proposes a **brand-new** local skill (with optional text scripts/references) for foreground user review.
  - On user approval, saves the skill **untrusted** (`trust_approved=False`) — the user must still review and trust it in **Library → Skills** before the skill or its scripts can execute.
  - Scripts run via `run_skill_script` are POSIX-only and use scrubbed-PATH interpreters (`.py` via `/usr/bin/python3` stdlib, `.sh` via `/bin/sh`, `.bash` via `/bin/bash`, `.js` only if `node` exists on `/usr/bin:/bin`).
  - Cannot overwrite existing skills (use `prepare_managed_skill_promotion` for existing managed skills).
- Parameters (`type: "object"`, `additionalProperties: False`):
  - `name`: `string`, `minLength: 1`, `maxLength: 64`, `pattern: "^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$"`
  - `description`: `string`, `minLength: 1`, `maxLength: 500`
  - `body`: `string`, `minLength: 1`, `maxLength: 65536` (the markdown instructions body; frontmatter is synthesized server-side)
  - `rationale`: `string`, `minLength: 1`, `maxLength: 1000` (why the agent is proposing this skill)
  - `argument_hint`: optional `string`, `maxLength: 500`
  - `allowed_tools`: optional `array` of `string` (`maxItems: 50`, each `1..128` chars)
  - `context`: optional `enum: ["inline", "fork"]` (default `"inline"`)
  - `supporting_files`: optional `object` (`additionalProperties: {"type": "string"}`, `maxProperties: 10`) mapping relative POSIX path → UTF-8 text content
  - `required`: `["name", "description", "body", "rationale"]`

**Strict Payload Limits (in `Agents/skill_proposal_gate.py`)**
- `MAX_PROPOSED_BODY_BYTES = 64 * 1024`
- `MAX_PROPOSED_SUPPORTING_FILES = 10`
- `MAX_PROPOSED_FILE_BYTES = 64 * 1024`
- `MAX_PROPOSED_TOTAL_BYTES = 192 * 1024` (body + all supporting files combined)
- `MAX_PROPOSALS_PER_RUN = 3`
- `MAX_CREATIONS_PER_TURN = 1`

### 4.2 Disclosure & Execution Boundaries (Fail-Closed)

`propose_new_skill` is advertised in `first_request_schemas.py` **only when ALL of the following hold**:
1. `agent_kind == AGENT_KIND_PRIMARY` (never subagents or fleet children).
2. `not ephemeral` (ephemeral sessions drop skills entirely).
3. `not light_surface` (plain-chat light surface omits authoring tools).
4. Not inside a goal run (`goal_tool_refusal`) or workflow task (`workflow_task_scope.py` explicitly refuses `propose_new_skill`).
5. Local skills service (`self._skills_service`) is wired and active (not server-only, independent of `library_provider`) AND foreground approval UI (`request_approvals`) is wired.
6. Not narrowed out by `RunToolPolicy` (ADR-325 persona policy) or per-session tool overrides (ADR-360/375).

Even if a model guesses `"propose_new_skill"` when not advertised, `agent_runtime.py`'s `_dispatch_propose_new_skill` checks `state.deps.propose_new_skill is not None`, `workflow_task_scope`, `goal_tool_refusal`, and `NewSkillProposalGate` — failing closed without mutating disk. `PROPOSE_NEW_SKILL_TOOL_NAME` is also added to `agent_runtime.py`'s `pure_runtime_tools` (so `_phase_before_dispatch` recognizes it) and to the `review_hook_failed` fail-closed refusal set (lines 3250–3255, so a raising review hook records `STEP_APPROVAL_DENIED` and never reaches `_phase_before_dispatch`).

### 4.3 `NewSkillProposalGate` & Foreground Approval (`Agents/skill_proposal_gate.py`)

Mirrors `ManagedSkillProposalGate` ([agent_lesson_promotion.py](file:///Users/macbook-dev/Documents/GitHub/tldw_chatbook/tldw_chatbook/Agents/agent_lesson_promotion.py#L394-L470)):

1. **Pre-review (`pending_gate_for(name, args, *, run_id, call_id)`)**:
   - Returns `None` (without prompting) if `name != "propose_new_skill"`, actor is missing or `actor.kind != "primary"` or `actor.run_id != run_id`, `call_id` is empty, or gate is unbound.
   - Parses and strictly validates the request:
     - Normalizes `name` via `_normalize_skill_name()`.
     - Rejects if `name in _SHADOWED_BUILTIN_NAMES` (`shadows_builtin`).
     - Checks bound local-skills preflight inspector: rejects if `skills.create.local` is denied by runtime policy (`governance_denied`), if `name` is plugin-owned (`plugin_owned_skill`), if `name` is a built-in skill (`builtin_skill_exists`), or if `name` already exists locally (`skill_already_exists`).
     - Validates every `supporting_files` path (`validate_supporting_file_path`), rejects case-folded path duplicates and `\x00`, enforces all byte/count caps, and rejects any `body` or supporting file matching `looks_like_secret_value()` (`secret_detected_in_proposal`) so credentials cannot be redacted in the UI while written to disk.
     - Enforces per-run proposal budget (`<= 3` proposals per run).
     - Synthesizes canonical `SKILL.md` via the shared `render_skill_markdown()` helper (using structured fields only — `user_invocable=True`, `disable_model_invocation=False`, sanitized `description`, `argument_hint`, `allowed_tools`, `context`, `body`) and validates through `SkillCreate`.
   - Any pre-review refusal is cached by `(run_id, call_id)` as a structured refusal reason so `invoke()` returns an informative error to the model without showing an approval card.
   - For eligible requests, computes `canonical_digest = sha256(canonical_json({name, skill_md, sorted supporting_files}))` and returns one `MCPPendingCall`:
     - `server_key = "agent:new-skill-proposal"`
     - `server_label = "New Skill Proposal"`
     - `options = ("approve_once", "deny")`
     - `reason = "new_skill_proposal"`
     - `arguments` (structured to avoid `redact_mapping` filename collisions and keep key facts hoisted):
       ```python
       {
           "skill_name": parsed.name,
           "file_paths": ["SKILL.md", *sorted_paths],
           "script_count": script_count,
           "total_bytes": total_bytes,
           "description": parsed.description,
           "context": parsed.context,
           "allowed_tools": list(parsed.allowed_tools),
           "rationale": parsed.rationale,
           "trust_notice": "Saves UNTRUSTED. Review and approve in Library > Skills before it can run.",
           "files": [
               {
                   "path": "SKILL.md",
                   "bytes": len(skill_md.encode("utf-8")),
                   "sha256": sha256_text(skill_md),
                   "runnable": False,
                   "content": skill_md,
               },
               *[
                   {
                       "path": path,
                       "bytes": len(text.encode("utf-8")),
                       "sha256": sha256_text(text),
                       "runnable": is_runnable,
                       "runnability": runnability_note,
                       "content": text,
                   }
                   for path, text in sorted_supporting_files
               ],
           ],
           "call_digest": canonical_digest,
       }
       ```
2. **Approval hook (`Chat/console_interrupt_rounds.py`)**:
   - `build_new_skill_proposal_review_hook(gate, request_approvals, ...)` mirrors `build_managed_skill_promotion_review_hook` (`allowing=("approve_once",)`, `name_fallback=False`).
   - **Batch-level per-turn cap:** When a single turn's batch contains multiple `propose_new_skill` calls, the review hook admits at most the **first** eligible call into `pending` (for user review) and immediately assigns a refusal verdict (`"Only one new skill proposal is allowed per turn."`) to every subsequent `propose_new_skill` call in that batch without prompting.
   - Wired into `console_agent_reply.py`'s combined review hook whenever `self._skills_service is not None` (independent of `library_provider`), so `propose_new_skill` uses the standard `ChatApprovalCard` (including session parking per ADR-314, cancellation, and ADR-154 denial-streak accounting).
   - **Readable multi-line Details formatting (`UI/Console_Modules/approval_details.py`):** Extend `iter_redacted_details` with a dedicated formatter branch for `new_skill_proposal` payloads (`skill_name` + `files` list) that renders header metadata followed by literal multi-line file blocks (`=== <path> (<bytes> bytes, <runnability>) ===\n<content>`) paged cleanly across 4096-char pages instead of single-line JSON-escaped `\n` strings, so every line of proposed code is directly auditable.
3. **Stamped commit (`gate.invoke(args)`)**:
   - Re-verifies foreground primary actor, non-workflow/non-goal scope, and consumes the single-use `(run_id, call_id, canonical_digest)` stamp under lock (any mismatch, missing stamp, or replay fails closed without disk writes).
   - Calls `LocalSkillsService.create_skill(name=parsed.name, content=skill_md, supporting_files=parsed.supporting_files or None, trust_approved=False)`.
   - Handles race-condition `ValueError("local_skill_exists:...")` cleanly without clobbering existing files.
   - Computes trust-posture-specific `next_step` copy (`trust_uninitialized` → `"Set up skill trust in Library > Skills to establish a trusted baseline before running."`; `trust_locked` → `"Unlock skill trust and review this skill in Library > Skills before running."`; otherwise → `"Review and approve this skill in Library > Skills before running."`).
   - Emits a structured `ToolResult` (`status="created_untrusted"`, `skill_name`, `files_written`, `trust_status`, `next_step`) and notifies the Console controller so the transcript/action cue offers a non-authorizing **Open in Library → Skills** handoff targeting `skill_name`.

---

## 5. Error Handling & Edge Cases

| Case | Behavior |
| --- | --- |
| Existing skill / built-in / plugin-owned name proposed in Console | Refused at pre-review (`skill_already_exists` / `builtin_skill_exists` / `plugin_owned_skill`); no approval card shown. |
| Skill name collides with `_SHADOWED_BUILTIN_NAMES` | Refused at pre-review in Console (`shadows_builtin`); warned in Library editor (existing behavior). |
| Race: another writer creates `name` between Console pre-review and commit | `LocalSkillsService.create_skill` raises under `_lock`; gate returns clean error, never overwrites. |
| Case-folded duplicate path (`scripts/Tool.py` vs `scripts/tool.py`) | Rejected in both Library staging and Console pre-review / `LocalSkillsService` write path. |
| NUL byte (`\x00`) in text supporting file | Rejected at schema validation (`skills_schemas.py`), Library staging, and Console pre-review. |
| Secret-shaped credential in proposed `body` or script | Rejected at Console pre-review (`secret_detected_in_proposal`); no approval card shown and nothing written. |
| Two `propose_new_skill` calls in one turn batch | First eligible call prompts via `ChatApprovalCard`; subsequent calls in the same batch are refused immediately without prompting. |
| Mid-write I/O failure during `create_skill` | Newly created `skill_dir` is removed before returning the error; no orphan directory left on disk. |
| `review_tool_calls` raises mid-shutdown | `agent_runtime.py` records `STEP_APPROVAL_DENIED` for `propose_new_skill` and refuses dispatch; gate stamp remains empty. |
| Binary file present in an existing imported skill | Preserved untouched during Library edits (only changed/added/deleted text keys sent in `supporting_files`). |
| Deleting the last file in `scripts/` or `references/` | Unlinks file and prunes emptied ancestor dirs strictly inside `skill_dir`. |
| Subagent / ephemeral / goal / workflow / headless run invokes `propose_new_skill` | Not advertised; direct guessed call fails closed (`foreground_required` / scope refused) with zero disk writes. |
| User denies / cancels / shuts down during Console approval | Writes nothing to disk; denial counts toward ADR-154 consecutive-denial streak. |
| User clicks Console "Open in Library → Skills" while Library has an unsaved draft | Library's existing dirty-editor exit guard protects the unsaved draft and surfaces the exit-veto copy. |

---

## 6. Verification & Testing Plan

All changes follow TDD (failing tests first, targeted verification per AGENTS.md):

1. **Schema & Service (`Tests/Skills/`)**:
   - `skills_schemas.py`: NUL-byte rejection, case-folded duplicate path rejection.
   - `LocalSkillsService`: case-insensitive collision check against on-disk siblings, empty subdirectory pruning on delete (never removing `skill_dir`), `describe_supporting_file_runnability()` across `.py`/`.sh`/unsupported/POSIX-vs-Windows.
2. **Library Pure State (`Tests/Library/test_library_skills_state.py`)**:
   - `SkillSupportingFileDraft` add/edit/remove/delta/dirty transitions, case-collision & path validation, binary preservation, starter template naming/dedup.
3. **Library UI & Navigation (`Tests/UI/test_library_skills*.py`)**:
   - Create skill with `scripts/tool.py` → single atomic `create_skill(..., supporting_files=...)` → post-save trust CTA.
   - Edit existing skill → add/modify/delete supporting file without recompose dirty-echo bugs → `update_skill(..., expected_version=..., supporting_files=...)`.
   - Binary file preserved across text-file edits; Discard & Conflict Reload reset staged files; `TAB_LIBRARY` deep-link with `skill_name` opens exact skill and respects dirty-editor veto.
4. **Console Gate & Runtime (`Tests/Agents/test_new_skill_proposal_gate.py`, `Tests/Agents/test_propose_new_skill_runtime.py`)**:
   - Pre-review refusals (existing, built-in, plugin-owned, shadowed name, invalid path, case collision, NUL byte, oversized payload, governance denied, per-run/per-turn caps).
   - Disclosure gating (primary-only; omitted for subagents, ephemeral, light surface, goals, workflows, server-only).
   - Single-use digest stamp tamper/replay refusal; `approve_once` writes `trust_approved=False` via `compose_skill_markdown()`; `deny` writes nothing and increments denial streak; new skill is never executable in the creating turn.
   - Approval card details rendering: verify filename containing `token` / `key` is NOT redacted and full file content is inspectable across `ApprovalDetailsController` pages.
   - Four-source namespace drift guard passes with `"propose_new_skill"` in both `RUNTIME_TOOL_NAMES` and `_SHADOWED_BUILTIN_NAMES`.
   - Design-token governance (`Tests/UI/test_design_token_governance.py`) passes with zero new hex literals or undefined `$ds-*` tokens.
