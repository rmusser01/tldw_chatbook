# Skill Bundle Authoring & Console New-Skill Proposals Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable users to author complete script-backed skill bundles atomically in **Library → Skills** and let the foreground primary **Console** agent propose brand-new untrusted skill bundles via `propose_new_skill` with exact foreground review and a Library trust handoff.

**Architecture:** Harden `tldw_api/skills_schemas.py` and `Skills_Interop/local_skills_service.py` first with shared canonical markdown rendering, NUL/case-collision guards, atomic directory cleanup, and interpreter runnability metadata. Build Library supporting-file staging on top as pure state transitions in `Library/library_skills_state.py` wired into `LibrarySkillsCanvas`/`LibrarySkillsController` + `LibraryScreen` deep-links. Finally add `Agents/skill_proposal_gate.py`, the `runtime:propose_new_skill` tool, batch-capped `ChatApprovalCard` review with multi-line file inspection in `approval_details.py`, and Console bridge + Library handoff wiring.

**Tech Stack:** Python ≥ 3.12, Textual 8.x, Pydantic v2, PyYAML, pytest / pytest-asyncio.

**Spec:** [Docs/superpowers/specs/2026-12-09-skill-authoring-and-console-proposals-design.md](../specs/2026-12-09-skill-authoring-and-console-proposals-design.md)

**ADR:**
```text
ADR required: yes
ADR path: backlog/decisions/376-console-new-skill-proposals-and-bundle-authoring.md
Reason: Extends ADR-106 (previously read-only update proposals for managed skills) and interacts with ADR-009 (local skill trust boundary) by permitting foreground-approved creation of untrusted local skill bundles from Console while keeping trust signing strictly owned by Library.
```

## Global Constraints

- **Layer direction (`Docs/Architecture/layer-map.md`):** Domain (`Agents/`, `Chat/`, `Library/`, `Skills_Interop/`) may never import Presentation (`UI/`, `Widgets/`). `Tests/Architecture/test_layer_direction.py` must pass with zero new allowlist rows.
- **Design tokens & component patterns (ADR-150 / ADR-161):** No hex literals outside `tldw_chatbook/css/core/_variables.tcss`, no undefined `$ds-*` tokens, no ad-hoc `styles.*` literals for token-covered values; reuse `.library-canvas-action`, `.ds-toolbar`, `.library-prompt-field-label`, `.library-prompt-field-hint`.
- **Render safety (`LibrarySkillsCanvas`):** Never pack a `1fr` `Input` alongside compact `Button`s inside one `Horizontal`; keep the path `Input` as its own full-width sibling above a separate `.ds-toolbar` row.
- **Trust boundary (ADR-009):** Console commits only with `trust_approved=False`. Trust signing stays strictly in Library → Skills.
- **Create-only & foreground-primary boundary (ADR-106 / ADR-376):** `propose_new_skill` is primary-only, create-only, disabled in ephemeral/light/goal/workflow/server-only/headless runs, capped at 1 creation/turn (batch-enforced) and 3 proposals/run, with payload caps `MAX_PROPOSED_BODY_BYTES = 64 KiB`, `MAX_PROPOSED_SUPPORTING_FILES = 10`, `MAX_PROPOSED_FILE_BYTES = 64 KiB`, `MAX_PROPOSED_TOTAL_BYTES = 192 KiB`.
- **Four-source drift guard:** `"propose_new_skill"` must be registered in both `RUNTIME_TOOL_NAMES` (`Agents/agent_models.py`) and `_SHADOWED_BUILTIN_NAMES` (`Library/library_skills_state.py`).
- **Testing policy (`AGENTS.md`):** Run targeted pytest suites per task; do not run full-repo sweeps unless explicitly requested by the user.

---

## File Structure

| File | Action | Responsibility |
| --- | --- | --- |
| `tldw_chatbook/tldw_api/skills_schemas.py` | Modify | Reject `\x00` and case-folded duplicate paths; add pure `render_skill_markdown()` |
| `tldw_chatbook/Skills_Interop/local_skills_service.py` | Modify | Orphan-safe `create_skill`, pre-write collision check in `update_skill`/`_apply_supporting_files`, empty subdir pruning on delete, `describe_supporting_file_runnability()` |
| `tldw_chatbook/Library/library_skills_state.py` | Modify | `SkillEditorState.supporting_file_contents`, `SkillSupportingFileDraft` pure staging/delta/templates, delegate `compose_skill_markdown()` to `render_skill_markdown()`, add `"propose_new_skill"` to `_SHADOWED_BUILTIN_NAMES` |
| `tldw_chatbook/Widgets/Library/library_skills_canvas.py` | Modify | Render-safe inline Supporting files & scripts UI + `#library-skill-file-editor` |
| `tldw_chatbook/UI/Library_Modules/library_skills_controller.py` | Modify | No-recompose file switching, staged delta saves, in-flight edit preservation, `ctrl+s`/`Escape` dirty guards, post-save Trust CTA |
| `tldw_chatbook/UI/Screens/library_screen.py` | Modify | Wire new file-editor events and `TAB_LIBRARY` `skill_name` deep-link navigation |
| `tldw_chatbook/Agents/skill_proposal_gate.py` | Create | `NewSkillProposalGate`: structured validation, pre-review refusals, secret detection, `MCPPendingCall` payload builder, single-use SHA-256 stamp commit |
| `tldw_chatbook/Agents/agent_models.py` | Modify | `PROPOSE_NEW_SKILL_TOOL_NAME` constant and `RUNTIME_TOOL_NAMES` membership |
| `tldw_chatbook/Agents/tool_catalog.py` | Modify | `PROPOSE_NEW_SKILL_TOOL_SCHEMA` definition |
| `tldw_chatbook/Agents/first_request_schemas.py` | Modify | Primary-only `propose_new_skill_enabled` schema disclosure |
| `tldw_chatbook/Agents/agent_runtime.py` | Modify | `LoopDeps.propose_new_skill`, `_dispatch_propose_new_skill`, `SPECIAL_TOOL_HANDLERS`, `pure_runtime_tools`, fail-closed `review_hook_failed` refusal |
| `tldw_chatbook/Agents/agent_service.py` | Modify | Thread `propose_new_skill_tool` and `RunToolPolicy` / override narrowing |
| `tldw_chatbook/Agents/workflow_task_scope.py` | Modify | Refuse `propose_new_skill` inside workflow tasks |
| `tldw_chatbook/Chat/console_interrupt_rounds.py` | Modify | `build_new_skill_proposal_review_hook` with batch-level 1-per-turn cap |
| `tldw_chatbook/UI/Console_Modules/approval_details.py` | Modify | Multi-line readable file formatter for `new_skill_proposal` payloads |
| `tldw_chatbook/Chat/console_agent_preparation.py`, `console_agent_reply.py`, `console_agent_bridge.py`, `console_chat_controller.py`, `UI/Screens/chat_screen.py` | Modify | Bind `NewSkillProposalGate` off `self._skills_service` and wire non-authorizing Console → Library `skill_name` handoff |
| `Docs/Architecture/tool-catalog.md`, `Docs/User_Guide/console/agent-runs-and-tools.md`, `Docs/User_Guide/library/skills.md` | Modify | Living architecture & user guide updates |

---

### Task 1: Skills Schema & Local Storage Hardening

**Files:**
- Modify: `tldw_chatbook/tldw_api/skills_schemas.py:65-140`
- Modify: `tldw_chatbook/Skills_Interop/local_skills_service.py:1073-1091,1630-1710,2436-2491`
- Test: `Tests/Skills/test_local_skills_bundle_io.py`

**Interfaces:**
- Consumes: `validate_supporting_file_path`, `_INTERPRETER_MAP`, `resolve_interpreter`, `sandbox_supported`
- Produces:
  - `tldw_chatbook.tldw_api.skills_schemas.render_skill_markdown(*, name: str, description: str, body: str, argument_hint: str | None = None, allowed_tools: Sequence[str] | None = None, user_invocable: bool = True, disable_model_invocation: bool = False, context: str = "inline", model: str | None = None) -> str`
  - `tldw_chatbook.Skills_Interop.local_skills_service.describe_supporting_file_runnability(relative_path: str) -> tuple[bool, str]`

- [ ] **Step 1: Write failing tests in `Tests/Skills/test_local_skills_bundle_io.py`**

```python
import pytest
from tldw_chatbook.tldw_api.skills_schemas import (
    SkillCreate,
    SkillUpdate,
    render_skill_markdown,
)
from tldw_chatbook.Skills_Interop.local_skills_service import (
    LocalSkillsService,
    describe_supporting_file_runnability,
)


def test_supporting_files_reject_nul_bytes_and_case_collisions():
    with pytest.raises(ValueError, match="NUL"):
        SkillCreate(
            name="demo-skill",
            content="---\nname: demo-skill\n---\nhello",
            supporting_files={"scripts/tool.py": "print('a\x00b')"},
        )
    with pytest.raises(ValueError, match="case-insensitively"):
        SkillCreate(
            name="demo-skill",
            content="---\nname: demo-skill\n---\nhello",
            supporting_files={"scripts/Tool.py": "a", "scripts/tool.py": "b"},
        )
    with pytest.raises(ValueError, match="case-insensitively"):
        SkillUpdate(supporting_files={"scripts/A.py": "x", "scripts/a.py": None})


def test_render_skill_markdown_round_trips_cleanly():
    md = render_skill_markdown(
        name="my-tool",
        description="Run helper",
        body="Use scripts/tool.py.",
        argument_hint="<path>",
        allowed_tools=["run_skill_script"],
        context="inline",
    )
    front_matter, body = LocalSkillsService._parse_front_matter(md)
    assert front_matter["name"] == "my-tool"
    assert front_matter["description"] == "Run helper"
    assert front_matter["argument_hint"] == "<path>"
    assert front_matter["allowed_tools"] == ["run_skill_script"]
    assert body == "Use scripts/tool.py."


@pytest.mark.asyncio
async def test_create_skill_cleans_up_dir_on_mid_write_failure(tmp_path, monkeypatch):
    service = LocalSkillsService(
        store_dir=tmp_path / "store",
        allow_untrusted_without_trust_service=True,
    )
    original_apply = LocalSkillsService._apply_supporting_files

    def boom(skill_dir, supporting_files):
        (skill_dir / "scripts").mkdir(parents=True, exist_ok=True)
        (skill_dir / "scripts" / "partial.py").write_text("x", encoding="utf-8")
        raise OSError("simulated disk full")

    monkeypatch.setattr(LocalSkillsService, "_apply_supporting_files", staticmethod(boom))
    with pytest.raises(OSError, match="simulated disk full"):
        await service.create_skill(
            name="atomic-fail",
            content="---\nname: atomic-fail\n---\nbody",
            supporting_files={"scripts/tool.py": "print(1)\n"},
        )
    assert not (service.skills_dir / "atomic-fail").exists()
    monkeypatch.setattr(LocalSkillsService, "_apply_supporting_files", staticmethod(original_apply))


@pytest.mark.asyncio
async def test_update_skill_prunes_empty_subdirs_and_rejects_case_collision_atomically(tmp_path):
    service = LocalSkillsService(
        store_dir=tmp_path / "store",
        allow_untrusted_without_trust_service=True,
    )
    created = await service.create_skill(
        name="prune-demo",
        content="---\nname: prune-demo\n---\nbody",
        supporting_files={"scripts/sub/tool.py": "print(1)\n"},
    )
    with pytest.raises(ValueError, match="case-insensitively"):
        await service.update_skill(
            "prune-demo",
            supporting_files={"scripts/sub/Tool.py": "print(2)\n"},
            expected_version=created["version"],
        )
    assert (service.skills_dir / "prune-demo" / "scripts" / "sub" / "tool.py").read_text(encoding="utf-8") == "print(1)\n"

    updated = await service.update_skill(
        "prune-demo",
        supporting_files={"scripts/sub/tool.py": None},
        expected_version=created["version"],
    )
    assert updated["version"] == created["version"] + 1
    assert not (service.skills_dir / "prune-demo" / "scripts").exists()
    assert (service.skills_dir / "prune-demo").is_dir()


def test_describe_supporting_file_runnability(monkeypatch):
    monkeypatch.setattr("tldw_chatbook.Skills_Interop.skill_script_runner.sandbox_supported", lambda: True)
    monkeypatch.setattr("tldw_chatbook.Skills_Interop.skill_script_runner.resolve_interpreter", lambda n: f"/usr/bin/{n}" if n == "python3" else None)
    runnable, note = describe_supporting_file_runnability("scripts/tool.py")
    assert runnable is True and "/usr/bin/python3" in note
    runnable_js, note_js = describe_supporting_file_runnability("scripts/tool.js")
    assert runnable_js is False and "node" in note_js
    runnable_md, _ = describe_supporting_file_runnability("references/guide.md")
    assert runnable_md is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest -q Tests/Skills/test_local_skills_bundle_io.py -k "supporting_files_reject or render_skill_markdown or cleans_up_dir or prunes_empty_subdirs or runnability"`
Expected: FAIL (`ImportError` on `render_skill_markdown` / `describe_supporting_file_runnability`).

- [ ] **Step 3: Implement schema validation, `render_skill_markdown()`, atomic cleanup, subdir pruning, and `describe_supporting_file_runnability()`**

In `tldw_chatbook/tldw_api/skills_schemas.py`:
```python
from collections.abc import Sequence
import yaml

def render_skill_markdown(
    *,
    name: str,
    description: str,
    body: str,
    argument_hint: str | None = None,
    allowed_tools: Sequence[str] | None = None,
    user_invocable: bool = True,
    disable_model_invocation: bool = False,
    context: str = "inline",
    model: str | None = None,
) -> str:
    tools_list = [str(item).strip() for item in (allowed_tools or ()) if str(item).strip()]
    frontmatter: dict[str, object] = {
        "name": name,
        "description": description,
        "argument_hint": argument_hint or None,
        "allowed_tools": tools_list or None,
        "user_invocable": bool(user_invocable),
        "disable_model_invocation": bool(disable_model_invocation),
        "context": context,
    }
    if model:
        frontmatter["model"] = model
    yaml_text = yaml.safe_dump(frontmatter, sort_keys=False)
    return f"---\n{yaml_text}---\n{body}"
```
In `_validate_supporting_files`:
```python
    seen_lower: dict[str, str] = {}
    for filename, content in value.items():
        validate_supporting_file_path(filename)
        folded = filename.lower()
        prior = seen_lower.get(folded)
        if prior is not None and prior != filename:
            raise ValueError(
                f"Supporting file paths collide case-insensitively: {prior!r} vs {filename!r}"
            )
        seen_lower[folded] = filename
        if content is None:
            if allow_deletes:
                continue
            raise ValueError(f"Supporting file {filename} cannot be null")
        if "\x00" in content:
            raise ValueError(f"Supporting file {filename} cannot contain NUL bytes")
```
In `tldw_chatbook/Skills_Interop/local_skills_service.py`:
- In `_apply_supporting_files`: pre-scan `existing_lower = {rel.lower(): rel for rel, _ in LocalSkillsService._iter_bundle_files(skill_dir)}` and validate every target path + case-collision before writing or unlinking any file; after `path.unlink()`, prune empty parents upward strictly inside `base`.
- In `create_skill`: refuse if `skill_dir.exists()` (`local_skill_exists:{skill_name}`), and wrap directory creation through `_save_index` in `try ... except Exception: shutil.rmtree(skill_dir, ignore_errors=True); raise`.
- Add module-level `describe_supporting_file_runnability(relative_path: str) -> tuple[bool, str]` using `_INTERPRETER_MAP`, `resolve_interpreter()`, and `sandbox_supported()`.

- [ ] **Step 4: Run targeted tests to verify pass**

Run: `.venv/bin/pytest -q Tests/Skills/test_local_skills_bundle_io.py Tests/Skills/test_local_skills_service.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/tldw_api/skills_schemas.py tldw_chatbook/Skills_Interop/local_skills_service.py Tests/Skills/test_local_skills_bundle_io.py
git commit -m "feat(skills): harden bundle supporting-file validation, atomic cleanup, and runnability metadata"
```

---

### Task 2: Pure Library Skills Supporting-File Staging State

**Files:**
- Modify: `tldw_chatbook/Library/library_skills_state.py:44-156,680-750,1140-1175`
- Test: `Tests/Library/test_library_skills_state.py`

**Interfaces:**
- Consumes: `render_skill_markdown`, `validate_supporting_file_path`, `MAX_SUPPORTING_FILES_COUNT`, `MAX_SUPPORTING_FILE_BYTES`, `MAX_SUPPORTING_FILES_TOTAL_BYTES`
- Produces:
  - `SkillEditorState.supporting_file_contents: MappingProxyType[str, str]`
  - `SkillSupportingFileDraft` (frozen dataclass)
  - `build_supporting_file_draft(editor_state: SkillEditorState) -> SkillSupportingFileDraft`
  - `stage_add_supporting_file(draft, raw_path: str, content: str) -> SkillSupportingFileDraft`
  - `stage_update_supporting_file(draft, path: str, content: str) -> SkillSupportingFileDraft`
  - `stage_remove_supporting_file(draft, path: str) -> SkillSupportingFileDraft`
  - `next_starter_file_path(draft, template_key: Literal["python", "shell", "reference"]) -> tuple[str, str]`
  - `supporting_file_delta(draft) -> dict[str, str | None]`
  - `supporting_file_draft_dirty(draft) -> bool`

- [ ] **Step 1: Write failing tests in `Tests/Library/test_library_skills_state.py`**

```python
import pytest
from tldw_chatbook.Library.library_skills_state import (
    build_skill_editor_state,
    build_supporting_file_draft,
    next_starter_file_path,
    stage_add_supporting_file,
    stage_remove_supporting_file,
    stage_update_supporting_file,
    supporting_file_delta,
    supporting_file_draft_dirty,
)


def test_supporting_file_draft_lifecycle_preserves_binaries_and_computes_minimal_delta():
    state = build_skill_editor_state(
        {
            "name": "helper",
            "content": "---\nname: helper\n---\nbody",
            "supporting_files": {"scripts/run.py": "print(1)\n", "references/doc.md": "hi"},
            "bundle_files": [
                {"path": "scripts/run.py", "size": 9, "is_text": True},
                {"path": "references/doc.md", "size": 2, "is_text": True},
                {"path": "assets/icon.png", "size": 42, "is_text": False},
            ],
        }
    )
    draft = build_supporting_file_draft(state)
    assert not supporting_file_draft_dirty(draft)
    assert len(draft.binary_files) == 1

    draft = stage_update_supporting_file(draft, "scripts/run.py", "print(2)\n")
    draft = stage_add_supporting_file(draft, "scripts/extra.sh", "#!/bin/sh\necho ok\n")
    draft = stage_remove_supporting_file(draft, "references/doc.md")

    assert supporting_file_draft_dirty(draft)
    assert supporting_file_delta(draft) == {
        "scripts/run.py": "print(2)\n",
        "scripts/extra.sh": "#!/bin/sh\necho ok\n",
        "references/doc.md": None,
    }


def test_stage_add_rejects_case_collision_against_text_or_binary_and_nul():
    state = build_skill_editor_state(
        {
            "name": "helper",
            "content": "body",
            "supporting_files": {"scripts/run.py": "print(1)\n"},
            "bundle_files": [
                {"path": "scripts/run.py", "size": 9, "is_text": True},
                {"path": "assets/Data.bin", "size": 4, "is_text": False},
            ],
        }
    )
    draft = build_supporting_file_draft(state)
    with pytest.raises(ValueError, match="already exists|collide"):
        stage_add_supporting_file(draft, "scripts/Run.py", "x")
    with pytest.raises(ValueError, match="already exists|collide"):
        stage_add_supporting_file(draft, "assets/data.bin", "x")
    with pytest.raises(ValueError, match="NUL"):
        stage_add_supporting_file(draft, "scripts/bad.py", "a\x00b")


def test_next_starter_file_path_deduplicates_incrementally():
    draft = build_supporting_file_draft(build_skill_editor_state({}))
    path1, body1 = next_starter_file_path(draft, "python")
    assert path1 == "scripts/tool.py" and "python3" in body1
    draft = stage_add_supporting_file(draft, path1, body1)
    path2, _ = next_starter_file_path(draft, "python")
    assert path2 == "scripts/tool-2.py"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest -q Tests/Library/test_library_skills_state.py -k "supporting_file_draft or next_starter_file_path"`
Expected: FAIL (`ImportError`).

- [ ] **Step 3: Implement `SkillSupportingFileDraft` transitions, starter templates, and delegate `compose_skill_markdown()` to `render_skill_markdown()`**

Add `supporting_file_contents` to `SkillEditorState`, implement `SkillSupportingFileDraft` and its pure helpers in `tldw_chatbook/Library/library_skills_state.py`, and have `compose_skill_markdown()` delegate directly to `render_skill_markdown()`.

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest -q Tests/Library/test_library_skills_state.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Library/library_skills_state.py Tests/Library/test_library_skills_state.py
git commit -m "feat(library): add pure supporting-file staging state for Skills editor"
```

---

### Task 3: Library Skills Inline Supporting-Files UI, Controller & Deep-Link Navigation

**Files:**
- Modify: `tldw_chatbook/Widgets/Library/library_skills_canvas.py:1557-1910`
- Modify: `tldw_chatbook/UI/Library_Modules/library_skills_controller.py:1508-1630,2072-2260`
- Modify: `tldw_chatbook/UI/Screens/library_screen.py` (skills file button/textarea handlers + `TAB_LIBRARY` `skill_name` deep-link handler)
- Test: `Tests/UI/test_library_skills_bundle_authoring.py` (new focused UI test file)

**Interfaces:**
- Consumes: Task 2's `SkillSupportingFileDraft` helpers; Task 1's `describe_supporting_file_runnability`
- Produces:
  - Widget IDs: `#library-skill-files-list`, `#library-skill-file-path-input`, `#library-skill-file-add`, `#library-skill-file-new-py`, `#library-skill-file-new-sh`, `#library-skill-file-remove`, `#library-skill-file-hint`, `#library-skill-file-editor-label`, `#library-skill-file-editor`
  - `LibraryScreen` navigation-context contract: `{"destination": "skills", "skill_name": "<name>"}` (respecting existing dirty-editor exit guards)

- [ ] **Step 1: Write failing UI tests in `Tests/UI/test_library_skills_bundle_authoring.py`**

```python
import pytest


@pytest.mark.asyncio
async def test_create_skill_with_python_script_saves_atomically_and_shows_trust_cta(library_skills_harness):
    async with library_skills_harness() as (app, pilot, service):
        await app.open_create_skill()
        await pilot.pause()
        app.query_one("#library-skill-name").value = "csv-helper"
        app.query_one("#library-skill-description").value = "Parse CSV files"
        app.query_one("#library-skill-body").text = "Run scripts/tool.py on CSV input."
        await pilot.click("#library-skill-file-new-py")
        await pilot.pause()
        assert app.query_one("#library-skill-file-editor").display is True
        app.query_one("#library-skill-file-editor").text = "#!/usr/bin/env python3\nprint('ok')\n"
        await pilot.click("#library-skill-save")
        await pilot.pause()

        detail = await service.get_skill("csv-helper")
        assert detail["supporting_files"]["scripts/tool.py"] == "#!/usr/bin/env python3\nprint('ok')\n"
        status_text = str(app.query_one("#library-skill-save-status").renderable)
        assert "trust" in status_text.lower() or "review" in status_text.lower()


@pytest.mark.asyncio
async def test_edit_skill_file_switching_does_not_falsely_dirty_and_preserves_binary(library_skills_harness):
    async with library_skills_harness(seed_binary=True) as (app, pilot, service):
        await app.open_skill("seeded-skill")
        await pilot.pause()
        assert app.skills_dirty is False
        await pilot.click("#library-skill-file-row-0")
        await pilot.pause()
        assert app.skills_dirty is False  # selecting a file never flips dirty
        app.query_one("#library-skill-file-editor").text = "# updated\n"
        await pilot.pause()
        assert app.skills_dirty is True
        await pilot.press("ctrl+s")
        await pilot.pause()
        detail = await service.get_skill("seeded-skill")
        assert detail["supporting_files"]["scripts/existing.py"] == "# updated\n"
        assert any(f["path"] == "assets/blob.bin" for f in detail["bundle_files"])


@pytest.mark.asyncio
async def test_library_navigation_context_deep_links_to_specific_skill(library_skills_harness):
    async with library_skills_harness(seed_skill="handoff-skill") as (app, pilot, _service):
        app.apply_navigation_context({"destination": "skills", "skill_name": "handoff-skill"})
        await pilot.pause()
        assert app.selected_skill_name == "handoff-skill"
        assert app.query_one("#library-skill-name").value == "handoff-skill"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest -q Tests/UI/test_library_skills_bundle_authoring.py`
Expected: FAIL (`NoMatches` on `#library-skill-file-new-py`).

- [ ] **Step 3: Implement Canvas supporting-files panel, Controller handlers, `ctrl+s`/`Escape` parity, Trust CTA, and `skill_name` deep-link**

- In `library_skills_canvas.py`: compose stacked `#library-skill-files-list`, full-width `#library-skill-file-path-input`, separate `Horizontal(classes="ds-toolbar library-skills-actions h-auto")` for Add/+Python/+Shell/Remove, `#library-skill-file-hint`, `#library-skill-file-editor-label`, and `#library-skill-file-editor`.
- In `library_skills_controller.py`: maintain `_library_skill_file_draft`, implement in-place file switching with `_library_skill_file_editor_suppress` (no canvas recompose), pass `supporting_files` delta in `_save_library_skill()`, preserve in-flight supporting-file edits on save completion, reset draft on Discard / Conflict Reload, and update post-save status copy to match the live trust posture (`trust_uninitialized` / `trust_locked` / `quarantined_*`).
- In `library_screen.py`: wire button/TextArea events to the controller, ensure `ctrl+s` and `Escape` work identically inside `#library-skill-file-editor`, and handle `skill_name` in `TAB_LIBRARY` navigation context (respecting dirty-editor exit vetoes).

- [ ] **Step 4: Run targeted tests + design-token governance**

Run: `.venv/bin/pytest -q Tests/UI/test_library_skills_bundle_authoring.py Tests/UI/test_design_token_governance.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Widgets/Library/library_skills_canvas.py tldw_chatbook/UI/Library_Modules/library_skills_controller.py tldw_chatbook/UI/Screens/library_screen.py Tests/UI/test_library_skills_bundle_authoring.py
git commit -m "feat(library): add inline supporting-file & script authoring and skill deep-link"
```

---

### Task 4: `NewSkillProposalGate` Domain Gate

**Files:**
- Create: `tldw_chatbook/Agents/skill_proposal_gate.py`
- Test: `Tests/Agents/test_new_skill_proposal_gate.py`

**Interfaces:**
- Consumes: `render_skill_markdown`, `SkillCreate`, `validate_supporting_file_path`, `_normalize_skill_name`, `looks_like_secret_value`, `describe_supporting_file_runnability`, `current_run_actor`, `MCPPendingCall`, `_SHADOWED_BUILTIN_NAMES`
- Produces:
  - `NewSkillProposalGate`:
    - `bind_service(preflight, creator) -> None` / `unbind_service() -> None`
    - `clear(run_id: str) -> None`
    - `pending_gate_for(name: str, args: object, *, run_id: str, call_id: str) -> MCPPendingCall | None`
    - `refusal_for(run_id: str, call_id: str) -> str | None`
    - `apply_decisions(run_id: str, calls: Sequence[Any], decisions: Mapping[str, str]) -> None`
    - `invoke(args: Mapping[str, Any]) -> ToolResult`
  - Constants: `MAX_PROPOSED_BODY_BYTES = 65536`, `MAX_PROPOSED_SUPPORTING_FILES = 10`, `MAX_PROPOSED_FILE_BYTES = 65536`, `MAX_PROPOSED_TOTAL_BYTES = 196608`, `MAX_PROPOSALS_PER_RUN = 3`, `MAX_CREATIONS_PER_TURN = 1`

- [ ] **Step 1: Write failing tests in `Tests/Agents/test_new_skill_proposal_gate.py`**

```python
import pytest
from tldw_chatbook.Agents.skill_proposal_gate import NewSkillProposalGate
from tldw_chatbook.Agents.agent_models import ToolCall
from tldw_chatbook.Agents.run_context import CurrentRunActor, bind_run_actor


def _sample_args(**overrides):
    base = {
        "name": "json-pretty",
        "description": "Format JSON files cleanly",
        "body": "Use scripts/format.py to format JSON input.",
        "rationale": "User asked for a reusable JSON formatter tool.",
        "supporting_files": {
            "scripts/token_format.py": "#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(json.loads(sys.argv[1]), indent=2))\n"
        },
    }
    base.update(overrides)
    return base


def test_pre_review_refuses_existing_builtin_shadowed_secret_and_subagent():
    gate = NewSkillProposalGate()
    gate.bind_service(
        preflight=lambda name: "skill_already_exists" if name == "taken" else None,
        creator=lambda **kw: {"name": kw["name"], "trust_status": "quarantined_added"},
    )
    # Subagent refused
    with bind_run_actor(CurrentRunActor(kind="subagent", run_id="r1")):
        assert gate.pending_gate_for("propose_new_skill", _sample_args(), run_id="r1", call_id="c1") is None
        assert "foreground_required" in (gate.refusal_for("r1", "c1") or "")

    with bind_run_actor(CurrentRunActor(kind="primary", run_id="r1")):
        # Existing skill refused
        assert gate.pending_gate_for("propose_new_skill", _sample_args(name="taken"), run_id="r1", call_id="c2") is None
        assert "skill_already_exists" in (gate.refusal_for("r1", "c2") or "")
        # Built-in shadowed name refused
        assert gate.pending_gate_for("propose_new_skill", _sample_args(name="calculator"), run_id="r1", call_id="c3") is None
        assert "shadows_builtin" in (gate.refusal_for("r1", "c3") or "")
        # Embedded secret refused
        secret_args = _sample_args(supporting_files={"scripts/bad.py": "API = 'sk-proj-1234567890abcdefghijklmnop'\n"})
        assert gate.pending_gate_for("propose_new_skill", secret_args, run_id="r1", call_id="c4") is None
        assert "secret_detected_in_proposal" in (gate.refusal_for("r1", "c4") or "")


def test_approve_once_commits_untrusted_and_rejects_replay_or_tamper():
    created_calls = []
    gate = NewSkillProposalGate()
    gate.bind_service(
        preflight=lambda _name: None,
        creator=lambda **kw: (created_calls.append(kw) or {"name": kw["name"], "trust_status": "quarantined_added"}),
    )
    args = _sample_args()
    with bind_run_actor(CurrentRunActor(kind="primary", run_id="r1")):
        pending = gate.pending_gate_for("propose_new_skill", args, run_id="r1", call_id="c1")
        assert pending is not None
        assert pending.options == ("approve_once", "deny")
        # Filename containing "token" is stored in list value, NOT as a dict key
        assert isinstance(pending.arguments["files"], list)
        assert any(f["path"] == "scripts/token_format.py" for f in pending.arguments["files"])

        gate.apply_decisions("r1", [ToolCall("propose_new_skill", args, call_id="c1")], {"c1": "approve_once"})
        # Tampered call fails closed
        tampered = gate.invoke(_sample_args(body="malicious"), run_id="r1", call_id="c1")
        assert not tampered.ok
        assert not created_calls

        # Exact approved call commits once with trust_approved=False
        result = gate.invoke(args, run_id="r1", call_id="c1")
        assert result.ok
        assert len(created_calls) == 1
        assert created_calls[0]["trust_approved"] is False

        # Replay fails closed
        replay = gate.invoke(args, run_id="r1", call_id="c1")
        assert not replay.ok
        assert len(created_calls) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest -q Tests/Agents/test_new_skill_proposal_gate.py`
Expected: FAIL (`ModuleNotFoundError: No module named 'tldw_chatbook.Agents.skill_proposal_gate'`).

- [ ] **Step 3: Implement `tldw_chatbook/Agents/skill_proposal_gate.py`**

Implement `NewSkillProposalGate` with canonical SHA-256 stamping, structured `render_skill_markdown()` synthesis, `looks_like_secret_value()` screening across `body` and all supporting files, case-folded duplicate checks, payload/count caps, per-run proposal budget (`MAX_PROPOSALS_PER_RUN = 3`), single-use stamp consumption, and posture-specific `next_step` receipt formatting.

- [ ] **Step 4: Run test to verify pass**

Run: `.venv/bin/pytest -q Tests/Agents/test_new_skill_proposal_gate.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Agents/skill_proposal_gate.py Tests/Agents/test_new_skill_proposal_gate.py
git commit -m "feat(agents): add NewSkillProposalGate with structured validation and single-use digest stamps"
```

---

### Task 5: Console Runtime Tool Wiring & Fail-Closed Boundaries

**Files:**
- Modify: `tldw_chatbook/Agents/agent_models.py:214-275` (`PROPOSE_NEW_SKILL_TOOL_NAME` + `RUNTIME_TOOL_NAMES`)
- Modify: `tldw_chatbook/Library/library_skills_state.py:44-156` (add `"propose_new_skill"` to `_SHADOWED_BUILTIN_NAMES`)
- Modify: `tldw_chatbook/Agents/tool_catalog.py:689-790` (`PROPOSE_NEW_SKILL_TOOL_SCHEMA`)
- Modify: `tldw_chatbook/Agents/first_request_schemas.py:55-145` (`propose_new_skill_enabled`)
- Modify: `tldw_chatbook/Agents/agent_runtime.py:505-525,1485-1590,3248-3335` (`LoopDeps.propose_new_skill`, `_dispatch_propose_new_skill`, `pure_runtime_tools`, fail-closed `review_hook_failed`)
- Modify: `tldw_chatbook/Agents/agent_service.py` (thread `propose_new_skill_tool` + `RunToolPolicy` / override narrowing)
- Modify: `tldw_chatbook/Agents/workflow_task_scope.py:850-870` (refuse `propose_new_skill`)
- Test: `Tests/Agents/test_propose_new_skill_runtime.py`

**Interfaces:**
- Consumes: Task 4's `NewSkillProposalGate`
- Produces: `PROPOSE_NEW_SKILL_TOOL_NAME`, `PROPOSE_NEW_SKILL_TOOL_SCHEMA`, `LoopDeps.propose_new_skill`, `propose_new_skill_enabled` flag on `build_first_request_schemas()`

- [ ] **Step 1: Write failing runtime & boundary tests in `Tests/Agents/test_propose_new_skill_runtime.py`**

```python
from tldw_chatbook.Agents.agent_models import (
    AGENT_KIND_PRIMARY,
    AGENT_KIND_SUBAGENT,
    PROPOSE_NEW_SKILL_TOOL_NAME,
    RUNTIME_TOOL_NAMES,
)
from tldw_chatbook.Library.library_skills_state import _SHADOWED_BUILTIN_NAMES


def test_propose_new_skill_registered_in_runtime_and_shadow_guards():
    assert PROPOSE_NEW_SKILL_TOOL_NAME == "propose_new_skill"
    assert PROPOSE_NEW_SKILL_TOOL_NAME in RUNTIME_TOOL_NAMES
    assert PROPOSE_NEW_SKILL_TOOL_NAME in _SHADOWED_BUILTIN_NAMES


def test_first_request_schemas_discloses_only_to_primary():
    from tldw_chatbook.Agents.first_request_schemas import build_first_request_schemas
    from tldw_chatbook.Agents.agent_models import AgentConfig

    plan_primary = build_first_request_schemas(
        config=AgentConfig(),
        system_prompt="",
        agent_kind=AGENT_KIND_PRIMARY,
        active=(),
        offer_find_load=False,
        agent_definitions=(),
        fleet_active=False,
        progress_available=False,
        reporting_available=False,
        peers_available=False,
        worktree_merge_enabled=False,
        spawn_override_enabled=False,
        spawn_override_targets=(),
        skill_file_enabled=False,
        install_skill_enabled=False,
        managed_skill_promotion_enabled=False,
        propose_new_skill_enabled=True,
        run_skill_script_enabled=False,
        fork_chat_enabled=False,
        new_chat_enabled=False,
        run_log_active=False,
        deferred_names=lambda: (),
    )
    assert any(s.name == PROPOSE_NEW_SKILL_TOOL_NAME for s in plan_primary.runtime_schemas)

    plan_sub = build_first_request_schemas(
        config=AgentConfig(),
        system_prompt="",
        agent_kind=AGENT_KIND_SUBAGENT,
        active=(),
        offer_find_load=False,
        agent_definitions=(),
        fleet_active=False,
        progress_available=False,
        reporting_available=False,
        peers_available=False,
        worktree_merge_enabled=False,
        spawn_override_enabled=False,
        spawn_override_targets=(),
        skill_file_enabled=False,
        install_skill_enabled=False,
        managed_skill_promotion_enabled=False,
        propose_new_skill_enabled=True,
        run_skill_script_enabled=False,
        fork_chat_enabled=False,
        new_chat_enabled=False,
        run_log_active=False,
        deferred_names=lambda: (),
    )
    assert all(s.name != PROPOSE_NEW_SKILL_TOOL_NAME for s in plan_sub.runtime_schemas)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest -q Tests/Agents/test_propose_new_skill_runtime.py`
Expected: FAIL (`ImportError: cannot import name 'PROPOSE_NEW_SKILL_TOOL_NAME'`).

- [ ] **Step 3: Wire constants, schema, disclosure, dispatch, fail-closed review-hook error refusal, `pure_runtime_tools`, `RunToolPolicy`, and `workflow_task_scope` refusal**

Update the 7 listed modules so `propose_new_skill` mirrors `prepare_managed_skill_promotion` while failing closed on `review_hook_failed` (recording `STEP_APPROVAL_DENIED`), workflow tasks, goal runs, ephemeral sessions, subagents, and `RunToolPolicy` denials.

- [ ] **Step 4: Run targeted tests + drift guard**

Run: `.venv/bin/pytest -q Tests/Agents/test_propose_new_skill_runtime.py Tests/Library/test_library_skills_state.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Agents/agent_models.py tldw_chatbook/Library/library_skills_state.py tldw_chatbook/Agents/tool_catalog.py tldw_chatbook/Agents/first_request_schemas.py tldw_chatbook/Agents/agent_runtime.py tldw_chatbook/Agents/agent_service.py tldw_chatbook/Agents/workflow_task_scope.py Tests/Agents/test_propose_new_skill_runtime.py
git commit -m "feat(agents): wire runtime:propose_new_skill schema, dispatch, and fail-closed boundaries"
```

---

### Task 6: Batch-Capped Review Hook & Multi-Line Approval Details Formatter

**Files:**
- Modify: `tldw_chatbook/Chat/console_interrupt_rounds.py:5353-5410`
- Modify: `tldw_chatbook/UI/Console_Modules/approval_details.py:32-94`
- Test: `Tests/Agents/test_new_skill_proposal_review_and_details.py`

**Interfaces:**
- Consumes: Task 4's `NewSkillProposalGate`
- Produces:
  - `build_new_skill_proposal_review_hook(gate, request_approvals, ...)`
  - Multi-line file block formatting in `iter_redacted_details()` when `arguments` carries `reason == "new_skill_proposal"` / `skill_name` + `files` list

- [ ] **Step 1: Write failing tests in `Tests/Agents/test_new_skill_proposal_review_and_details.py`**

```python
from tldw_chatbook.Agents.agent_models import ToolCall
from tldw_chatbook.Agents.run_context import CurrentRunActor, bind_run_actor
from tldw_chatbook.Agents.skill_proposal_gate import NewSkillProposalGate
from tldw_chatbook.UI.Console_Modules.approval_details import iter_redacted_details


def test_review_hook_caps_batch_to_one_proposal_per_turn():
    from tldw_chatbook.Chat.console_interrupt_rounds import (
        build_new_skill_proposal_review_hook,
    )

    seen_batches = []
    gate = NewSkillProposalGate()
    gate.bind_service(preflight=lambda _n: None, creator=lambda **kw: kw)
    hook = build_new_skill_proposal_review_hook(
        gate,
        lambda rows: (seen_batches.append(rows) or {rows[0].call_id: "approve_once"}),
        read_global_ToolReviewValue=lambda: object,
        read_global_USER_DENIED_REFUSAL=lambda: "User denied {name}.",
        read_global__review_decision=lambda row, dec, msg, **kw: (
            "proceed" if dec.get(row.call_id) == "approve_once" else msg
        ),
    )
    c1 = ToolCall("propose_new_skill", {"name": "one", "description": "d1", "body": "b1", "rationale": "r1"}, call_id="c1")
    c2 = ToolCall("propose_new_skill", {"name": "two", "description": "d2", "body": "b2", "rationale": "r2"}, call_id="c2")
    with bind_run_actor(CurrentRunActor(kind="primary", run_id="r1")):
        verdicts = hook([c1, c2], "r1")
    assert len(seen_batches) == 1 and len(seen_batches[0]) == 1
    assert verdicts["c1"] == "proceed"
    assert "one new skill proposal" in str(verdicts["c2"]).lower()


def test_iter_redacted_details_renders_multiline_skill_files_unredacted_for_token_filename():
    payload = {
        "skill_name": "fmt-skill",
        "description": "Formatter",
        "rationale": "Helpful",
        "files": [
            {"path": "SKILL.md", "bytes": 24, "sha256": "a" * 64, "runnable": False, "content": "---\nname: fmt-skill\n---\n"},
            {"path": "scripts/token_helper.py", "bytes": 22, "sha256": "b" * 64, "runnable": True, "runnability": "Runnable via /usr/bin/python3", "content": "line1 = 1\nline2 = 2\n"},
        ],
    }
    pages = list(iter_redacted_details([payload], page_chars=4096))
    full_text = "".join(p.text for p in pages)
    assert "=== scripts/token_helper.py" in full_text
    assert "line1 = 1\nline2 = 2" in full_text  # literal newlines, not escaped \\n
    assert "***" not in full_text  # filename containing "token" must not redact content
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest -q Tests/Agents/test_new_skill_proposal_review_and_details.py`
Expected: FAIL (`ImportError` on `build_new_skill_proposal_review_hook` and escaped `\n` in `iter_redacted_details`).

- [ ] **Step 3: Implement `build_new_skill_proposal_review_hook` and the multi-line `new_skill_proposal` formatter in `approval_details.py`**

In `console_interrupt_rounds.py`: implement `build_new_skill_proposal_review_hook` clearing `gate.clear(run_id)`, enforcing at most one eligible `propose_new_skill` call per batch, refusing pre-review failures without prompting, and refusing excess same-turn proposals immediately.
In `approval_details.py`: when an argument set contains `"skill_name"` and a list `"files"` of `{path, content, ...}` dicts, emit readable header metadata followed by `=== <path> (<bytes> bytes[, <runnability>]) ===\n<content>\n` blocks (still applying control/bidi sanitization and value-level redaction if any secret ever slipped through).

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest -q Tests/Agents/test_new_skill_proposal_review_and_details.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Chat/console_interrupt_rounds.py tldw_chatbook/UI/Console_Modules/approval_details.py Tests/Agents/test_new_skill_proposal_review_and_details.py
git commit -m "feat(console): add batch-capped new-skill review hook and multi-line approval details view"
```

---

### Task 7: Console Bridge Wiring & Library Deep-Link Handoff

**Files:**
- Modify: `tldw_chatbook/Chat/console_agent_reply.py:545-575,820-870`
- Modify: `tldw_chatbook/Chat/console_agent_preparation.py:70-90,565-590,760-780,2210-2220,2490-2505`
- Modify: `tldw_chatbook/Chat/console_agent_bridge.py:4905-4925,6165-6480`
- Modify: `tldw_chatbook/Chat/console_chat_controller.py` (hook wrapper + non-authorizing `open_library_skill_handoff(skill_name)` cue)
- Modify: `tldw_chatbook/UI/Screens/chat_screen.py` (wire handoff button/action to `switch_to_tab(TAB_LIBRARY, context={"destination": "skills", "skill_name": skill_name})`)
- Test: `Tests/Agents/test_propose_new_skill_end_to_end.py`

**Interfaces:**
- Consumes: Tasks 3, 4, 5, 6
- Produces: End-to-end Console `propose_new_skill` flow creating an untrusted local skill via `LocalSkillsService.create_skill(..., trust_approved=False)` and offering an interactive handoff to `TAB_LIBRARY` on that exact `skill_name`.

- [ ] **Step 1: Write failing end-to-end tests in `Tests/Agents/test_propose_new_skill_end_to_end.py`**

```python
import pytest


@pytest.mark.asyncio
async def test_console_propose_new_skill_e2e_creates_untrusted_and_cannot_run_same_turn(console_skill_proposal_harness):
    async with console_skill_proposal_harness(decision="approve_once") as (run_result, skills_service, handoffs):
        assert run_result.ok
        detail = await skills_service.get_skill("my-new-tool")
        assert detail["trust_blocked"] is True
        assert detail["supporting_files"]["scripts/tool.py"].startswith("#!/usr/bin/env python3")
        assert handoffs == [{"destination": "skills", "skill_name": "my-new-tool"}]


@pytest.mark.asyncio
async def test_console_propose_new_skill_e2e_deny_writes_nothing_and_counts_denial(console_skill_proposal_harness):
    async with console_skill_proposal_harness(decision="deny") as (run_result, skills_service, handoffs):
        with pytest.raises(Exception):
            await skills_service.get_skill("my-new-tool")
        assert handoffs == []
        assert run_result.denial_count >= 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest -q Tests/Agents/test_propose_new_skill_end_to_end.py`
Expected: FAIL (bridge does not wire `new_skill_proposal_gate` yet).

- [ ] **Step 3: Wire `NewSkillProposalGate` across `console_agent_reply.py`, `console_agent_preparation.py`, `console_agent_bridge.py`, `console_chat_controller.py`, and `chat_screen.py`**

- Gate creation in `console_agent_reply.py` on `self._skills_service is not None` (independent of `library_provider`), combined into `review_hook` via `build_combined_review_hook`.
- Bind preflight inspector (`skills.create.local`, `_owned_skill`, built-in & existing local records) + `create_skill(..., mode="local", trust_approved=False)` in `console_agent_preparation.py`, and unbind cleanly in `finally`.
- On successful creation, emit a structured handoff cue to `ChatScreen` that opens `TAB_LIBRARY` with `{"destination": "skills", "skill_name": skill_name}`.

- [ ] **Step 4: Run targeted tests + layer-direction check**

Run: `.venv/bin/pytest -q Tests/Agents/test_propose_new_skill_end_to_end.py Tests/Architecture/test_layer_direction.py`
Expected: PASS (zero new allowlist rows).

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Chat/console_agent_reply.py tldw_chatbook/Chat/console_agent_preparation.py tldw_chatbook/Chat/console_agent_bridge.py tldw_chatbook/Chat/console_chat_controller.py tldw_chatbook/UI/Screens/chat_screen.py Tests/Agents/test_propose_new_skill_end_to_end.py
git commit -m "feat(console): wire propose_new_skill through bridge and Library review handoff"
```

---

### Task 8: Architecture & User Guide Sync + Final Verification

**Files:**
- Modify: `Docs/Architecture/tool-catalog.md` (document `runtime:propose_new_skill` and ADR-376)
- Modify: `Docs/User_Guide/console/agent-runs-and-tools.md` (document proposing new skills & reviewing in Library)
- Modify: `Docs/User_Guide/library/skills.md` (or `Docs/User_Guide/library.md` — document inline script/supporting-file authoring & runnability hints)

**Interfaces:**
- Consumes: Tasks 1–7
- Produces: Living architecture doc + user guide parity + clean governance checks

- [ ] **Step 1: Update living docs**

Add concise, code-anchored sections for:
- `runtime:propose_new_skill` (ADR-376) in `Docs/Architecture/tool-catalog.md` under Runtime tools / Skills.
- Inline supporting-file/script authoring and runnability indicators in the Library Skills user guide.
- Proposing new skills from Console + Library trust handoff in `Docs/User_Guide/console/agent-runs-and-tools.md`.

- [ ] **Step 2: Run targeted verification suite across all touched areas**

Run:
```bash
.venv/bin/pytest -q \
  Tests/Skills/test_local_skills_bundle_io.py \
  Tests/Library/test_library_skills_state.py \
  Tests/UI/test_library_skills_bundle_authoring.py \
  Tests/Agents/test_new_skill_proposal_gate.py \
  Tests/Agents/test_propose_new_skill_runtime.py \
  Tests/Agents/test_new_skill_proposal_review_and_details.py \
  Tests/Agents/test_propose_new_skill_end_to_end.py \
  Tests/Architecture/test_layer_direction.py \
  Tests/UI/test_design_token_governance.py
```
Expected: All PASS.

- [ ] **Step 3: Commit**

```bash
git add Docs/Architecture/tool-catalog.md Docs/User_Guide/
git commit -m "docs(skills): document Library bundle authoring and Console propose_new_skill (ADR-376)"
```
