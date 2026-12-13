"""UI & controller tests for Library Skills inline supporting-file authoring and deep-linking."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.bootstrap_profile
from textual.widgets import Button, Input, Static, TextArea

from Tests.Skills.test_skills_library_flow import (
    _real_skills_scope_service,
    _real_trust_service,
    _real_uninitialized_trust_service,
    _wire_empty_non_skill_services,
)
from Tests.UI.test_library_shell import (
    LIBRARY_TEST_SIZE,
    LibraryHarness,
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from Tests.UI.test_library_skills_canvas import _build_test_app
from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_ROW_BROWSE_SKILLS,
    LIBRARY_ROW_CREATE_SKILL,
)
from tldw_chatbook.Skills_Interop.local_skills_service import LocalSkillsService
from tldw_chatbook.Skills_Interop.skill_trust_service import SkillTrustService
from tldw_chatbook.Skills_Interop.skill_trust_store import (
    FileSkillTrustGenerationMarkerStore,
    SkillTrustStore,
    default_trust_store_dir,
)
from tldw_chatbook.Skills_Interop.skills_scope_service import SkillsScopeService


def _build_skills_app(
    tmp_path: Path,
    *,
    trust_service: SkillTrustService | None = None,
    allow_untrusted: bool = True,
):
    local_service, scope_service = _real_skills_scope_service(
        tmp_path,
        trust_service=trust_service,
        allow_untrusted=allow_untrusted,
    )
    app = _build_test_app()
    app.app_config.setdefault("library", {})["skill_editor_mode"] = "basic"
    _wire_empty_non_skill_services(app)
    app.local_skills_service = local_service
    app.local_skill_trust_service = trust_service
    app.skills_scope_service = scope_service
    return app, local_service, scope_service


def _locked_trust_service(tmp_path: Path) -> SkillTrustService:
    """Create a bootstrapped trust service whose keys are locked (not in memory)."""
    setup = _real_trust_service(tmp_path)
    setup.bootstrap_trust()
    trust_dir = default_trust_store_dir(tmp_path)
    marker_path = trust_dir / "marker.json"
    return SkillTrustService(
        skills_dir=LocalSkillsService(store_dir=tmp_path).skills_dir,
        trust_store=SkillTrustStore(
            store_dir=trust_dir,
            marker_store=FileSkillTrustGenerationMarkerStore(
                marker_path, store_dir=trust_dir
            ),
        ),
    )


async def _open_skill_in_edit_mode(screen, pilot, skill_name: str) -> None:
    screen.query_one(f"#library-row-{LIBRARY_ROW_BROWSE_SKILLS}").press()
    await _wait_for_selector(screen, pilot, f"#library-skill-row-{skill_name}")
    screen.query_one(f"#library-skill-row-{skill_name}", Button).press()
    await _wait_for_condition(
        pilot,
        lambda: screen._skills_state.detail is not None
        and screen._skills_state.selected_skill_name == skill_name,
        message=f"Skill detail for {skill_name!r} did not load",
    )
    await _wait_for_selector(screen, pilot, "#library-skill-mode-edit")
    screen.query_one("#library-skill-mode-edit", Button).press()
    await _wait_for_selector(screen, pilot, "#library-skill-body")
    await _wait_for_condition(
        pilot,
        lambda: screen._skills_state.editor_armed,
        message="Skill editor did not arm",
    )


async def _wait_for_save_settle(screen, pilot) -> str:
    await _wait_for_condition(
        pilot,
        lambda: (
            not screen._skills_state.mutation_in_flight
            and bool(screen._skills_state.status)
            and screen._skills_state.editor_armed
        ),
        message=lambda: (
            "Skill save did not settle: "
            f"in_flight={screen._skills_state.mutation_in_flight!r}, "
            f"status={screen._skills_state.status!r}, "
            f"armed={screen._skills_state.editor_armed!r}, "
            f"dirty={screen._skills_state.dirty!r}, "
            f"selected={screen._skills_state.selected_skill_name!r}"
        ),
    )
    status_widget = await _wait_for_selector(screen, pilot, "#library-skill-save-status")
    return str(status_widget.renderable)


@pytest.mark.asyncio
async def test_create_skill_with_python_script_saves_atomically_and_shows_trust_cta(
    tmp_path: Path,
) -> None:
    trust_service = _real_trust_service(tmp_path)
    trust_service.bootstrap_trust()
    app, local_service, _scope = _build_skills_app(
        tmp_path, trust_service=trust_service, allow_untrusted=False
    )
    host = LibraryHarness(app)
    app.notify = host.notify

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one(f"#library-row-{LIBRARY_ROW_CREATE_SKILL}").press()
        await _wait_for_selector(screen, pilot, "#library-skill-name")
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.editor_armed,
            message="Create editor did not arm",
        )

        screen.query_one("#library-skill-name", Input).value = "csv-helper"
        screen.query_one("#library-skill-description", Input).value = "Parse CSV files"
        screen.query_one(
            "#library-skill-body", TextArea
        ).text = "Run scripts/tool.py on CSV input."
        await pilot.pause()

        screen.query_one("#library-skill-file-new-py", Button).press()
        await pilot.pause()

        file_editor = screen.query_one("#library-skill-file-editor", TextArea)
        assert file_editor.display is True
        assert (
            str(screen.query_one("#library-skill-file-editor-label", Static).renderable)
            != ""
        )
        assert "scripts/tool.py" in str(
            screen.query_one("#library-skill-file-editor-label", Static).renderable
        )
        file_editor.text = "#!/usr/bin/env python3\nprint('ok')\n"
        await pilot.pause()

        screen.query_one("#library-skill-save", Button).press()
        status_text = await _wait_for_save_settle(screen, pilot)

        assert (
            status_text
            == "Saved — review and approve in the Trust panel below before running."
        )
        detail = await local_service.get_skill("csv-helper")
        assert (
            detail["supporting_files"]["scripts/tool.py"]
            == "#!/usr/bin/env python3\nprint('ok')\n"
        )
        assert (local_service.skills_dir / "csv-helper" / "scripts" / "tool.py").exists()
        assert detail["trust_status"] == "quarantined_added"


@pytest.mark.asyncio
async def test_post_save_trust_cta_matches_uninitialized_and_locked_postures(
    tmp_path: Path,
) -> None:
    # 1. trust_uninitialized
    uninit_dir = tmp_path / "uninit"
    uninit_trust = _real_uninitialized_trust_service(uninit_dir)
    app1, _local1, _scope1 = _build_skills_app(
        uninit_dir, trust_service=uninit_trust, allow_untrusted=False
    )
    host1 = LibraryHarness(app1)
    app1.notify = host1.notify
    async with host1.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host1)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one(f"#library-row-{LIBRARY_ROW_CREATE_SKILL}").press()
        await _wait_for_selector(screen, pilot, "#library-skill-name")
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.editor_armed,
            message="Uninit create editor did not arm",
        )

        screen.query_one("#library-skill-name", Input).value = "uninit-skill"
        screen.query_one("#library-skill-description", Input).value = "First run"
        screen.query_one("#library-skill-body", TextArea).text = "Body."
        await pilot.pause()
        screen.query_one("#library-skill-save", Button).press()
        status_text = await _wait_for_save_settle(screen, pilot)
        assert status_text == "Saved — set up skill trust below before running."

    # 2. trust_locked
    locked_dir = tmp_path / "locked"
    locked_trust = _locked_trust_service(locked_dir)
    app2, _local2, _scope2 = _build_skills_app(
        locked_dir, trust_service=locked_trust, allow_untrusted=False
    )
    host2 = LibraryHarness(app2)
    app2.notify = host2.notify
    async with host2.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host2)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one(f"#library-row-{LIBRARY_ROW_CREATE_SKILL}").press()
        await _wait_for_selector(screen, pilot, "#library-skill-name")
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.editor_armed,
            message="Uninit create editor did not arm",
        )

        screen.query_one("#library-skill-name", Input).value = "locked-skill"
        screen.query_one("#library-skill-description", Input).value = "Locked store"
        screen.query_one("#library-skill-body", TextArea).text = "Body."
        await pilot.pause()
        screen.query_one("#library-skill-save", Button).press()
        status_text = await _wait_for_save_settle(screen, pilot)
        assert (
            status_text
            == "Saved — unlock skill trust below to review and approve."
        )


@pytest.mark.asyncio
async def test_edit_skill_file_switching_does_not_falsely_dirty_and_ctrl_s_preserves_binary(
    tmp_path: Path,
) -> None:
    app, local_service, _scope = _build_skills_app(tmp_path)
    await local_service.create_skill(
        name="seeded-skill",
        content="---\nname: seeded-skill\ndescription: Seeded\n---\nUse scripts.",
        supporting_files={
            "references/guide.md": "# Guide\n",
            "scripts/existing.py": "#!/usr/bin/env python3\nprint('v1')\n",
        },
    )
    blob = local_service.skills_dir / "seeded-skill" / "assets" / "blob.bin"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(b"\x00\x01\x02\xff")

    host = LibraryHarness(app)
    app.notify = host.notify

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skill_in_edit_mode(screen, pilot, "seeded-skill")

        assert screen._skills_state.dirty is False
        assert screen.query_one("#library-skill-file-editor", TextArea).display is False
        assert screen.query_one("#library-skill-file-remove", Button).disabled is True

        # Binary sibling is shown read-only inside #library-skill-files-list
        files_list = screen.query_one("#library-skill-files-list")
        static_texts = [
            str(s.renderable) for s in files_list.query(Static)
        ]
        assert any(
            "assets/blob.bin" in text and "binary — view-only" in text
            for text in static_texts
        )

        # Row 0 is references/guide.md, row 1 is scripts/existing.py (sorted)
        row0 = screen.query_one("#library-skill-file-row-0", Button)
        row1 = screen.query_one("#library-skill-file-row-1", Button)
        assert row0.file_path == "references/guide.md"
        assert row1.file_path == "scripts/existing.py"

        # Switching files never falsely marks dirty
        row0.press()
        await pilot.pause()
        assert screen._skills_state.dirty is False
        file_editor = screen.query_one("#library-skill-file-editor", TextArea)
        assert file_editor.display is True
        assert file_editor.text == "# Guide\n"

        screen.query_one("#library-skill-file-row-1", Button).press()
        await pilot.pause()
        assert screen._skills_state.dirty is False
        assert file_editor.text == "#!/usr/bin/env python3\nprint('v1')\n"

        # Edit inside #library-skill-file-editor and press ctrl+s while focused there
        file_editor.focus()
        file_editor.text = "#!/usr/bin/env python3\nprint('v2')\n"
        await pilot.pause()
        assert screen._skills_state.dirty is True

        await pilot.press("ctrl+s")
        await _wait_for_save_settle(screen, pilot)
        assert screen._skills_state.dirty is False

        detail = await local_service.get_skill("seeded-skill")
        assert (
            detail["supporting_files"]["scripts/existing.py"]
            == "#!/usr/bin/env python3\nprint('v2')\n"
        )
        assert detail["supporting_files"]["references/guide.md"] == "# Guide\n"
        assert any(f["path"] == "assets/blob.bin" for f in detail["bundle_files"])
        assert blob.read_bytes() == b"\x00\x01\x02\xff"


@pytest.mark.asyncio
async def test_add_invalid_and_case_colliding_paths_show_inline_hint_without_crashing(
    tmp_path: Path,
) -> None:
    app, local_service, _scope = _build_skills_app(tmp_path)
    await local_service.create_skill(
        name="validate-skill",
        content="---\nname: validate-skill\ndescription: Validate\n---\nBody.",
        supporting_files={"scripts/existing.py": "print(1)\n"},
    )
    host = LibraryHarness(app)
    app.notify = host.notify

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skill_in_edit_mode(screen, pilot, "validate-skill")

        path_input = screen.query_one("#library-skill-file-path-input", Input)
        add_btn = screen.query_one("#library-skill-file-add", Button)
        hint = screen.query_one("#library-skill-file-hint", Static)

        # Invalid traversal path
        path_input.value = "../escape.py"
        add_btn.press()
        await pilot.pause()
        assert str(hint.renderable).strip() != ""
        assert screen._skills_state.dirty is False

        # Case-colliding path
        path_input.value = "SCRIPTS/Existing.PY"
        add_btn.press()
        await pilot.pause()
        assert "collides" in str(hint.renderable).lower()
        assert screen._skills_state.dirty is False

        # Valid custom file path
        path_input.value = "references/api.md"
        add_btn.press()
        await pilot.pause()
        assert screen._skills_state.dirty is True
        assert path_input.value == ""
        assert screen.query_one("#library-skill-file-editor", TextArea).display is True

        # + Shell script starter
        screen.query_one("#library-skill-file-new-sh", Button).press()
        await pilot.pause()
        assert "scripts/tool.sh" in str(
            screen.query_one("#library-skill-file-editor-label", Static).renderable
        )
        assert "#!/bin/sh" in screen.query_one("#library-skill-file-editor", TextArea).text


@pytest.mark.asyncio
async def test_delete_file_staged_and_discard_and_conflict_reload_reset_draft(
    tmp_path: Path,
) -> None:
    app, local_service, _scope = _build_skills_app(tmp_path)
    await local_service.create_skill(
        name="delete-skill",
        content="---\nname: delete-skill\ndescription: Delete test\n---\nBody.",
        supporting_files={
            "references/keep.md": "keep\n",
            "scripts/drop.py": "print('bye')\n",
        },
    )
    host = LibraryHarness(app)
    app.notify = host.notify

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skill_in_edit_mode(screen, pilot, "delete-skill")

        # Select scripts/drop.py (index 1) and remove it
        screen.query_one("#library-skill-file-row-1", Button).press()
        await pilot.pause()
        remove_btn = screen.query_one("#library-skill-file-remove", Button)
        assert remove_btn.disabled is False
        remove_btn.press()
        await pilot.pause()

        assert screen._skills_state.dirty is True
        files_list = screen.query_one("#library-skill-files-list")
        assert any(
            "scripts/drop.py (will be deleted on save)" in str(s.renderable)
            for s in files_list.query(Static)
        )

        # Save -> deleted from disk
        screen.query_one("#library-skill-save", Button).press()
        await _wait_for_save_settle(screen, pilot)
        detail = await local_service.get_skill("delete-skill")
        assert "scripts/drop.py" not in detail["supporting_files"]
        assert "references/keep.md" in detail["supporting_files"]
        assert not (local_service.skills_dir / "delete-skill" / "scripts").exists()

        # Edit keep.md -> Discard resets _library_skill_file_draft
        screen.query_one("#library-skill-file-row-0", Button).press()
        await pilot.pause()
        screen.query_one("#library-skill-file-editor", TextArea).text = "discard me\n"
        await pilot.pause()
        assert screen._skills_state.dirty is True

        screen.query_one("#library-skill-discard", Button).press()
        await pilot.pause()
        assert screen._skills_state.file_draft is None
        assert screen._skills_state.dirty is False

        # Re-open, stage an edit, cause external version bump -> Conflict Reload resets draft
        await _open_skill_in_edit_mode(screen, pilot, "delete-skill")
        screen.query_one("#library-skill-file-row-0", Button).press()
        await pilot.pause()
        screen.query_one("#library-skill-file-editor", TextArea).text = "conflicting edit\n"
        await pilot.pause()

        # External update bumps version
        await local_service.update_skill(
            "delete-skill",
            content="---\nname: delete-skill\ndescription: External update\n---\nBody.",
            supporting_files={"references/keep.md": "external keep\n"},
        )
        screen.query_one("#library-skill-save", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.conflict is True
            and not screen._skills_state.mutation_in_flight,
            message="Conflict banner did not appear",
        )
        screen.query_one("#library-skill-conflict-reload", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: (
                not screen._skills_state.conflict
                and not screen._skills_state.dirty
                and screen._skills_state.editor_state is not None
                and screen._skills_state.editor_state.description == "External update"
            ),
            message="Conflict reload did not refresh skill",
        )
        assert (
            screen._skills_state.file_draft.staged_contents["references/keep.md"]
            == "external keep\n"
        )


@pytest.mark.asyncio
async def test_library_navigation_context_deep_links_to_specific_skill(
    tmp_path: Path,
) -> None:
    app, local_service, _scope = _build_skills_app(tmp_path)
    await local_service.create_skill(
        name="handoff-skill",
        content="---\nname: handoff-skill\ndescription: From console\n---\nInstructions.",
        supporting_files={"scripts/tool.py": "print('hi')\n"},
    )
    await local_service.create_skill(
        name="other-skill",
        content="---\nname: other-skill\ndescription: Other\n---\nOther body.",
    )
    host = LibraryHarness(app)
    app.notify = host.notify

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)

        screen.apply_navigation_context(
            {"destination": "skills", "skill_name": "handoff-skill"}
        )
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._skills_state.selected_skill_name == "handoff-skill"
                and screen._skills_state.editor_state is not None
                and screen._skills_state.editor_state.name == "handoff-skill"
                and screen._skills_state.editor_armed
            ),
            message="Deep-link did not open handoff-skill editor",
        )
        assert screen.query_one("#library-skill-name", Input).value == "handoff-skill"
        assert screen.query_one("#library-skill-file-row-0", Button).file_path == (
            "scripts/tool.py"
        )

        # Dirty-editor exit guard: dirty edit vetoes deep-link to another skill
        screen.query_one("#library-skill-description", Input).value = "Unsaved edit"
        await pilot.pause()
        assert screen._skills_state.dirty is True

        screen.apply_navigation_context(
            {"destination": "skills", "skill_name": "other-skill"}
        )
        await pilot.pause()
        await pilot.pause()
        assert screen._skills_state.selected_skill_name == "handoff-skill"
        assert screen.query_one("#library-skill-name", Input).value == "handoff-skill"


@pytest.mark.asyncio
async def test_supporting_file_edits_typed_during_in_flight_save_are_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    app, local_service, _scope = _build_skills_app(tmp_path)
    await local_service.create_skill(
        name="inflight-files",
        content="---\nname: inflight-files\ndescription: Inflight\n---\nBody.",
        supporting_files={"scripts/tool.py": "print('v1')\n"},
    )
    entered, release = threading.Event(), threading.Event()
    orig_update = local_service.update_skill

    async def held_update(*args, **kwargs):
        entered.set()
        await asyncio.to_thread(release.wait, 10)
        return await orig_update(*args, **kwargs)

    monkeypatch.setattr(local_service, "update_skill", held_update)
    host = LibraryHarness(app)
    app.notify = host.notify

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skill_in_edit_mode(screen, pilot, "inflight-files")

        screen.query_one("#library-skill-file-row-0", Button).press()
        await pilot.pause()
        file_editor = screen.query_one("#library-skill-file-editor", TextArea)
        file_editor.text = "print('v2')\n"
        await pilot.pause()

        screen.query_one("#library-skill-save", Button).press()
        await _wait_for_condition(
            pilot, entered.is_set, message="In-flight save did not start"
        )
        try:
            file_editor.text = "print('v3-while-saving')\n"
            await pilot.pause()
        finally:
            release.set()

        await _wait_for_condition(
            pilot,
            lambda: not screen._skills_state.mutation_in_flight,
            message="In-flight save did not finish",
        )
        assert screen._skills_state.dirty is True
        assert file_editor.text == "print('v3-while-saving')\n"
        assert (
            screen._skills_state.file_draft.staged_contents["scripts/tool.py"]
            == "print('v3-while-saving')\n"
        )
        assert (await local_service.get_skill("inflight-files"))["supporting_files"][
            "scripts/tool.py"
        ] == "print('v2')\n"

        # A second save commits the preserved v3 edit cleanly
        monkeypatch.setattr(local_service, "update_skill", orig_update)
        save_btn = await _wait_for_selector(screen, pilot, "#library-skill-save")
        save_btn.press()
        await _wait_for_condition(
            pilot,
            lambda: (
                not screen._skills_state.mutation_in_flight
                and not screen._skills_state.dirty
            ),
            message="Second save did not settle",
        )
        assert (await local_service.get_skill("inflight-files"))["supporting_files"][
            "scripts/tool.py"
        ] == "print('v3-while-saving')\n"


@pytest.mark.asyncio
async def test_create_mode_supporting_file_edits_during_in_flight_save_survive_recompose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    app, local_service, _scope = _build_skills_app(tmp_path)
    entered, release = threading.Event(), threading.Event()
    orig_create = local_service.create_skill

    async def held_create(*args, **kwargs):
        entered.set()
        await asyncio.to_thread(release.wait, 10)
        return await orig_create(*args, **kwargs)

    monkeypatch.setattr(local_service, "create_skill", held_create)
    host = LibraryHarness(app)
    app.notify = host.notify

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one(f"#library-row-{LIBRARY_ROW_CREATE_SKILL}").press()
        await _wait_for_selector(screen, pilot, "#library-skill-name")
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.editor_armed,
            message="Create editor did not arm",
        )

        screen.query_one("#library-skill-name", Input).value = "create-inflight"
        screen.query_one("#library-skill-description", Input).value = "Create race"
        screen.query_one("#library-skill-body", TextArea).text = "Use tool.py."
        await pilot.pause()

        screen.query_one("#library-skill-file-new-py", Button).press()
        await pilot.pause()
        file_editor = screen.query_one("#library-skill-file-editor", TextArea)
        file_editor.text = "print('v1-create')\n"
        await pilot.pause()

        screen.query_one("#library-skill-save", Button).press()
        await _wait_for_condition(
            pilot, entered.is_set, message="Create save did not start"
        )
        try:
            file_editor.text = "print('v2-in-flight-create')\n"
            await pilot.pause()
        finally:
            release.set()

        await _wait_for_condition(
            pilot,
            lambda: (
                not screen._skills_state.mutation_in_flight
                and screen._skills_state.selected_skill_name == "create-inflight"
                and screen._skills_state.editor_armed
            ),
            message="Create save and post-create recompose did not settle",
        )
        recomposed_editor = await _wait_for_selector(
            screen, pilot, "#library-skill-file-editor"
        )
        assert screen._skills_state.dirty is True
        assert recomposed_editor.display is True
        assert recomposed_editor.text == "print('v2-in-flight-create')\n"
        assert (
            screen._skills_state.file_draft.staged_contents["scripts/tool.py"]
            == "print('v2-in-flight-create')\n"
        )
        assert (
            str(screen.query_one("#library-skill-save-status", Static).renderable)
            == "Saved earlier changes. Newer edits are still unsaved."
        )
        assert (await local_service.get_skill("create-inflight"))["supporting_files"][
            "scripts/tool.py"
        ] == "print('v1-create')\n"

        # A follow-up save commits the preserved in-flight edit
        screen.query_one("#library-skill-save", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: (
                not screen._skills_state.mutation_in_flight
                and not screen._skills_state.dirty
            ),
            message="Follow-up save after create race did not settle",
        )
        assert (await local_service.get_skill("create-inflight"))["supporting_files"][
            "scripts/tool.py"
        ] == "print('v2-in-flight-create')\n"


@pytest.mark.asyncio
async def test_escape_from_supporting_file_editor_respects_dirty_state_guard(
    tmp_path: Path,
) -> None:
    app, local_service, _scope = _build_skills_app(tmp_path)
    await local_service.create_skill(
        name="escape-guard-skill",
        content="---\nname: escape-guard-skill\ndescription: Escape guard\n---\nBody.",
        supporting_files={"scripts/tool.py": "print('orig')\n"},
    )
    host = LibraryHarness(app)
    app.notify = host.notify

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skill_in_edit_mode(screen, pilot, "escape-guard-skill")

        screen.query_one("#library-skill-file-row-0", Button).press()
        await pilot.pause()
        file_editor = screen.query_one("#library-skill-file-editor", TextArea)
        file_editor.focus()
        file_editor.text = "print('unsaved-change')\n"
        await pilot.pause()
        assert screen._skills_state.dirty is True
        assert screen.focused is file_editor

        await pilot.press("escape")
        await pilot.pause()

        assert screen._skills_state.view == "editor"
        assert screen._skills_state.dirty is True
        assert file_editor.text == "print('unsaved-change')\n"
        assert (
            screen._skills_state.file_draft.staged_contents["scripts/tool.py"]
            == "print('unsaved-change')\n"
        )
        assert (await local_service.get_skill("escape-guard-skill"))[
            "supporting_files"
        ]["scripts/tool.py"] == "print('orig')\n"


@pytest.mark.asyncio
async def test_deep_link_untrusted_skill_lands_in_trust_mode_and_post_save_cta_switches_to_trust(
    tmp_path: Path,
) -> None:
    trust_service = _real_trust_service(tmp_path)
    trust_service.bootstrap_trust()
    app, local_service, _scope = _build_skills_app(
        tmp_path, trust_service=trust_service, allow_untrusted=False
    )
    await local_service.create_skill(
        name="proposed-skill",
        content="---\nname: proposed-skill\ndescription: Untrusted proposal\n---\nBody.",
        supporting_files={"scripts/check.py": "print('hi')\n"},
        trust_approved=False,
    )
    host = LibraryHarness(app)
    app.notify = host.notify

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)

        # Deep-linking to an untrusted skill lands in Trust mode with Review enabled.
        screen.apply_navigation_context(
            {"destination": "skills", "skill_name": "proposed-skill"}
        )
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._skills_state.selected_skill_name == "proposed-skill"
                and screen._skills_state.editor_state is not None
                and screen._skills_state.reader_mode == "trust"
            ),
            message="Untrusted deep-link did not land on Trust tab",
        )
        await _wait_for_selector(screen, pilot, "#library-skill-trust-region")
        review_btn = screen.query_one("#library-skill-trust-review", Button)
        assert review_btn.disabled is False

        # Files mode copy tells users text files/scripts are authored in Edit mode.
        screen.query_one("#library-skill-mode-files", Button).press()
        await _wait_for_selector(screen, pilot, "#library-skill-files-region")
        files_copy = str(
            screen.query_one("#library-skill-files-read-only", Static).renderable
        )
        assert "Edit mode" in files_copy
        assert "binary" in files_copy.lower()

        # In Edit mode, post-save Trust CTA button is visible and opens Trust tab directly.
        screen.query_one("#library-skill-mode-edit", Button).press()
        await _wait_for_selector(screen, pilot, "#library-skill-open-trust")
        open_trust_btn = screen.query_one("#library-skill-open-trust", Button)
        assert open_trust_btn.display is True
        open_trust_btn.press()
        await _wait_for_selector(screen, pilot, "#library-skill-trust-region")
        assert screen._skills_state.reader_mode == "trust"


@pytest.mark.asyncio
async def test_concurrent_supporting_file_sync_serializes_without_duplicate_ids_and_defers_suppress_clear(
    tmp_path: Path,
) -> None:
    app, local_service, _scope = _build_skills_app(tmp_path)
    await local_service.create_skill(
        name="race-skill",
        content="---\nname: race-skill\ndescription: Race test\n---\nBody.",
        supporting_files={
            "references/a.md": "alpha\n",
            "references/b.md": "beta\n",
        },
    )
    host = LibraryHarness(app)
    app.notify = host.notify

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skill_in_edit_mode(screen, pilot, "race-skill")

        from tldw_chatbook.Library.library_skills_state import (
            stage_select_supporting_file,
        )

        draft = screen._skills_state.file_draft
        assert draft is not None
        draft_a = stage_select_supporting_file(draft, "references/a.md")
        draft_b = stage_select_supporting_file(draft, "references/b.md")
        canvas = screen._skills_controller._library_skill_file_editor_canvas()
        assert canvas is not None

        # Concurrent sync calls must serialize cleanly without DuplicateIds.
        await asyncio.gather(
            canvas.sync_supporting_files_ui(draft_a),
            canvas.sync_supporting_files_ui(draft_b),
            canvas.sync_supporting_files_ui(draft_a),
        )
        rows = list(screen.query(".library-skill-file-row"))
        assert len(rows) == 2

        # Controller sync keeps suppress flag True until after_refresh settles.
        await screen._skills_controller._sync_library_skill_supporting_files_ui(draft_b)
        assert screen._skills_state.file_editor_suppress is True
        await pilot.pause()
        assert screen._skills_state.file_editor_suppress is False
        assert screen._skills_state.dirty is False


@pytest.mark.asyncio
async def test_ctrl_s_target_and_footer_chip_gate_on_edit_mode_and_mutation_in_flight_blocks_tab_switch(
    tmp_path: Path,
) -> None:
    trust_service = _real_trust_service(tmp_path)
    trust_service.bootstrap_trust()
    app, local_service, _scope = _build_skills_app(
        tmp_path, trust_service=trust_service, allow_untrusted=False
    )
    await local_service.create_skill(
        name="tab-guard-skill",
        content="---\nname: tab-guard-skill\ndescription: Guard test\n---\nBody.",
        trust_approved=False,
    )
    host = LibraryHarness(app)
    app.notify = host.notify

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus

        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skill_in_edit_mode(screen, pilot, "tab-guard-skill")

        desc_input = screen.query_one("#library-skill-description", Input)
        desc_input.focus()
        desc_input.value = "Edited description"
        await pilot.pause()

        footer = screen.query_one(AppFooterStatus)
        assert screen._skills_state.dirty is True
        assert screen._skills_state.reader_mode == "edit"
        assert screen._library_editor_save_target() == "skill"
        assert screen._library_ctrl_s_chip("skill") == (("ctrl+s", "save skill"),)
        assert "ctrl+s" in footer.shortcut_text

        # While mutation_in_flight is True, switching reader mode is ignored.
        screen._skills_state.mutation_in_flight = True
        try:
            screen.query_one("#library-skill-mode-trust", Button).press()
            await pilot.pause()
            assert screen._skills_state.reader_mode == "edit"
        finally:
            screen._skills_state.mutation_in_flight = False

        # Switching a dirty untrusted skill from Edit to Trust hides Ctrl+S target/chip.
        open_trust_btn = screen.query_one("#library-skill-open-trust", Button)
        assert open_trust_btn.display is True
        open_trust_btn.press()
        await _wait_for_selector(screen, pilot, "#library-skill-trust-region")
        await pilot.pause()

        assert screen._skills_state.reader_mode == "trust"
        assert screen._library_editor_save_target() is None
        assert screen._library_ctrl_s_chip("skill") == ()
        assert not any(
            key == "ctrl+s"
            for key, _ in screen._library_footer_shortcuts_for_current_state()
        )
        assert "ctrl+s" not in footer.shortcut_text

        # Switching back to Edit restores Ctrl+S target and footer chip.
        edit_tab_btn = screen.query_one("#library-skill-mode-edit", Button)
        edit_tab_btn.focus()
        edit_tab_btn.press()
        await _wait_for_selector(screen, pilot, "#library-skill-body")
        await pilot.pause()

        assert screen._skills_state.reader_mode == "edit"
        assert screen._library_editor_save_target() == "skill"
        assert screen._library_ctrl_s_chip("skill") == (("ctrl+s", "save skill"),)
        assert any(
            key == "ctrl+s"
            for key, _ in screen._library_footer_shortcuts_for_current_state()
        )
        assert "ctrl+s" in footer.shortcut_text


@pytest.mark.asyncio
async def test_skill_name_deep_link_missing_shows_retry_and_recovers(
    tmp_path: Path,
) -> None:
    app, local_service, _scope = _build_skills_app(tmp_path)
    await local_service.create_skill(
        name="existing-skill",
        content="---\nname: existing-skill\ndescription: Existing\n---\nBody.",
    )
    host = LibraryHarness(app)
    app.notify = host.notify

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)

        # Deep-linking to a missing skill surfaces the scoped retry error state.
        screen.apply_navigation_context(
            {"destination": "skills", "skill_name": "missing-skill"}
        )
        retry_btn = await _wait_for_selector(screen, pilot, "#library-skill-detail-retry")
        assert screen._skills_state.selected_skill_name == "missing-skill"
        assert screen._skills_state.detail_retryable is True
        assert bool(screen._skills_state.detail_error)

        # Creating the skill and pressing Retry recovers into the loaded editor.
        await local_service.create_skill(
            name="missing-skill",
            content="---\nname: missing-skill\ndescription: Recovered\n---\nRecovered body.",
        )
        retry_btn.press()
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._skills_state.selected_skill_name == "missing-skill"
                and screen._skills_state.editor_state is not None
                and screen._skills_state.editor_state.name == "missing-skill"
                and not screen._skills_state.detail_retryable
                and screen._skills_state.editor_armed
            ),
            message="Retry did not recover missing deep-linked skill",
        )

        # Dirty-editor deep-link veto keeps the edited skill open.
        screen.query_one("#library-skill-description", Input).value = "Unsaved edit"
        await pilot.pause()
        assert screen._skills_state.dirty is True

        screen.apply_navigation_context(
            {"destination": "skills", "skill_name": "existing-skill"}
        )
        await pilot.pause()
        await pilot.pause()
        assert screen._skills_state.selected_skill_name == "missing-skill"
        assert screen._skills_state.editor_state.name == "missing-skill"
