"""Pasted pack paths reach real validation and publication without changing authority."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from Tests.Persona_Visual.test_persona_visual_importer import (
    _archive_payloads,
    _write_archive,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Persona_Buddy.controller import PersonaBuddyController
from tldw_chatbook.Persona_Buddy.library import BuddyLibrary
from tldw_chatbook.Persona_Buddy.preferences import (
    BuddySelection,
    PersonaBuddyPreferences,
)
from tldw_chatbook.Persona_Visual import publication
from tldw_chatbook.UI.Navigation.buddy_management import BuddyManagementCoordinator
from tldw_chatbook.Widgets.Persona_Widgets.buddy_management_modal import (
    BuddyManagementChoice,
)


@pytest.fixture
def imports(tmp_path, monkeypatch):
    from tldw_chatbook import config

    profile = tmp_path / "profile"
    profile.mkdir(mode=0o700)
    db = CharactersRAGDB(tmp_path / "buddy.db", "buddy-import-input")
    library = BuddyLibrary(db, profile)
    previous = PersonaBuddyPreferences(selection=BuddySelection("previous"))
    controller = PersonaBuddyController(preferences=previous)
    manager = BuddyManagementCoordinator(
        SimpleNamespace(app_config={}, console_runtime=None),
        controller=controller,
        library=library,
    )
    archive = _write_archive(
        tmp_path / "my buddy.tldw-persona-vpack", _archive_payloads()
    )
    monkeypatch.setattr(config, "save_settings_to_cli_config", lambda _: True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    try:
        yield manager, archive, previous
    finally:
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "style", ["absolute", "home", "home-double-slash", "single-quoted", "double-quoted"]
)
async def test_pasted_path_imports_independent_artwork(imports, style):
    manager, archive, _ = imports
    entered = {
        "absolute": str(archive),
        "home": "~/" + archive.name,
        "home-double-slash": "~//" + archive.name,
        "single-quoted": "'" + str(archive) + "'",
        "double-quoted": '"~/' + archive.name + '"',
    }[style]
    await manager.apply_choice(BuddyManagementChoice(import_path=entered))
    selected = manager.controller.current_preferences().selection.buddy_id
    assert selected != "previous"
    assert len(manager.library.list_buddies()) == 1
    assert manager.library.get_graph(selected).identity.persona_id is None
    assert manager.library.resolve_preview(selected).reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_style", ["absolute", "home", "double-quoted-home"])
async def test_equivalent_retry_paths_reuse_installed_buddy_after_save_failure(
    imports, monkeypatch, retry_style
):
    from tldw_chatbook import config

    manager, archive, previous = imports
    cached_imports = {}
    monkeypatch.setattr(config, "save_settings_to_cli_config", lambda _: False)
    with pytest.raises(ValueError, match="Could not save Buddy settings") as failed:
        await manager.apply_choice(
            BuddyManagementChoice(import_path="'" + str(archive) + "'"),
            expected_revision=0,
            imports=cached_imports,
        )
    assert "Buddy was installed" in str(failed.value)
    assert "previous settings" in str(failed.value)
    assert "Retry Apply" in str(failed.value)
    assert "reopen" in str(failed.value)
    installed = manager.library.list_buddies()
    assert len(installed) == 1
    assert manager.controller.current_preferences() == previous
    retry_path = {
        "absolute": str(archive),
        "home": "~/" + archive.name,
        "double-quoted-home": '"~/' + archive.name + '"',
    }[retry_style]
    monkeypatch.setattr(config, "save_settings_to_cli_config", lambda _: True)
    await manager.apply_choice(
        BuddyManagementChoice(import_path=retry_path),
        expected_revision=failed.value.buddy_retry_revision,
        imports=cached_imports,
    )
    assert manager.library.list_buddies() == installed
    assert manager.controller.current_preferences().selection == BuddySelection(
        installed[0].id
    )
    assert cached_imports == {str(archive): installed[0].id}


@pytest.mark.parametrize(
    "value", [None, 7, b"pack.zip", [], {"path": "private-input"}, "x" * 4097]
)
def test_shared_import_path_boundary_rejects_invalid_values_without_echoing_them(value):
    from tldw_chatbook.Utils.input_validation import validate_buddy_import_path

    with pytest.raises(ValueError) as failed:
        validate_buddy_import_path(value)
    assert str(failed.value) == "Check the path. Enter a local Buddy pack filename."


def test_shared_import_path_key_keeps_a_link_distinct_from_its_target(imports):
    from tldw_chatbook.Utils.input_validation import validate_buddy_import_path

    _, archive, _ = imports
    link = archive.with_name("linked.zip")
    link.symlink_to(archive)
    assert validate_buddy_import_path('"~/' + link.name + '"') == str(link)
    assert validate_buddy_import_path(str(link)) != validate_buddy_import_path(
        str(archive)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("missing", "not found"),
        ("directory", "regular file"),
        ("symlink", "regular file"),
        ("html", "Download raw file"),
        ("relative", "absolute path"),
        ("url", "Download the pack"),
        ("unsafe", "Check the path"),
    ],
)
async def test_bad_input_explains_recovery_and_retains_selection(
    imports, kind, message
):
    manager, archive, previous = imports
    if kind == "symlink":
        link = archive.with_name("linked.zip")
        link.symlink_to(archive)
        entered = str(link)
    elif kind == "html":
        archive.write_text("<!doctype html><title>GitHub file page</title>")
        entered = str(archive)
    else:
        entered = {
            "missing": str(archive.with_name("missing.zip")),
            "directory": str(archive.parent),
            "relative": archive.name,
            "url": "https://github.com/example/buddy.zip",
            "unsafe": str(archive) + "\x00",
        }[kind]
    with pytest.raises(ValueError, match=message) as failed:
        await manager.apply_choice(BuddyManagementChoice(import_path=entered))
    assert str(archive.parent) not in str(failed.value)
    assert manager.controller.current_preferences() == previous
    assert manager.library.list_buddies() == ()


@pytest.mark.asyncio
async def test_install_failure_identifies_storage_and_retains_selection(
    imports, monkeypatch
):
    manager, archive, previous = imports

    def fail_publish(_):
        raise OSError("private profile path must not reach the UI")

    monkeypatch.setattr(manager.library, "publish_review", fail_publish)
    with pytest.raises(ValueError, match="profile storage") as failed:
        await manager.apply_choice(BuddyManagementChoice(import_path=str(archive)))
    assert "private profile path" not in str(failed.value)
    assert manager.controller.current_preferences() == previous


@pytest.mark.asyncio
async def test_unreadable_file_is_not_reported_as_an_invalid_pack(imports, monkeypatch):
    from tldw_chatbook.Persona_Visual import importer

    manager, archive, previous = imports
    original_open = importer.os.open

    def deny_archive(path, *args, **kwargs):
        if path == archive:
            raise PermissionError("private filename must not reach the UI")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(importer.os, "open", deny_archive)
    with pytest.raises(ValueError, match="file access permissions") as failed:
        await manager.apply_choice(BuddyManagementChoice(import_path=str(archive)))
    assert "private filename" not in str(failed.value)
    assert manager.controller.current_preferences() == previous
    assert manager.library.list_buddies() == ()


@pytest.mark.asyncio
async def test_review_cannot_hide_a_concurrent_settings_change(imports, monkeypatch):
    manager, archive, _ = imports
    review_archive = manager.library.review_archive

    def change_while_reviewing(path):
        review = review_archive(path)
        manager.controller.apply_preferences_patch(selection=BuddySelection("newer"))
        return review

    monkeypatch.setattr(manager.library, "review_archive", change_while_reviewing)
    with pytest.raises(ValueError, match="changed elsewhere"):
        await manager.apply_choice(
            BuddyManagementChoice(import_path=str(archive)), expected_revision=0
        )
    assert manager.controller.current_preferences().selection == BuddySelection("newer")
    assert manager.library.list_buddies() == ()


@pytest.mark.asyncio
async def test_changed_archive_is_not_reported_as_storage_failure(imports, monkeypatch):
    manager, archive, previous = imports
    review_archive = manager.library.review_archive

    def replace_after_review(path):
        review = review_archive(path)
        archive.write_bytes(b"replacement content")
        return review

    monkeypatch.setattr(manager.library, "review_archive", replace_after_review)
    with pytest.raises(ValueError, match="changed during import") as failed:
        await manager.apply_choice(BuddyManagementChoice(import_path=str(archive)))
    assert "fresh review" in str(failed.value)
    assert manager.controller.current_preferences() == previous
    assert manager.library.list_buddies() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("category", "message"),
    [("unsupported", "unsupported format"), ("stale", "changed during import")],
)
async def test_review_category_provides_safe_recovery(
    imports, monkeypatch, category, message
):
    from tldw_chatbook.Persona_Visual.importer import PersonaVisualImportError

    manager, archive, previous = imports

    def fail_review(_):
        raise PersonaVisualImportError("persona_visual_import_" + category)

    monkeypatch.setattr(manager.library, "review_archive", fail_review)
    with pytest.raises(ValueError, match=message) as failed:
        await manager.apply_choice(BuddyManagementChoice(import_path=str(archive)))
    assert "persona_visual_import_" not in str(failed.value)
    assert manager.controller.current_preferences() == previous


@pytest.mark.asyncio
async def test_modal_can_recover_from_a_missing_file_and_import_the_pasted_path(
    imports,
    monkeypatch,
):
    import asyncio

    from textual.widgets import Button, Input

    from Tests.Backup_Recovery.test_finite_db_retirement import worker_leases
    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Widgets.Persona_Widgets.buddy_management_modal import (
        BuddyManagementModal,
    )

    manager, archive, previous = imports
    app = App()
    async with app.run_test(size=(100, 40)) as pilot:
        modal = BuddyManagementModal(
            initial=BuddyManagementChoice(import_path="~/missing.zip"),
            apply=manager.apply_choice,
        )
        commit_workers = asyncio.Queue()
        run_worker = modal.run_worker

        def observe_worker(work, **kwargs):
            worker = run_worker(work, **kwargs)
            if kwargs.get("group") == "buddy-management-commit":
                commit_workers.put_nowait(worker)
            return worker

        monkeypatch.setattr(modal, "run_worker", observe_worker)
        app.push_screen(modal)
        await pilot.pause()
        apply_button = modal.query_one("#buddy-apply", Button)

        async def submit():
            apply_button.press()
            worker = await asyncio.wait_for(commit_workers.get(), timeout=5)
            await asyncio.wait_for(worker.wait(), timeout=30)
            await pilot.pause()

        await submit()
        assert "not found" in str(modal.query_one("#buddy-import-error").render())
        assert app.screen is modal
        assert not apply_button.disabled
        assert manager.controller.current_preferences() == previous
        modal.query_one("#buddy-import", Input).value = '"~/' + archive.name + '"'
        await submit()
        assert app.screen is not modal
        assert len(manager.library.list_buddies()) == 1
        assert manager.controller.current_preferences().selection != previous.selection
        assert not worker_leases(manager.library.db)


@pytest.mark.skipif(
    not publication._posix_guards_available(),
    reason="requires POSIX descriptor guards to publish the Buddy preview fixture",
)
@pytest.mark.asyncio
async def test_preview_retires_its_worker_connection(imports):
    from rich_pixels import Pixels

    from Tests.Backup_Recovery.test_finite_db_retirement import worker_leases

    manager, archive, _ = imports
    buddy = manager.library.import_archive(archive)

    assert isinstance(await manager._preview(buddy.id, "idle"), Pixels)
    assert not worker_leases(manager.library.db)


@pytest.mark.asyncio
async def test_final_archive_check_has_read_only_admission_for_the_reviewed_file(
    imports, monkeypatch
):
    from tldw_chatbook.Backup_Recovery import persona_visual_participants as lifetime
    from tldw_chatbook.Persona_Visual import importer
    import os

    manager, archive, _ = imports
    sibling = archive.with_name("unrelated.txt")
    sibling.write_text("unrelated")
    checks = []
    original = importer._source_identity_current

    def verify(path, identity, digest):
        state = lifetime.current()
        assert (
            state is not None and set(state.files) == {archive} and not state.writable
        )
        for target, flags in ((sibling, os.O_RDONLY), (archive, os.O_RDWR)):
            with pytest.raises(
                lifetime.bootstrap.RecoveryRequired, match="outside_scope"
            ):
                fd = lifetime.native_open(target, flags)
                lifetime.native_close(fd)
        checks.append(path)
        return original(path, identity, digest)

    monkeypatch.setattr(importer, "_source_identity_current", verify)
    await manager.apply_choice(BuddyManagementChoice(import_path=str(archive)))
    assert len(checks) >= 3 and set(checks) == {archive}
    assert len(manager.library.list_buddies()) == 1
    assert sibling.read_text() == "unrelated"


@pytest.mark.asyncio
async def test_modal_refuses_a_same_bytes_replacement_at_final_publication(
    imports, monkeypatch
):
    import asyncio
    from textual.widgets import Button
    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Persona_Buddy import library
    from tldw_chatbook.Widgets.Persona_Widgets.buddy_management_modal import (
        BuddyManagementModal,
    )

    manager, archive, previous = imports
    publish = library.publish_persona_visual
    replaced = []

    def replace_at_final_check(*args, authority_guard, **kwargs):
        def check():
            if not replaced:
                new_source = archive.with_name("new-archive")
                new_source.write_bytes(archive.read_bytes())
                new_source.replace(archive)
                replaced.append(True)
            return authority_guard()

        return publish(*args, authority_guard=check, **kwargs)

    monkeypatch.setattr(library, "publish_persona_visual", replace_at_final_check)
    app = App()
    async with app.run_test(size=(100, 40)) as pilot:
        modal = BuddyManagementModal(
            initial=BuddyManagementChoice(import_path=str(archive)),
            apply=manager.apply_choice,
        )
        app.push_screen(modal)
        await pilot.pause()
        modal.query_one("#buddy-apply", Button).press()
        async with asyncio.timeout(10):
            while "changed during import" not in str(
                modal.query_one("#buddy-import-error").render()
            ):
                await pilot.pause()
        assert replaced == [True]
        assert app.screen is modal
        assert manager.controller.current_preferences() == previous
        assert manager.library.list_buddies() == ()
        assert (
            manager.library.db.execute_query(
                "SELECT COUNT(*) FROM buddy_profiles"
            ).fetchone()[0]
            == 0
        )


def test_saved_independent_snapshot_tracks_owner_revision(imports):
    from tldw_chatbook.Persona_Visual.snapshot import read_saved_buddy

    manager, archive, _ = imports
    buddy = manager.library.import_archive(archive)
    snapshot = read_saved_buddy(
        manager.library.repository,
        None,
        manager.library.profile_root,
        buddy_id=buddy.id,
    )
    assert snapshot.is_current()
    assert snapshot.assets
    with manager.library.db.transaction() as cursor:
        cursor.execute(
            "UPDATE buddy_profiles SET version=version+1 WHERE id=?", (buddy.id,)
        )
    assert not snapshot.is_current()


@pytest.mark.asyncio
async def test_reviewed_petdex_apply_publishes_once_and_rejects_stale(imports):
    from dataclasses import replace

    manager, archive, previous = imports
    review = manager.library.review_archive(archive)
    stale = replace(review, _guard=lambda: False)
    with pytest.raises(ValueError):
        await manager.apply_choice(BuddyManagementChoice(), staged_review=stale)
    assert manager.library.list_buddies() == ()
    assert manager.controller.current_preferences() == previous
    await manager.apply_choice(BuddyManagementChoice(), staged_review=review)
    assert len(manager.library.list_buddies()) == 1
    assert (
        manager.library.get_graph(
            manager.library.list_buddies()[0].id
        ).identity.persona_id
        is None
    )


@pytest.mark.asyncio
async def test_staged_retry_cache_distinguishes_complete_reviewed_archives(
    imports, monkeypatch, tmp_path
):
    from Tests.Petdex.test_conversion import atlas_source
    from tldw_chatbook import config
    from tldw_chatbook.Persona_Visual.snapshot import read_buddy_archive
    from tldw_chatbook.Petdex.conversion import build_petdex_archive

    manager, _archive, previous = imports
    source = atlas_source()
    first_path = tmp_path / "first-review.tldw-persona-vpack"
    second_path = tmp_path / "second-review.tldw-persona-vpack"
    first_path.write_bytes(build_petdex_archive(source))
    second_path.write_bytes(
        build_petdex_archive(
            source,
            mappings={
                "idle": "idle",
                "thinking": "idle",
                "error": "idle",
                "listening": "idle",
                "speaking": "idle",
            },
        )
    )
    first = read_buddy_archive(first_path)
    second = read_buddy_archive(second_path)
    assert first.source_sha256 != second.source_sha256

    cached_imports = {}
    monkeypatch.setattr(config, "save_settings_to_cli_config", lambda _: False)
    with pytest.raises(ValueError) as first_failure:
        await manager.apply_choice(
            BuddyManagementChoice(),
            expected_revision=0,
            imports=cached_imports,
            staged_review=first,
        )
    with pytest.raises(ValueError):
        await manager.apply_choice(
            BuddyManagementChoice(),
            expected_revision=first_failure.value.buddy_retry_revision,
            imports=cached_imports,
            staged_review=second,
        )

    installed = manager.library.list_buddies()
    assert len(installed) == 2
    assert installed[0].id != installed[1].id
    assert manager.controller.current_preferences() == previous
    assert set(cached_imports) == {
        "review:" + first.source_sha256,
        "review:" + second.source_sha256,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "recovery"),
    [
        (ValueError("buddy_source_changed"), "fresh review"),
        (OSError("private/profile/pets/demo"), "profile storage"),
    ],
)
async def test_staged_petdex_publication_errors_are_actionable_and_path_free(
    imports, monkeypatch, failure, recovery
):
    manager, archive, previous = imports
    review = manager.library.review_archive(archive)

    def fail_publish(_review):
        raise failure

    monkeypatch.setattr(manager.library, "publish_review", fail_publish)
    with pytest.raises(ValueError) as failed:
        await manager.apply_choice(BuddyManagementChoice(), staged_review=review)

    message = str(failed.value)
    assert recovery in message
    assert "buddy_source_changed" not in message
    assert "private/profile" not in message
    assert manager.controller.current_preferences() == previous
    assert manager.library.list_buddies() == ()
