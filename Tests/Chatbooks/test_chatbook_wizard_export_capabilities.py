"""The creation wizard advertises the archive it actually publishes."""

import json
import zipfile
from pathlib import Path

import pytest
from textual.widgets import RadioButton, Static

from Tests.Chatbooks.test_chatbook_thinking_round_trip import _source_graph
from Tests.Chatbooks.test_chatbook_wizard_blocking_work_off_event_loop import (
    _FakeWizard,
    _StepHost,
)
from tldw_chatbook.Chatbooks.chatbook_models import ContentType
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.Wizards import ChatbookCreationWizard as wizard
from tldw_chatbook.UI.Wizards.BaseWizard import WizardStepConfig

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


def step_config(name, number):
    return WizardStepConfig(id=name, title=name, step_number=number)


@pytest.mark.parametrize("mode", ["local", "server"])
async def test_supported_export_controls(mode):
    options = wizard.ExportOptionsStep(_FakeWizard(), step_config("options", 3))
    async with _StepHost(options).run_test(size=(120, 60)) as pilot:
        options.query_one(f"#mode-{mode}", RadioButton).value = True
        await pilot.pause()
        data = options.get_step_data()
        assert data["execution_mode"] == mode
        assert data["format"] == "zip"
        for selector in (
            "#format-json",
            "#format-sqlite",
            "#format-markdown",
            "#anonymize-users",
            "#remove-sensitive",
        ):
            assert not options.query(selector)
        assert "anonymize_users" not in data and "remove_sensitive" not in data
        assert (
            "private"
            in str(options.query_one("#archive-privacy", Static).render()).lower()
        )


async def test_preview_and_receipt_follow_the_committed_archive(
    tmp_path, chachanotes_template_db, monkeypatch
):
    paths, conversation, _ = _source_graph(tmp_path, chachanotes_template_db)
    database = CharactersRAGDB(paths["ChaChaNotes"], "wizard-export")
    try:
        character = database.add_character_card({"name": "Portable character"})
        with database.transaction() as connection:
            connection.execute(
                "UPDATE conversations SET character_id = ? WHERE id = ?",
                (character, conversation),
            )
    finally:
        database.close_connection()

    monkeypatch.setattr(wizard, "get_chatbook_database_paths", lambda: paths)
    monkeypatch.setattr(wizard, "get_private_chatbooks_dir", lambda: tmp_path)
    state = _FakeWizard(
        **{
            "basic-info": {"name": "Round trip"},
            "content-selection": {
                "selections": {ContentType.CONVERSATION: [conversation]}
            },
            "export-options": {
                "format": "json",
                "anonymize_users": True,
                "remove_sensitive": True,
            },
        }
    )
    preview = wizard.PreviewConfirmStep(state, step_config("preview", 4))
    async with _StepHost(preview).run_test(size=(120, 60)):
        preview._update_preview()
        preview_path = Path(state.wizard_data["export_path"])
        assert preview_path.suffix == ".zip"
        assert str(preview_path) in str(
            preview.query_one("#export-path", Static).render()
        )

    # A caller restoring a previous wizard can still pass an obsolete suffix.
    state.wizard_data["export_path"] = str(preview_path.with_suffix(".json"))
    progress = wizard.ProgressStep(state, step_config("progress", 5))
    progress.run_worker = lambda work, **kwargs: work.close()
    async with _StepHost(progress).run_test(size=(120, 60)):
        await progress._export_chatbook()
        assert progress.is_complete and progress.export_path == preview_path
        assert str(preview_path.name) in str(
            progress.query_one("#completion-details", Static).render()
        )

    assert zipfile.is_zipfile(preview_path)
    with zipfile.ZipFile(preview_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        items = manifest["content_items"]
        record = next(item for item in items if item["type"] == "conversation")
        assert (
            "PRIVATE-CONTINUATION-CANARY" in archive.read(record["file_path"]).decode()
        )
        assert any(
            item["type"] == "character" and item["id"] == str(character)
            for item in items
        )


async def test_archive_publication_failure_is_displayed(
    tmp_path, chachanotes_template_db, monkeypatch
):
    import os

    paths, conversation, _ = _source_graph(tmp_path, chachanotes_template_db)
    export_path = tmp_path / "failed.zip"
    monkeypatch.setattr(wizard, "get_chatbook_database_paths", lambda: paths)
    replace_file = os.replace

    def fail_publication(source, destination, *args, **kwargs):
        if Path(destination) == export_path:
            raise OSError("simulated unavailable output")
        return replace_file(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", fail_publication)
    state = _FakeWizard(
        **{
            "basic-info": {"name": "Failed"},
            "content-selection": {
                "selections": {ContentType.CONVERSATION: [conversation]}
            },
            "export_path": str(export_path),
        }
    )
    progress = wizard.ProgressStep(state, step_config("progress", 5))
    progress.run_worker = lambda work, **kwargs: work.close()
    async with _StepHost(progress).run_test(size=(120, 60)):
        await progress._export_chatbook()
        assert "Export Failed" in str(
            progress.query_one("#progress-title", Static).render()
        )
        assert progress.export_path is None
        assert not export_path.exists()
