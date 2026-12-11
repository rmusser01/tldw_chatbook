"""Notes V5 coexists with both installed Canvas container contracts."""

import pytest

# These real archive owners read the collection-bound private config source.
pytestmark = pytest.mark.bootstrap_profile

from Tests.Chatbooks.test_chatbook_canvas_models import _canvas_archive
from tldw_chatbook.Chatbooks.chatbook_models import ChatbookManifest, ChatbookVersion, select_chatbook_version


@pytest.mark.parametrize("with_canvas", [False, True])
def test_note_export_selects_v5_without_reinterpreting_canvas(with_canvas):
    selected = select_chatbook_version(has_canvas_records=with_canvas, has_note_records=True)
    assert selected.value == "5.0"
    archive = _canvas_archive(extension_version="2.0") if with_canvas else None
    manifest = ChatbookManifest(selected, "Notes", "Exact", canvas_archive=archive)
    encoded = manifest.to_dict()
    assert encoded["version"] == "5.0"
    assert (encoded.get("canvas") is not None) is with_canvas
    assert ChatbookManifest.from_dict(encoded).to_dict() == encoded


@pytest.mark.parametrize("version,extension", [("3.0", "1.0"), ("4.0", "2.0")])
def test_existing_canvas_container_meanings_remain_unchanged(version, extension):
    manifest = ChatbookManifest(ChatbookVersion(version), "Canvas", "Exact", canvas_archive=_canvas_archive(extension_version=extension))
    encoded = manifest.to_dict()
    assert encoded["canvas"]["extension_version"] == extension
    assert ChatbookManifest.from_dict(encoded).to_dict() == encoded


@pytest.mark.parametrize("language", [None, "future/mode"])
def test_v5_replace_updates_language_with_the_exact_source(tmp_path, language):
    import json
    import zipfile
    from tldw_chatbook.Chatbooks.chatbook_importer import ChatbookImporter
    from tldw_chatbook.Chatbooks.chatbook_models import ContentItem, ContentType
    from tldw_chatbook.Chatbooks.conflict_resolver import ConflictResolution
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    path = tmp_path / "target.db"
    db = CharactersRAGDB(path, client_id="replace-seed")
    old_id = db.add_note(title="Replace", content="old", content_language="yaml")
    db.close_connection()
    source = '\ufeff{"x":9007199254740993}\r\n  '
    record = {"format_version": "tldw.note.v1", "id": "imported", "title": "Replace", "content": source, "content_language": language, "keywords": ["Kept"]}
    manifest = ChatbookManifest(ChatbookVersion.V5, "Replace", "Exact", content_items=[ContentItem("imported", ContentType.NOTE, "Replace", file_path="notes/imported.json")])
    archive = tmp_path / "replace.zip"
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr("manifest.json", json.dumps(manifest.to_dict()))
        target.writestr("notes/imported.json", json.dumps(record))
    importer = ChatbookImporter({"ChaChaNotes": str(path)})
    importer.temp_dir = tmp_path / "import"
    importer.temp_dir.mkdir()
    success, message = importer.import_chatbook(archive, conflict_resolution=ConflictResolution.REPLACE)
    assert success, message
    db = CharactersRAGDB(path, client_id="replace-check")
    try:
        row = db.get_note_by_id(old_id)
        assert (row["content"], row["content_language"]) == (source, language)
        assert len(db.list_notes()) == 1
        assert [row["keyword"] for row in db.get_keywords_for_note(old_id)] == ["Kept"]
    finally:
        db.close_connection()



def _export_selected_notes(tmp_path, source_path, note_ids):
    import json
    import zipfile
    from tldw_chatbook.Chatbooks.chatbook_creator import ChatbookCreator
    from tldw_chatbook.Chatbooks.chatbook_models import ContentType

    archive_path = tmp_path / "notes.zip"
    creator = ChatbookCreator({"ChaChaNotes": str(source_path)})
    creator.temp_dir = tmp_path / "export"
    creator.temp_dir.mkdir()
    success, message, _ = creator.create_chatbook(
        name="Native Notes", description="Exact canonical values",
        content_selections={ContentType.NOTE: list(note_ids)},
        output_path=archive_path,
    )
    assert success, message
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        items = [item for item in manifest["content_items"] if item["type"] == "note"]
        assert {item["id"] for item in items} == set(note_ids)
        assert len(items) == len(note_ids)
        records = {item["id"]: json.loads(archive.read(item["file_path"])) for item in items}
        assert {record["id"] for record in records.values()} == set(note_ids)
        assert all(record["id"] == note_id for note_id, record in records.items())
        carriers = [item["file_path"] for item in items]
        assert len(set(carriers)) == len(note_ids)
        assert all(len(component.encode("utf-8")) <= 255 for carrier in carriers for component in carrier.split("/"))
    return archive_path, records


def _import_selected_notes(tmp_path, archive_path, **options):
    from tldw_chatbook.Chatbooks.chatbook_importer import ChatbookImporter, ImportStatus
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    target = tmp_path / "target.db"
    importer = ChatbookImporter({"ChaChaNotes": str(target)})
    importer.temp_dir = tmp_path / "import"
    importer.temp_dir.mkdir()
    status = ImportStatus()
    success, message = importer.import_chatbook(archive_path, import_status=status, **options)
    assert success, message
    assert status.failed_items == 0
    db = CharactersRAGDB(target, client_id="native-notes-round-trip")
    try:
        return {(row["title"], row["content"], row["content_language"]) for row in db.list_notes()}
    finally:
        db.close_connection()


def test_native92_long_titles_upgrade_save_and_v5_round_trip(tmp_path):
    from Tests.ChaChaNotesDB.historical_bootstrap import chachanotes_db_at_version
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    path = tmp_path / "native92.db"
    titles = {"native-300": "T" * 300, "native-5000": "L" * 5000}
    source = '\ufeffkey: 9007199254740993\r\n# source  \r\n'
    with chachanotes_db_at_version(path, 92) as db:
        assert "content_language" not in {row[1] for row in db.get_connection().execute("PRAGMA table_info(notes)")}
        with db.transaction() as cursor:
            cursor.executemany(
                "INSERT INTO notes(id,title,content,client_id) VALUES(?,?,?,?)",
                [(note_id, title, source, "native92") for note_id, title in titles.items()],
            )
    db = CharactersRAGDB(path, client_id="native-long-title")
    try:
        for note_id, title in titles.items():
            note = db.get_note_by_id(note_id)
            assert (note["title"], note["content"], note["content_language"]) == (title, source, None)
            db.update_note(note_id, {"title": title, "content": source, "content_language": "future/mode"}, expected_version=note["version"])
        created = db.add_note(title="C" * 5001, content=source, content_language=None)
        titles[created] = "C" * 5001
    finally:
        db.close_connection()
    archive, records = _export_selected_notes(tmp_path, path, titles)
    assert {note_id: record["title"] for note_id, record in records.items()} == titles
    expected = {(title, source, None if note_id == created else "future/mode") for note_id, title in titles.items()}
    assert _import_selected_notes(tmp_path, archive) == expected


def test_v5_export_preserves_all_accepted_opaque_note_ids(tmp_path):
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    path = tmp_path / "opaque-ids.db"
    note_ids = ["legacy..note", "legacy/note", "n" * 300]
    source = '\ufeff{"value":9007199254740993}\r\n  '
    db = CharactersRAGDB(path, client_id="opaque-note-ids")
    try:
        for index, note_id in enumerate(note_ids):
            assert db.add_note(title=f"Opaque {index}", content=source, note_id=note_id, content_language="future/mode") == note_id
    finally:
        db.close_connection()
    archive, records = _export_selected_notes(tmp_path, path, note_ids)
    assert all((record["content"], record["content_language"]) == (source, "future/mode") for record in records.values())
    assert _import_selected_notes(tmp_path, archive) == {(f"Opaque {index}", source, "future/mode") for index in range(len(note_ids))}


def test_v5_import_keeps_prefix_and_rename_beyond_existing_import_title_bound(tmp_path):
    import json
    import zipfile
    from tldw_chatbook.Chatbooks.chatbook_models import ContentItem, ContentType
    from tldw_chatbook.Chatbooks.conflict_resolver import ConflictResolution
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Notes.note_import_plan_models import MAX_IMPORT_TITLE_LENGTH

    title = "T" * MAX_IMPORT_TITLE_LENGTH
    source = "exact source  \r\n"
    record = {"format_version": "tldw.note.v1", "id": "incoming", "title": title, "content": source, "content_language": "yaml", "keywords": []}
    manifest = ChatbookManifest(ChatbookVersion.V5, "Boundary", "Existing import bound", content_items=[ContentItem("incoming", ContentType.NOTE, title, file_path="notes/incoming.json")])
    archive = tmp_path / "boundary.zip"
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr("manifest.json", json.dumps(manifest.to_dict()))
        target.writestr("notes/incoming.json", json.dumps(record))
    target = tmp_path / "target.db"
    db = CharactersRAGDB(target, client_id="prefix-conflict")
    try:
        # Native canonical storage already accepts the prefixed title; seed it
        # directly so the regression reaches the importer before fixing CRUD.
        with db.transaction() as cursor:
            cursor.execute("INSERT INTO notes(id,title,content,client_id) VALUES(?,?,?,?)", ("existing", "[Imported] " + title, "old", "prefix-conflict"))
    finally:
        db.close_connection()
    notes = _import_selected_notes(tmp_path, archive, prefix_imported=True, conflict_resolution=ConflictResolution.RENAME)
    assert notes == {("[Imported] " + title, "old", None), ("[Imported] " + title + " (1)", source, "yaml")}
