"""Local Chatbook characters retain portable card content and destination identity."""

import shutil

import pytest

from tldw_chatbook.Chatbooks.chatbook_creator import ChatbookCreator
from tldw_chatbook.Chatbooks.chatbook_importer import ChatbookImporter, ImportStatus
from tldw_chatbook.Chatbooks.chatbook_models import ContentType
from tldw_chatbook.Chatbooks.conflict_resolver import ConflictResolution
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.bootstrap_profile

CARD = {
    "name": "Nora",
    "description": "A navigator",
    "personality": "Patient",
    "scenario": "At sea",
    "first_message": "Welcome aboard.",
    "message_example": "Nora: Cast off.",
    "creator_notes": "Edition one",
    "system_prompt": "Stay in character",
    "post_history_instructions": "Return to the ship",
    "alternate_greetings": ["Ahoy!"],
    "tags": ["sea"],
    "creator": "Author",
    "character_version": "4.2",
    "extensions": {"publisher": {"edition": 4}},
    "image": b"synthetic portrait",
}


@pytest.fixture
def character_exchange(tmp_path, chachanotes_template_db):
    source_path = tmp_path / "source.db"
    target_path = tmp_path / "target.db"
    for path in (source_path, target_path):
        shutil.copyfile(chachanotes_template_db, path)
    source = CharactersRAGDB(source_path, "source")
    try:
        character = source.add_character_card(dict(CARD))
        conversation = source.add_conversation(
            {"title": "At sea", "character_id": character}
        )
    finally:
        source.close_connection()
    target = CharactersRAGDB(target_path, "target")
    try:
        collision = target.add_character_card({"name": "Lee"})
        assert collision == character
        yield tmp_path, source_path, target_path, target, str(character), conversation
    finally:
        target.close_connection()


def _round_trip(
    exchange, *, explicit=False, include=True, policy=ConflictResolution.SKIP
):
    tmp_path, source_path, target_path, target, character, conversation = exchange
    selections = {ContentType.CONVERSATION: [conversation]}
    if explicit:
        selections[ContentType.CHARACTER] = [character]
    archive = tmp_path / "portable.zip"
    creator = ChatbookCreator({"ChaChaNotes": str(source_path)})
    creator.temp_dir = tmp_path
    success, message, _ = creator.create_chatbook(
        name="Portable",
        description="Archived characters",
        content_selections=selections,
        output_path=archive,
        auto_include_dependencies=include,
    )
    assert success, message
    importer = ChatbookImporter({"ChaChaNotes": str(target_path)})
    importer.temp_dir = tmp_path
    status = ImportStatus()
    success, message = importer.import_chatbook(
        archive, conflict_resolution=policy, import_status=status
    )
    assert success, (message, status.errors)
    row = target.execute_query(
        "SELECT character_id FROM conversations WHERE title = ? AND deleted = 0",
        ("At sea",),
    ).fetchone()
    assert row is not None, status.errors
    return row[0], status


@pytest.mark.parametrize("explicit", [False, True])
def test_portable_card_and_destination_identity(character_exchange, explicit):
    target = character_exchange[3]
    linked, _ = _round_trip(character_exchange, explicit=explicit)
    card = target.get_character_card_by_name("Nora")
    assert {key: card[key] for key in CARD} == CARD
    assert linked == card["id"]


@pytest.mark.parametrize(
    "policy",
    [ConflictResolution.SKIP, ConflictResolution.REPLACE, ConflictResolution.RENAME],
)
def test_conflict_policy_references_the_resolved_character(character_exchange, policy):
    target = character_exchange[3]
    existing = target.add_character_card({"name": "Nora", "first_message": "Original"})
    linked, _ = _round_trip(character_exchange, policy=policy)
    resolved = target.get_character_card_by_id(linked)
    if policy == ConflictResolution.RENAME:
        assert linked != existing and resolved["name"].startswith("Nora")
    else:
        assert linked == existing
    assert resolved["first_message"] == (
        "Original" if policy == ConflictResolution.SKIP else CARD["first_message"]
    )


def test_excluded_character_imports_as_generic_with_warning(character_exchange):
    linked, status = _round_trip(character_exchange, include=False)
    assert linked is None
    assert any("character" in warning.lower() for warning in status.warnings)
