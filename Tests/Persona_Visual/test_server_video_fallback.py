"""Compatibility with the raster fallback exported by tldw_server."""

from pathlib import Path
from zipfile import ZipFile

import pytest

from tldw_chatbook.Character_Chat.local_character_persona_service import (
    LocalCharacterPersonaService,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Persona_Visual import publication
from tldw_chatbook.Persona_Visual.authoring import (
    persona_visual_draft_publication_snapshot,
)
from tldw_chatbook.Persona_Visual.importer import (
    cleanup_persona_visual_import_review,
    import_persona_visual_pack,
    persona_visual_import_source_root,
)
from tldw_chatbook.Persona_Visual.repository import PersonaVisualRepository
from tldw_chatbook.Persona_Visual.runtime import resolve_active_persona_visual


@pytest.mark.skipif(
    not publication._posix_guards_available(),
    reason="requires POSIX descriptor guards for Persona Visual publication",
)
def test_server_video_fallback_activates_every_raster_state(tmp_path: Path) -> None:
    archive_path = (
        Path(__file__).parent
        / "fixtures/chatbook/video-fallback-golden.tldw-persona-vpack"
    )
    with ZipFile(archive_path) as archive:
        expected_png = archive.read("assets/persona_visuals/000.png")
    expected_states = dict.fromkeys(
        (
            "idle",
            "wake_armed",
            "listening",
            "thinking",
            "speaking",
            "tool_running",
            "approval_needed",
            "error",
            "offline",
        ),
        "pose",
    )
    profile_root = tmp_path / "profile"
    profile_root.mkdir(mode=0o700)
    staging_root = tmp_path / "imports"
    staging_root.mkdir(mode=0o700)
    db = CharactersRAGDB(profile_root / "characters.db", "server-video-fallback")
    try:
        service = LocalCharacterPersonaService(
            db, persona_store_path=profile_root / "personas.json"
        )
        persona = service.create_persona_profile({"name": "Fallback recipient"})
        persona_id, persona_revision = persona["id"], persona["version"]
        repository = PersonaVisualRepository(db)
        review = import_persona_visual_pack(
            archive_path,
            staging_root=staging_root,
            persona_id=persona_id,
            persona_revision=persona_revision,
            expected_identity=None,
        )
        try:
            assert repository.get_active_persona_pack(persona_id) is None
            published = publication.publish_persona_visual(
                repository,
                persona_visual_draft_publication_snapshot(review.draft),
                source_root=persona_visual_import_source_root(
                    review, staging_root=staging_root
                ),
                profile_root=profile_root,
                authority_guard=lambda: (
                    service.get_persona_profile(persona_id)["version"]
                    == persona_revision
                ),
            )
        finally:
            staging_cleaned = cleanup_persona_visual_import_review(
                review, staging_root=staging_root
            )
        assert staging_cleaned

        db.close_connection()
        active = repository.get_active_persona_pack(persona_id)
        assert active is not None
        assert active.identity == published.new_identity
        assert active.version.renderer_type == "sprite_frames"
        assert active.version.manifest_version == 1
        assert active.version.manifest.states == expected_states
        (asset,) = active.assets
        assert (asset.asset_key, asset.role, asset.mime_type) == (
            "still",
            "still_pose",
            "image/png",
        )
        assert (asset.width, asset.height) == (2, 3)
        for state, animation in expected_states.items():
            resolved = resolve_active_persona_visual(
                repository, persona_id, profile_root, state
            )
            assert resolved.source == "persona_visual", state
            assert resolved.reason is None, state
            assert resolved.resolved_state == state
            assert resolved.animation_id == animation, state
            assert not resolved.animate, state
            (frame,) = resolved.frames
            assert frame.asset_key == "still", state
            assert frame.data == expected_png, state
    finally:
        db.close_connection()
