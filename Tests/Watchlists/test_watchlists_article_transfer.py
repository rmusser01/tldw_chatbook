"""An explicit excerpt is independent from read and ingestion status."""

import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_chatbook.UI.Watchlists_Modules.article_transfer import (
    EXCERPT_LIMIT,
    ArticleExcerpt,
)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_confirmed_copy_uses_local_owner_and_staging_does_not_send(tmp_path):
    from Tests.UI.library_quit_guard_support import _NotesProfile

    profile = _NotesProfile(tmp_path)
    main_thread = threading.get_ident()
    writes = []

    async def save_with_owner(**kwargs):
        writes.append(threading.get_ident())
        return await profile.scope_service.save_note(**kwargs)

    app = SimpleNamespace(
        notes_user_id="local-reader",
        notes_scope_service=SimpleNamespace(
            local_notes_service=profile.interop,
            save_note=AsyncMock(side_effect=save_with_owner),
        ),
        open_chat_with_handoff=Mock(),
    )
    item = {
        "title": "Research",
        "source_name": "Test feed",
        "id": "local:watchlist_item:123",
        "url": "https://desk.invalid/?token=secret",
        "content": "# Heading\n" + "a" * (EXCERPT_LIMIT + 1),
    }
    excerpt = ArticleExcerpt.capture(item)
    assert excerpt.truncated
    assert "secret" not in excerpt.body
    assert "Test feed" in excerpt.body
    initial_handles = profile.db.registered_connection_count()
    try:
        note_id = await excerpt.save(app)
        assert note_id
        assert len(writes) == 1 and writes[0] != main_thread
        assert "    # Heading" in profile.note(note_id)["content"]
        assert profile.db.registered_connection_count() == initial_handles
        app.notes_scope_service.save_note.side_effect = PermissionError("denied")
        with pytest.raises(PermissionError):
            await excerpt.save(app)
        assert profile.db.registered_connection_count() == initial_handles
    finally:
        profile.interop.close_all_user_connections()
        profile.db.close()
    saved = app.notes_scope_service.save_note.await_args.kwargs
    assert saved["user_id"] == "local-reader"
    assert saved["scope"] == "local_note"
    assert "    # Heading" in saved["content"]
    app.open_chat_with_handoff.assert_not_called()
    excerpt.stage(app)
    staged = app.open_chat_with_handoff.call_args.args[0]
    assert staged.status == "staged"
    assert staged.body == excerpt.body
    assert staged.body_truncated


def test_review_says_when_only_an_excerpt_is_copied():
    whole = ArticleExcerpt.capture({"title": "Short", "content": "All of it"})
    cut = ArticleExcerpt.capture({"title": "Long", "content": "a" * 5000})
    assert "Excerpt only" not in whole.review_text()
    assert "Excerpt only" in cut.review_text().splitlines()[0]


def test_empty_item_does_not_create_empty_copies():
    with pytest.raises(ValueError):
        ArticleExcerpt.capture({"title": "No body"})
