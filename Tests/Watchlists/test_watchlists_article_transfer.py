"""An explicit excerpt is independent from read and ingestion status."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_chatbook.UI.Watchlists_Modules.article_transfer import (
    EXCERPT_LIMIT,
    ArticleExcerpt,
)


@pytest.mark.asyncio
async def test_confirmed_copy_uses_local_owner_and_staging_does_not_send():
    app = SimpleNamespace(
        notes_user_id="local-reader",
        notes_scope_service=SimpleNamespace(
            save_note=AsyncMock(return_value={"id": "note-61"})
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
    assert await excerpt.save(app) == "note-61"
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


def test_empty_item_does_not_create_empty_copies():
    with pytest.raises(ValueError):
        ArticleExcerpt.capture({"title": "No body"})
