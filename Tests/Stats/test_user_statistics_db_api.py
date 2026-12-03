"""UserStatistics DB API regression test.

Every helper in ``UserStatistics`` used to call
``db.get_or_create_connection()`` — a method that no longer exists on
``CharactersRAGDB`` — so each stat swallowed an ``AttributeError`` and
reported 0/"Unknown" against real data. The module must use the current
public ``get_connection()`` accessor.
"""

from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Stats.user_statistics import UserStatistics


def test_user_statistics_counts_real_data(tmp_path):
    """Seeded conversation/messages are counted, not zeroed by a dead DB API."""
    db = CharactersRAGDB(tmp_path / "stats.db", client_id="test-client")
    conv_id = db.add_conversation({"title": "Stats Conversation", "character_id": None})
    db.add_message(
        {"conversation_id": conv_id, "sender": "user", "content": "Hello there"}
    )
    db.add_message({"conversation_id": conv_id, "sender": "ai", "content": "Hi!"})

    stats = UserStatistics(db).get_all_stats()

    assert stats["total_conversations"] == 1
    assert stats["total_messages"] == 2


def test_emoji_usage_separates_multilingual_text_and_emoji_sequences(tmp_path):
    db = CharactersRAGDB(tmp_path / "emoji.db", client_id="stats-test")
    try:
        conversation = db.add_conversation({"title": "Languages", "character_id": None})

        def add(content, sender="user"):
            return db.add_message(
                {"conversation_id": conversation, "sender": sender, "content": content}
            )

        stats = UserStatistics(db)
        add("你好世界 안녕하세요 Здравствуйте مرحبا café 123")
        add("🚀", sender="ai")
        deleted = add("🎉")
        assert db.soft_delete_message(deleted, expected_version=1)
        assert stats.get_all_stats()["emoji_usage"] == {
            "usage_rate": 0,
            "top_emojis": [],
            "total_unique": 0,
        }

        add("😀😀")
        add("完成 👩🏽‍💻 🇪🇸 😀")
        usage = stats.get_all_stats()["emoji_usage"]
        assert usage["usage_rate"] == 66.7
        assert dict(usage["top_emojis"]) == {"😀": 3, "👩🏽‍💻": 1, "🇪🇸": 1}
        assert usage["total_unique"] == 3
    finally:
        db.close()
