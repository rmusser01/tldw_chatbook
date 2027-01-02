"""Regression tests for P1-13c: MCPTools.chat_with_character real wiring."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase


@pytest.fixture()
def offline_mcp_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import tldw_chatbook.MCP.tools as tools_module

    monkeypatch.setattr(
        tools_module,
        "SimplifiedRAGSearchService",
        lambda _media_db: object(),
    )
    chacha_db = CharactersRAGDB(str(tmp_path / "chachanotes.sqlite"), "test_client")
    media_db = MediaDatabase(str(tmp_path / "media.sqlite"), "test_client")
    tools = tools_module.MCPTools(chacha_db, media_db)
    try:
        yield tools_module, tools, chacha_db
    finally:
        chacha_db.close_connection()
        media_db.close_connection()


def test_dead_not_implemented_shims_are_removed():
    """Dead chat_with_provider and save_conversation_from_messages shims are removed."""
    import tldw_chatbook.MCP.tools as tools_module

    assert not hasattr(tools_module, "chat_with_provider")
    assert not hasattr(tools_module, "save_conversation_from_messages")


def test_chat_with_character_creates_and_continues_conversation(
    offline_mcp_tools, monkeypatch: pytest.MonkeyPatch
):
    """chat_with_character calls chat_api_call and persists turns in ChaChaNotes_DB."""
    tools_module, tools, chacha_db = offline_mcp_tools

    char_id = chacha_db.add_character_card(
        {
            "name": "Ada",
            "description": "Analytical engine pioneer.",
            "personality": "Precise and curious.",
        }
    )

    calls: list[dict[str, Any]] = []

    def fake_chat_api_call(**kwargs):
        calls.append(kwargs)
        turn = len(calls)
        return {"choices": [{"message": {"content": f"Reply #{turn} from Ada"}}]}

    monkeypatch.setattr(tools_module, "get_api_key", lambda _provider: "test-key")
    monkeypatch.setattr(tools_module, "chat_api_call", fake_chat_api_call, raising=False)

    # First turn: creates a new conversation and stores user + assistant messages.
    first = asyncio.run(
        tools.chat_with_character(
            message="Hello Ada!",
            character_id=char_id,
            provider="openai",
            model="gpt-4o-mini",
            temperature=0.4,
            max_tokens=256,
        )
    )
    assert "error" not in first, first
    assert first["response"] == "Reply #1 from Ada"
    assert first["character_name"] == "Ada"
    conv_id = first["conversation_id"]
    assert conv_id

    assert len(calls) == 1
    assert calls[0]["api_endpoint"] == "openai"
    assert calls[0]["api_key"] == "test-key"
    assert calls[0]["model"] == "gpt-4o-mini"
    assert calls[0]["temp"] == 0.4
    assert calls[0]["max_tokens"] == 256
    assert calls[0]["streaming"] is False
    assert "Ada" in (calls[0].get("system_message") or "")
    assert "Precise and curious." in (calls[0].get("system_message") or "")
    assert calls[0]["messages_payload"][-1] == {"role": "user", "content": "Hello Ada!"}

    stored_after_first = chacha_db.get_messages_for_conversation(conv_id)
    assert [(m["role"], m["content"]) for m in stored_after_first] == [
        ("user", "Hello Ada!"),
        ("assistant", "Reply #1 from Ada"),
    ]

    # Second turn: continues the same conversation with history included.
    second = asyncio.run(
        tools.chat_with_character(
            message="Tell me more.",
            character_id=char_id,
            provider="openai",
            model="gpt-4o-mini",
            conversation_id=conv_id,
        )
    )
    assert "error" not in second, second
    assert second["response"] == "Reply #2 from Ada"
    assert second["conversation_id"] == conv_id

    assert len(calls) == 2
    assert calls[1]["messages_payload"] == [
        {"role": "user", "content": "Hello Ada!"},
        {"role": "assistant", "content": "Reply #1 from Ada"},
        {"role": "user", "content": "Tell me more."},
    ]

    stored_after_second = chacha_db.get_messages_for_conversation(conv_id)
    assert [(m["role"], m["content"]) for m in stored_after_second] == [
        ("user", "Hello Ada!"),
        ("assistant", "Reply #1 from Ada"),
        ("user", "Tell me more."),
        ("assistant", "Reply #2 from Ada"),
    ]
