"""TASK-983 module-pass follow-ups: sibling defects of the same shape found
while auditing MCP/server.py's notes tools, in the collaborator modules its
tool handlers delegate to (MCP/tools.py, MCP/resources.py, MCP/prompts.py).

Each of these called a method or config key that does not exist, exactly
the pattern TASK-854/968/983 already fixed elsewhere in this package:

- ``MCPTools.chat_with_character`` read the API key via a direct
  ``get_cli_setting("API", f"{provider}_api_key", "")`` call instead of the
  declared ``config.get_api_key()`` accessor (the same defect TASK-968 fixed
  in ``server.py``'s ``chat_with_llm``, in a different call site).
- ``MCPResources.list_recent_conversations`` / ``.list_recent_notes`` called
  ``get_recent_conversations`` / ``get_recent_notes``, neither of which
  exists on ``CharactersRAGDB``.
- ``MCPResources.get_media_resource`` and ``MCPPrompts.analyze_media_prompt``
  called ``media_db.get_media_transcript(media_id)`` (singular), which never
  existed as an instance method -- the real accessor is the module-level
  ``get_media_transcripts`` (plural).
- ``MCPPrompts.summarize_conversation_prompt`` / ``.generate_document_prompt``
  called ``get_conversation_messages``, which never existed on
  ``CharactersRAGDB`` (the real method is ``get_messages_for_conversation``,
  already fixed at the identical call shape in ``tools.py``/``resources.py``).

A related, wider defect surfaced while fixing the above and writing these
tests: ``MCPResources``/``MCPPrompts`` read several dict keys that do not
match the real row shape at all (not missing methods -- wrong column
names), each silently returning ``KeyError`` or (via ``.get()``) a
permanently empty value:

- ``media['media_type']`` / ``media['created_at']`` -- the ``Media`` table's
  real columns are ``type`` and ``ingestion_date``.
- ``char.get('greeting')`` / ``char.get('example_dialogue')`` /
  ``char.get('updated_at')`` -- ``character_cards``' real columns are
  ``first_message``, ``message_example``, and ``last_modified``.
- ``conv.get('updated_at')`` / ``note.get('updated_at')`` -- both tables
  have ``last_modified``, not ``updated_at``.

All fixed alongside the notes-tool fix since they're the identical
unambiguous shape (a real column exists with the obviously-intended
value); ``tags``/``template`` on notes and ``message_count`` on characters
are a different, non-mechanical case (no such column/aggregation exists at
all) and are called out in TASK-983's Implementation Notes rather than
guessed at here.

TASK-985 fixes two further call sites of the same overall shape, deliberately
left for a follow-up because the fix needed a design decision rather than a
mechanical rename:

- ``MCPTools.search_conversations`` called ``search_all_content``, which does
  not exist on ``CharactersRAGDB`` at all. The real accessor,
  ``search_conversations_by_content``, returns conversation rows with no
  content column to preview from, so ``preview`` is now sourced from a
  second, real query per matching conversation:
  ``search_messages_by_content(conversation_id=...)``, the actual matching
  message text.
- ``MCPResources.get_rag_chunk_resource`` called ``get_chunk_by_id``, which
  does not exist on ``MediaDatabase``. The nearest real accessor,
  ``get_chunk_text``, keys on a UUID rather than an int id and returns only
  bare text with no metadata at all, so a sibling accessor,
  ``get_chunk_by_uuid`` (added alongside this fix), is used instead --
  UUID-keyed, returning the chunk's real ``media_id``/``start_char``/
  ``end_char``/``chunk_index``/``chunk_type`` columns. There is no
  ``embedding_id`` column on ``UnvectorizedMediaChunks`` at all, so it is
  dropped rather than guessed at.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import pytest

from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase


@pytest.fixture()
def offline_mcp_rag_service(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep FTS-only MCPTools tests off the optional embedding path."""
    import tldw_chatbook.MCP.tools as tools_module

    monkeypatch.setattr(
        tools_module,
        "SimplifiedRAGSearchService",
        lambda _media_db: object(),
    )


def _real_dbs(tmp_path: Path) -> tuple[CharactersRAGDB, MediaDatabase]:
    chachanotes_db = CharactersRAGDB(
        str(tmp_path / "chachanotes.sqlite"), "test_client"
    )
    media_db = MediaDatabase(str(tmp_path / "media.sqlite"), "test_client")
    return chachanotes_db, media_db


def _seed_transcript(media_db: MediaDatabase, media_id: int, text: str) -> None:
    """Insert a Transcripts row directly -- no public "add transcript"
    method exists on MediaDatabase; ingestion normally writes this table
    through the transcription pipeline, out of scope here."""
    media_db.execute_query(
        """
        INSERT INTO Transcripts
            (media_id, whisper_model, transcription, created_at, uuid,
             last_modified, version, client_id, deleted)
        VALUES (?, 'test-model', ?, datetime('now'), ?, datetime('now'), 1,
                'test_client', 0)
        """,
        (media_id, text, f"transcript-uuid-{media_id}"),
        commit=True,
    )


def _seed_chunk(
    media_db: MediaDatabase,
    media_id: int,
    chunk_uuid: str,
    chunk_text: str,
    chunk_index: int = 0,
    start_char: int = 0,
    end_char: int = 0,
) -> None:
    """Insert an UnvectorizedMediaChunks row directly with a known uuid.

    ``process_unvectorized_chunks`` (the public writer for this table)
    generates its own UUID internally and never returns it, so there is no
    public way to seed a chunk with a UUID the test can assert against
    afterwards -- same rationale as `_seed_transcript` above.
    """
    media_db.execute_query(
        """
        INSERT INTO UnvectorizedMediaChunks
            (media_id, chunk_text, chunk_index, start_char, end_char,
             chunk_type, uuid, last_modified, version, client_id, deleted)
        VALUES (?, ?, ?, ?, ?, 'text', ?, datetime('now'), 1, 'test_client', 0)
        """,
        (media_id, chunk_text, chunk_index, start_char, end_char, chunk_uuid),
        commit=True,
    )


def test_chat_with_character_uses_the_declared_api_key_accessor():
    """AST check mirroring test_server_character_service.py's identical
    check for server.py's chat_with_llm: this sibling call site in
    MCP/tools.py must go through get_api_key(), not get_cli_setting()."""
    import tldw_chatbook.MCP.tools as tools_module

    source = Path(tools_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)

    called_names = {
        getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    assert "get_api_key" in called_names
    assert "get_cli_setting" not in called_names

    imported_names = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert "get_api_key" in imported_names
    assert "get_cli_setting" not in imported_names


def test_list_recent_conversations_executes_against_real_db(tmp_path):
    from tldw_chatbook.MCP.resources import MCPResources

    chachanotes_db, media_db = _real_dbs(tmp_path)
    resources = MCPResources(chachanotes_db, media_db)

    chachanotes_db.add_conversation({"title": "Recent Conversation"})

    result = asyncio.run(resources.list_recent_conversations(limit=5))

    assert result, "expected the seeded conversation to be listed"
    assert result[0]["name"] == "Recent Conversation"
    assert result[0]["uri"].startswith("conversation://")


def test_list_recent_notes_executes_against_real_db(tmp_path):
    from tldw_chatbook.MCP.resources import MCPResources

    chachanotes_db, media_db = _real_dbs(tmp_path)
    resources = MCPResources(chachanotes_db, media_db)

    chachanotes_db.add_note(title="Recent Note", content="Some content")

    result = asyncio.run(resources.list_recent_notes(limit=5))

    assert result, "expected the seeded note to be listed"
    assert result[0]["name"] == "Recent Note"
    assert result[0]["uri"].startswith("note://")


def test_get_character_resource_uses_the_real_character_card_columns(tmp_path):
    """Regression guard for the wrong-column-name defects found alongside
    the notes-tool fix: `greeting`/`example_dialogue`/`updated_at` never
    matched `character_cards`' real `first_message`/`message_example`/
    `last_modified` columns."""
    from tldw_chatbook.MCP.resources import MCPResources

    chachanotes_db, media_db = _real_dbs(tmp_path)
    resources = MCPResources(chachanotes_db, media_db)

    character_id = chachanotes_db.add_character_card(
        {
            "name": "Test Character",
            "first_message": "Hello, traveler!",
            "message_example": "<START>\n{{user}}: Hi\n{{char}}: Hello!",
        }
    )

    result = asyncio.run(resources.get_character_resource(str(character_id)))

    assert result["name"] != "Error"
    assert "Hello, traveler!" in result["content"]
    assert "<START>" in result["content"]
    assert result["metadata"]["updated"] is not None


def test_get_media_resource_surfaces_the_most_recent_transcript(tmp_path):
    from tldw_chatbook.MCP.resources import MCPResources

    chachanotes_db, media_db = _real_dbs(tmp_path)
    resources = MCPResources(chachanotes_db, media_db)

    media_id, _uuid, _msg = media_db.add_media_with_keywords(
        title="Test Media", media_type="video", content="fallback content"
    )
    _seed_transcript(media_db, media_id, "This is the real transcript text.")

    result = asyncio.run(resources.get_media_resource(str(media_id)))

    assert result["name"] != "Error"
    assert "This is the real transcript text." in result["content"]


def test_analyze_media_prompt_surfaces_the_most_recent_transcript(tmp_path):
    from tldw_chatbook.MCP.prompts import MCPPrompts

    chachanotes_db, media_db = _real_dbs(tmp_path)
    prompts = MCPPrompts(chachanotes_db, media_db)

    media_id, _uuid, _msg = media_db.add_media_with_keywords(
        title="Test Media", media_type="video", content="fallback content"
    )
    _seed_transcript(media_db, media_id, "This is the real transcript text.")

    result = asyncio.run(prompts.analyze_media_prompt(media_id))

    assert len(result) == 1
    assert "This is the real transcript text." in result[0]["content"]


def test_summarize_conversation_prompt_executes_against_real_db(tmp_path):
    from tldw_chatbook.MCP.prompts import MCPPrompts

    chachanotes_db, media_db = _real_dbs(tmp_path)
    prompts = MCPPrompts(chachanotes_db, media_db)

    conversation_id = chachanotes_db.add_conversation({"title": "Test Conversation"})
    chachanotes_db.add_message(
        {
            "conversation_id": conversation_id,
            "sender": "user",
            "content": "Hello there",
            "role": "user",
        }
    )

    result = asyncio.run(
        prompts.summarize_conversation_prompt(conversation_id, style="concise")
    )

    assert len(result) == 1
    assert "get_conversation_messages" not in result[0]["content"]
    assert "Hello there" in result[0]["content"]


def test_generate_document_prompt_executes_against_real_db(tmp_path):
    from tldw_chatbook.MCP.prompts import MCPPrompts

    chachanotes_db, media_db = _real_dbs(tmp_path)
    prompts = MCPPrompts(chachanotes_db, media_db)

    conversation_id = chachanotes_db.add_conversation({"title": "Test Conversation"})
    chachanotes_db.add_message(
        {
            "conversation_id": conversation_id,
            "sender": "user",
            "content": "Hello there",
            "role": "user",
        }
    )

    result = asyncio.run(
        prompts.generate_document_prompt(conversation_id, doc_type="summary")
    )

    assert len(result) == 1
    assert "get_conversation_messages" not in result[0]["content"]
    assert "Hello there" in result[0]["content"]


def test_gateway_runtime_maps_all_five_real_prompt_handlers(tmp_path, monkeypatch):
    """All prompt registrations dispatch through the adapter to real SQLite."""
    pytest.importorskip("mcp_unified", reason="mcp-unified extra not installed")
    from mcp_unified.gateway import GatewayRequestContext

    from tldw_chatbook.MCP.gateway_runtime import ChatbookGatewayRuntime
    from tldw_chatbook.MCP.prompts import MCPPrompts
    from tldw_chatbook.MCP.server import TldwMCPServer
    from tldw_chatbook.RAG_Search.simplified import search_service

    chachanotes_db, media_db = _real_dbs(tmp_path)
    conversation_id = chachanotes_db.add_conversation(
        {"id": "7", "title": "Gateway Conversation"}
    )
    assert conversation_id is not None
    chachanotes_db.add_message(
        {
            "conversation_id": conversation_id,
            "sender": "user",
            "content": "Gateway conversation content",
            "role": "user",
        }
    )
    media_id, _media_uuid, _message = media_db.add_media_with_keywords(
        title="Gateway Media", media_type="document", content="fallback content"
    )
    _seed_transcript(media_db, media_id, "Gateway transcript content")
    character_id = chachanotes_db.add_character_card(
        {
            "name": "Gateway Character",
            "description": "A deterministic character.",
            "personality": "Precise",
        }
    )
    assert character_id is not None

    search_calls: list[tuple[str, int, object]] = []

    class DeterministicSearch:
        def __init__(self, supplied_media_db: object) -> None:
            assert supplied_media_db is media_db

        async def keyword_search(
            self, query: str, limit: int = 10, media_types=None
        ) -> list[dict[str, str]]:
            search_calls.append((query, limit, media_types))
            return [
                {
                    "title": "Gateway Search Result",
                    "media_type": "document",
                    "content": "Gateway search content",
                }
            ]

    monkeypatch.setattr(
        search_service, "SimplifiedRAGSearchService", DeterministicSearch
    )
    prompts = MCPPrompts(chachanotes_db, media_db)
    runtime = ChatbookGatewayRuntime(
        name="tldw_chatbook", version="0.1.0", tool_descriptors=[]
    )
    server = TldwMCPServer.__new__(TldwMCPServer)
    server.mcp = runtime
    server.prompts = prompts
    server._register_prompts()
    runtime.finalize()
    context = GatewayRequestContext(request_id="real-prompt-test")

    async def exercise() -> None:
        direct_character = await prompts.character_writing_prompt(
            character_id=character_id,
            context="A test scene",
        )
        assert [message["role"] for message in direct_character] == ["system", "user"]

        arguments_by_name = {
            "summarize_conversation": {"conversation_id": int(conversation_id)},
            "generate_document": {"conversation_id": int(conversation_id)},
            "analyze_media": {"media_id": media_id},
            "search_and_synthesize": {"query": "gateway", "num_sources": 2},
            "character_writing": {
                "character_id": character_id,
                "context": "A test scene",
            },
        }
        descriptors = await runtime.list_prompts(context)
        assert [descriptor["name"] for descriptor in descriptors] == [
            "summarize_conversation",
            "generate_document",
            "analyze_media",
            "search_and_synthesize",
            "character_writing",
        ]

        results = {
            name: await runtime.get_prompt(name, arguments, context)
            for name, arguments in arguments_by_name.items()
        }
        assert all(result["messages"] for result in results.values())
        assert all(
            message["content"]["type"] == "text"
            for result in results.values()
            for message in result["messages"]
        )
        assert (
            "Gateway conversation content"
            in results["summarize_conversation"]["messages"][0]["content"]["text"]
        )
        assert (
            "Gateway transcript content"
            in results["analyze_media"]["messages"][0]["content"]["text"]
        )
        assert (
            "Gateway search content"
            in results["search_and_synthesize"]["messages"][0]["content"]["text"]
        )
        assert results["character_writing"]["messages"][0]["role"] == "user"
        assert results["character_writing"]["messages"][0]["content"][
            "text"
        ].startswith("System instructions:\nYou are Gateway Character.")

    asyncio.run(exercise())
    assert search_calls == [("gateway", 2, None)]


def test_search_conversations_uses_a_real_content_search_accessor(
    tmp_path, offline_mcp_rag_service
):
    """TASK-985: `search_all_content` never existed on `CharactersRAGDB`.
    The real accessor, `search_conversations_by_content`, returns
    conversation rows with no content column, so `preview` must be sourced
    from the best-matching *message* in that conversation instead (a
    second, real query), not fabricated from the title."""
    from tldw_chatbook.MCP.tools import MCPTools

    chachanotes_db, media_db = _real_dbs(tmp_path)
    tools = MCPTools(chachanotes_db, media_db)

    conversation_id = chachanotes_db.add_conversation({"title": "Trip Planning"})
    chachanotes_db.add_message(
        {
            "conversation_id": conversation_id,
            "sender": "user",
            "content": "Let's book the flight to Kyoto next spring.",
            "role": "user",
        }
    )

    results = asyncio.run(tools.search_conversations(query="Kyoto", limit=5))

    assert results and "error" not in results[0]
    assert results[0]["id"] == conversation_id
    assert results[0]["title"] == "Trip Planning"
    assert "Kyoto" in results[0]["preview"]
    assert results[0]["message_count"] == 1


def test_search_conversations_filters_by_character_id(
    tmp_path, offline_mcp_rag_service
):
    """A character with no matching conversations receives an empty page."""
    from tldw_chatbook.MCP.tools import MCPTools

    chachanotes_db, media_db = _real_dbs(tmp_path)
    tools = MCPTools(chachanotes_db, media_db)

    conversation_id = chachanotes_db.add_conversation({"title": "Trip Planning"})
    chachanotes_db.add_message(
        {
            "conversation_id": conversation_id,
            "sender": "user",
            "content": "Let's book the flight to Kyoto next spring.",
            "role": "user",
        }
    )

    results = asyncio.run(
        tools.search_conversations(query="Kyoto", limit=5, character_id=999)
    )

    assert results == []


def test_get_rag_chunk_resource_uses_a_real_media_db_accessor(tmp_path):
    """TASK-985: `get_chunk_by_id` never existed on `MediaDatabase`, and the
    id scheme was an integer -- the real accessor (`get_chunk_by_uuid`,
    added alongside this fix) keys on the chunk's UUID and has no
    `embedding_id` to report (the column doesn't exist on
    `UnvectorizedMediaChunks`)."""
    from tldw_chatbook.MCP.resources import MCPResources

    chachanotes_db, media_db = _real_dbs(tmp_path)
    resources = MCPResources(chachanotes_db, media_db)

    media_id, _uuid, _msg = media_db.add_media_with_keywords(
        title="Kyoto Guide", media_type="document", content="fallback content"
    )
    chunk_uuid = "chunk-uuid-1234"
    _seed_chunk(
        media_db,
        media_id,
        chunk_uuid,
        "Kinkaku-ji is a Zen Buddhist temple in Kyoto.",
        start_char=0,
        end_char=46,
    )

    result = asyncio.run(resources.get_rag_chunk_resource(chunk_uuid))

    assert result["name"] not in ("Error", "Not Found")
    assert "Kinkaku-ji is a Zen Buddhist temple in Kyoto." in result["content"]
    assert "Kyoto Guide" in result["content"]
    assert result["metadata"]["media_id"] == media_id
    assert result["metadata"]["start_char"] == 0
    assert result["metadata"]["end_char"] == 46
    assert "embedding_id" not in result["metadata"]


def test_get_rag_chunk_resource_reports_not_found_for_unknown_uuid(tmp_path):
    from tldw_chatbook.MCP.resources import MCPResources

    chachanotes_db, media_db = _real_dbs(tmp_path)
    resources = MCPResources(chachanotes_db, media_db)

    result = asyncio.run(resources.get_rag_chunk_resource("does-not-exist"))

    assert result["name"] == "Not Found"


def test_gateway_runtime_maps_all_real_resources_and_continues_large_text(tmp_path):
    """All five server registrations dispatch through the adapter to real SQLite."""
    pytest.importorskip("mcp_unified", reason="mcp-unified extra not installed")
    from mcp_unified.gateway import GatewayRequestContext

    from tldw_chatbook.MCP.gateway_runtime import ChatbookGatewayRuntime
    from tldw_chatbook.MCP.resources import MCPResources
    from tldw_chatbook.MCP.server import TldwMCPServer

    chachanotes_db, media_db = _real_dbs(tmp_path)
    resources = MCPResources(chachanotes_db, media_db)
    conversation_text = "Conversation body 😀\n" * 16_000
    media_text = "Media transcript é😀\n" * 16_000

    conversation_id = chachanotes_db.add_conversation({"title": "Large Conversation"})
    assert conversation_id is not None
    chachanotes_db.add_message(
        {
            "conversation_id": conversation_id,
            "sender": "user",
            "content": conversation_text,
            "role": "user",
        }
    )
    note_id = chachanotes_db.add_note("Gateway Note", "Note body")
    assert note_id is not None
    character_id = chachanotes_db.add_character_card(
        {"name": "Gateway Character", "first_message": "Hello from SQLite"}
    )
    assert character_id is not None
    media_id, _media_uuid, _message = media_db.add_media_with_keywords(
        title="Large Media", media_type="video", content="fallback content"
    )
    _seed_transcript(media_db, media_id, media_text)
    chunk_uuid = "gateway/real?chunk#é"
    canonical_chunk_uri = "rag-chunk://gateway%2Freal%3Fchunk%23%C3%A9"
    _seed_chunk(
        media_db,
        media_id,
        chunk_uuid,
        "A real RAG chunk from SQLite.",
        end_char=29,
    )

    runtime = ChatbookGatewayRuntime(
        name="tldw_chatbook",
        version="0.1.0",
        tool_descriptors=[],
    )
    server = TldwMCPServer.__new__(TldwMCPServer)
    server.mcp = runtime
    server.resources = resources
    server._register_resources()
    runtime.finalize()
    context = GatewayRequestContext(request_id="real-resource-test")

    async def exercise() -> None:
        expected_by_uri = {
            f"conversation://{conversation_id}": await resources.get_conversation_resource(
                conversation_id
            ),
            f"note://{note_id}": await resources.get_note_resource(note_id),
            f"character://{character_id}": await resources.get_character_resource(
                str(character_id)
            ),
            f"media://{media_id}": await resources.get_media_resource(str(media_id)),
            canonical_chunk_uri: await resources.get_rag_chunk_resource(chunk_uuid),
        }
        read_counts: dict[str, int] = {}

        for base_uri, expected in expected_by_uri.items():
            uri: str | None = base_uri
            chunks: list[str] = []
            reads = 0
            while uri is not None:
                result = await runtime.read_resource(uri, context)
                assert len(result["contents"]) == 1
                assert result["contents"][0]["uri"] == base_uri
                assert result["contents"][0]["mimeType"] == expected["mimeType"]
                chunks.append(result["contents"][0]["text"])
                reads += 1
                uri = result["_meta"]["tldw.chatbook/continuation"]["nextUri"]
            read_counts[base_uri] = reads
            assert "".join(chunks) == expected["content"]

        assert read_counts[f"conversation://{conversation_id}"] >= 2
        assert read_counts[f"media://{media_id}"] >= 2

        catalog = await runtime.list_resources(context)
        assert any(
            item["uri"] == f"conversation://{conversation_id}" for item in catalog
        )
        assert any(item["uri"] == f"note://{note_id}" for item in catalog)

    asyncio.run(exercise())


def test_character_filter_precedes_conversation_limit(tmp_path, offline_mcp_rag_service):
    from tldw_chatbook.MCP.tools import MCPTools

    db, media_db = _real_dbs(tmp_path)
    tools = MCPTools(db, media_db)
    for index in range(3):
        character = db.add_character_card({"name": f"Keeper {index}"})
        conv = db.add_conversation({"title": f"Trip {index}", "character_id": character})
        db.add_message({"conversation_id": conv, "sender": "user", "content": "Kyoto travel"})

    ranked = asyncio.run(tools.search_conversations("Kyoto", limit=3))
    assert len(ranked) == 3
    last = ranked[-1]
    assert asyncio.run(tools.search_conversations("Kyoto", limit=1)) == ranked[:1]
    assert asyncio.run(tools.search_conversations("Kyoto", limit=1, character_id=last["character_id"])) == [last]
    assert last["preview"] == "Kyoto travel"
