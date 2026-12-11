"""Workspace Chat citation snapshots use acknowledged Media associations only."""

from uuid import uuid4

import pytest


def cited(media, **changes):
    row = dict(
        originalId=media,
        mediaId=media,
        type="document",
        title="Survey",
        sourceType="text",
        excerpt="The formation is basalt. 🪨",
        url="https://example.org/survey",
        pageNumber=2,
        citationIndex=1,
    )
    return dict(origin="knowledge_qa", sources=[{**row, **changes}])


def test_only_bounded_passive_assistant_citations_travel():
    from tldw_chatbook.Workspaces.research_chat_citations import validate_citations

    media, source = str(uuid4()), str(uuid4())
    citations = cited(media, source_id=source)
    message = dict(sender="Assistant", content="Basalt [1].", deleted=False)
    validate_citations(message)
    validate_citations({**message, "citations": citations})
    for changes in (
        dict(sender="tool"),
        dict(sender="User"),
        dict(sender="system"),
        {"sender": "developer"},
        dict(deleted=True),
        dict(content=""),
    ):
        with pytest.raises(ValueError):
            validate_citations({**message, **changes, "citations": citations})
    for invalid in (
        None,
        {**citations, "origin": "unverified"},
        {**citations, "sources": []},
        {**citations, "sources": citations["sources"] * 65},
        cited(1, source_id=source),
        cited(media),
        cited(media, source_id="bad"),
        cited(media, source_id=source, url="https:example.org"),
        cited(media, source_id=source, title="unsafe\x1b[2J"),
        *(
            cited(media, source_id=source, **field)
            for field in (
                dict(mediaId=str(uuid4())),
                dict(originalId=1),
                dict(snapshotMediaId=3),
                dict(pageNumber=True),
                dict(citationIndex=0),
                dict(type=[]),
                dict(title=" "),
                dict(sourceType="x" * 513),
                dict(url="file:///etc/config"),
                dict(url="https://secret@host.example"),
                dict(url="http://bad host"),
                dict(url="http://host.example:90000"),
                dict(excerpt="界" * 40_000),
                dict(excerpt=""),
                dict(permissions={"read": True}),
            )
        ),
    ):
        with pytest.raises(ValueError):
            validate_citations({**message, "citations": invalid})


def test_native_citations_require_current_membership_and_an_acknowledged_source(
    tmp_path,
):
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Workspaces.research_chat_citations import (
        capture_citations,
        check_citations,
        read_citations,
        save_citations,
    )
    from .test_research_source_sync import admit_media, device, enroll, uid

    workspace, media = uid(), uid()
    with device(tmp_path) as source:
        native = enroll(source, workspace)
        media_id = admit_media(source.media_db, media)
        source.registry.link_membership(native, item_type="media", item_id=media_id)
        outgoing = source.outgoing(workspace)
        assoc = outgoing["record"]["sources"][0]["id"]
        db = CharactersRAGDB(tmp_path / "chat.sqlite", "local")
        try:
            thread = db.add_conversation(
                dict(scope_type="workspace", workspace_id=native, title="Survey")
            )
            question = db.add_message(
                dict(conversation_id=thread, sender="user", content="Which rock?")
            )
            mid = db.add_message(
                dict(conversation_id=thread, sender="assistant", content="Basalt [1].")
            )
            payload = cited(int(media_id))
            payload["sources"].extend(
                cited(
                    int(media_id),
                    originalId=None,
                    snapshotMediaId=int(media_id),
                    pageNumber=9,
                    citationIndex=2,
                )["sources"]
            )
            with pytest.raises(ValueError):
                save_citations(source.registry, db, native, mid, payload)
            source.acknowledge(outgoing, "head")
            assert read_citations(source.registry, db, native, mid) is None
            for key, value in (
                (question, payload),
                (mid, cited(int(media_id) + 1)),
                (mid, cited(True)),
            ):
                with pytest.raises(ValueError):
                    save_citations(source.registry, db, native, key, value)
            save_citations(source.registry, db, native, mid, payload)
            assert read_citations(source.registry, db, native, mid) == payload
            with pytest.raises(ValueError):
                read_citations(source.registry, db, "workspace-default", mid)
            wire = cited(media, source_id=assoc)
            wire["sources"].extend(
                cited(
                    media,
                    source_id=assoc,
                    originalId=None,
                    snapshotMediaId=media,
                    pageNumber=9,
                    citationIndex=2,
                )["sources"]
            )
            with source.db.transaction() as conn, db.transaction() as chat:
                assert capture_citations(conn, chat, workspace, mid) == wire
                check_citations(conn, workspace, wire)
                for bad_workspace, value in (
                    (uid(), wire),
                    (workspace, cited(media, source_id=uid())),
                    (workspace, cited(uid(), source_id=assoc)),
                ):
                    with pytest.raises(ValueError):
                        check_citations(conn, bad_workspace, value)
            from tldw_chatbook.Chat.rag_scope import RagScope

            source.registry.set_workspace_scope(native, RagScope((), "now", True))
            with pytest.raises(ValueError):
                read_citations(source.registry, db, native, mid)
            source.acknowledge(source.outgoing(workspace), "new-head")
            assert read_citations(source.registry, db, native, mid) == payload
            with db.transaction() as chat:
                chat.execute(
                    """UPDATE research_chat_message_details SET citations_json =
                    '{"origin":"bad",' || substr(citations_json,2) WHERE message_id=?""",
                    (mid,),
                )
            with pytest.raises(ValueError):
                read_citations(source.registry, db, native, mid)
            save_citations(source.registry, db, native, mid, payload)
            with db.transaction() as chat:
                chat.execute("INSERT INTO research_chat_home VALUES(1,'other-home')")
            with pytest.raises(ValueError):
                read_citations(source.registry, db, native, mid)
            with db.transaction() as chat:
                chat.execute("DELETE FROM research_chat_home")
            assert read_citations(source.registry, db, native, mid) == payload
            source.registry.unlink_membership(
                native, item_type="media", item_id=media_id
            )
            with pytest.raises(ValueError):
                read_citations(source.registry, db, native, mid)
        finally:
            db.close_connection()


def test_unresolved_source_holds_the_entire_thread_until_sources_arrive(tmp_path):
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id
    from tldw_chatbook.Workspaces.research_chat_citations import (
        read_citations,
        save_citations,
    )
    from tldw_chatbook.Workspaces.research_chat_sync import ResearchChatSync

    from .test_research_chat_sync import graph
    from .test_research_source_sync import admit_media, device, enroll, uid

    workspace, source_id, media = uid(), uid(), uid()
    record = graph(workspace)
    record["v"] = 2
    record["messages"][1]["citations"] = cited(media, source_id=source_id)
    thread = portable_id(record["id"])
    with device(tmp_path) as source:
        native = enroll(source, workspace)
        db = CharactersRAGDB(tmp_path / "chat.sqlite", "local")
        try:
            chat = ResearchChatSync(
                source.registry,
                source.binding,
                "chat-installation",
                lambda: None,
                workspace_key="workspace-installation",
                chat_db=db,
            )
            chat.select()
            chat.details_key = "chat-details"
            chat.select()
            assert chat.apply(thread, "chat-head", record) == "held"
            assert db.get_conversation_by_id(record["id"]) is None
            assert db.get_message_by_id("first") is None
            # A decoy occupies the first native Media ID.
            admit_media(source.media_db, uid())
            target = int(admit_media(source.media_db, media))
            assert (
                source.apply(
                    workspace,
                    "source-head",
                    {
                        "v": 1,
                        "sources": [{"id": source_id, "media_id": media}],
                        "selection": None,
                    },
                )
                == "applied"
            )
            assert chat.apply(thread, "chat-head", record) == "applied"
            assert read_citations(source.registry, db, native, "second") == cited(
                target
            )
            assert chat.outgoing(thread) is None
            save_citations(
                source.registry, db, native, "second", cited(target, pageNumber=7)
            )
            mutation = chat.outgoing(thread)
            assert mutation["record"]["messages"][1]["citations"] == cited(
                media, source_id=source_id, pageNumber=7
            )
            assert chat.outgoing(thread) == mutation
        finally:
            db.close_connection()
