"""Passive Research Chat tool history across complete message graphs."""

import json

import pytest


def call(key="one"):
    return {
        "id": key,
        "type": "function",
        "function": {"name": "calculator", "arguments": '{"expression":"2+2"}'},
    }


def row(mid, sender, tools=None, parent=None, deleted=False):
    message = {
        "id": mid,
        "parent_message_id": parent,
        "sender": sender,
        "deleted": deleted,
    }
    if tools is not None:
        message["tools"] = tools
    return message


def test_preserves_ordered_completed_calls_and_separate_results():
    from tldw_chatbook.Sync_Interop.research_chat_tools import validate_tools

    assistant = row("a", "assistant", {"calls": [call(), call("two")]})
    first = row("r1", "tool", {"tool_call_id": "one", "tool_name": "calculator"}, "a")
    second = row("r2", "tool", {"tool_call_id": "two"}, "r1")
    # Parent/child IDs can sort in either order at the same timestamp.
    validate_tools([first, second, assistant])
    validate_tools([assistant, first, {**second, "parent_message_id": None}])
    validate_tools([row("r", "tool", deleted=True)])
    for wrong in (
        [assistant, first],
        [assistant, first, first, second],
        [assistant, first, {**second, "tools": {"tool_call_id": "wrong"}}],
        [
            assistant,
            {**first, "tools": {"tool_call_id": "one", "tool_name": "other"}},
            second,
        ],
        [
            assistant,
            first,
            {**second, "parent_message_id": "elsewhere"},
            row("elsewhere", "user"),
        ],
        [assistant, first, {**second, "deleted": True}],
        [assistant, first, {**second, "sender": "user"}],
        [first],
        [row("r", "tool")],
        [row("r", "function")],
    ):
        with pytest.raises(ValueError):
            validate_tools(wrong)


def test_standalone_result_cannot_bind_to_ambiguous_call_id():
    from tldw_chatbook.Sync_Interop.research_chat_tools import validate_tools

    inline = row("inline", "assistant", {"calls": [call()], "results": {"one": "4"}})
    separate = row("separate", "assistant", {"calls": [call()]})
    reply = row("reply", "tool", {"tool_call_id": "one"})
    validate_tools([separate, reply])
    for messages in ([inline, separate, reply], [separate, reply, inline]):
        with pytest.raises(ValueError):
            validate_tools(messages)


@pytest.mark.parametrize(
    "patch",
    [
        {"calls": [call(), call()]},
        {"calls": []},
        {"calls": [{**call(), "reasoning_content": "private"}]},
        {"calls": [{**call(), "type": "execution"}]},
        {
            "calls": [
                {**call(), "function": {"name": "calc", "arguments": '{"a":1,"a":2}'}}
            ]
        },
        {
            "calls": [
                {**call(), "function": {"name": "calc", "arguments": '{"a":1e400}'}}
            ]
        },
        {"calls": [{**call(), "function": {"name": "calc", "arguments": "[]"}}]},
        {"calls": [{**call(), "function": {"name": "calc", "arguments": "{"}}]},
        {"calls": [{**call(), "id": ""}]},
        {"failed": ["other"]},
        {"failed": ["one", "one"]},
        {"results": {"other": "4"}},
        {"results": {"one": float("nan")}},
        {"results": {"one": "\x00"}},
        {"results": {"one": "é" * 524289}},
        {
            "calls": [
                {
                    **call(),
                    "function": {
                        "name": "calc",
                        "arguments": '{"v":' + "[" * 35 + "]" * 35 + "}",
                    },
                }
            ]
        },
        {"active": True},
        {"tool_call_id": "one"},
        {"content_placeholder_reason": "empty_tool_result"},
    ],
)
def test_only_bounded_completed_assistant_records_are_admitted(patch):
    from tldw_chatbook.Sync_Interop.research_chat_tools import validate_tools

    settled = {"calls": [call()], "results": {"one": {"answer": 4}}}
    valid = row("a", "assistant", settled)
    validate_tools([valid])
    for invalid in (
        {**valid, "tools": {**settled, **patch}},
        {**valid, "tools": None},
        {**valid, "sender": "user"},
        {**valid, "deleted": True},
    ):
        with pytest.raises(ValueError):
            validate_tools([invalid])


def checkpoint(state):
    from tldw_chatbook.Provider_Contract.provider_continuation import (
        ContinuationCall,
        ContinuationResult,
        ContinuationRound,
        ProviderContinuationCheckpoint,
        dump_provider_continuation_json,
    )

    calls = (
        ContinuationCall(
            "one",
            "calculator",
            '{"expression":"2+2"}',
            "completed",
            ContinuationResult("4"),
        ),
        ContinuationCall(
            "two",
            "calculator",
            '{"expression":"2+2"}',
            "failed",
            ContinuationResult("failure"),
        ),
    )
    return dump_provider_continuation_json(
        ProviderContinuationCheckpoint(
            1,
            1,
            "deepseek",
            "responses",
            "deepseek-v4-flash",
            "https://private.example/v1",
            state,
            (ContinuationRound("private preface", ("private reasoning",), calls),),
        )
    )


def test_projects_native_terminal_calls_and_preserves_private_replay(tmp_path):
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Sync_Interop.research_chat_tools import (
        capture_tools,
        check_install_tools,
        validate_tools,
    )

    db = CharactersRAGDB(tmp_path / "native.sqlite", "local")
    expected = {
        "calls": [call(), call("two")],
        "results": {"one": "4", "two": "failure"},
        "failed": ["two"],
    }
    try:
        cid = db.add_conversation(
            {
                "title": "Research",
                "scope_type": "workspace",
                "workspace_id": "workspace",
            }
        )
        base = {"conversation_id": cid, "sender": "assistant", "content": "Answer"}
        mid = db.add_message(
            dict(base, provider_continuation_json=checkpoint("complete"))
        )
        with db.transaction() as chat:
            assert capture_tools(chat, mid) == expected
            validate_tools([row(mid, "assistant", expected)])
            check_install_tools(chat, mid, expected)
            for changed in (None, {**expected, "failed": ["one"]}):
                with pytest.raises(ValueError):
                    check_install_tools(chat, mid, changed)
        assert db.get_message_by_id(mid)["provider_continuation_json"] == checkpoint(
            "complete"
        )
        active = db.add_message(
            dict(
                base,
                parent_message_id=mid,
                provider_continuation_json=checkpoint("active"),
            )
        )
        with db.transaction() as chat, pytest.raises(ValueError):
            capture_tools(chat, active)
    finally:
        db.close_connection()


def test_reads_passive_detail_without_synthesizing_a_checkpoint(tmp_path):
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Sync_Interop.research_chat_tools import (
        capture_tools,
        check_install_tools,
    )

    db = CharactersRAGDB(tmp_path / "passive.sqlite", "local")
    try:
        cid = db.add_conversation(
            {
                "title": "Research",
                "scope_type": "workspace",
                "workspace_id": "workspace",
            }
        )
        mid = db.add_message(
            {"conversation_id": cid, "sender": "assistant", "content": "Answer"}
        )
        tools = {"calls": [call()], "results": {"one": {"answer": 4}}}
        with db.transaction() as chat:
            assert capture_tools(chat, mid) is None
            check_install_tools(chat, mid, tools)
            chat.execute(
                "INSERT INTO research_chat_message_details(message_id,tools_json) VALUES(?,?)",
                (mid, json.dumps(tools)),
            )
            assert capture_tools(chat, mid) == tools
            chat.execute(
                "UPDATE research_chat_message_details SET tools_json='{}' WHERE message_id=?",
                (mid,),
            )
            with pytest.raises(ValueError):
                capture_tools(chat, mid)
        assert db.get_message_by_id(mid)["provider_continuation_json"] is None
    finally:
        db.close_connection()


def test_native_linked_messages_keep_results_during_edit_and_reopen(tmp_path):
    from uuid import uuid4

    from Tests.Workspaces.test_research_chat_sync import device, graph
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id
    from tldw_chatbook.Sync_Interop.research_chat_tools import capture_tools

    workspace = str(uuid4())
    record = graph(workspace)
    record["v"] = 2
    assistant = record["messages"][1]
    assistant["tools"] = {"calls": [call()]}
    reply = {
        **assistant,
        "id": "third",
        "parent_message_id": assistant["id"],
        "sender": "tool",
        "content": "4",
        "tools": {"tool_call_id": "one", "tool_name": "calculator"},
    }
    uid = portable_id(record["id"])
    with device(tmp_path, workspace) as (sync, native):
        sync.details_key = "details"
        sync.select()
        with pytest.raises(ValueError):
            sync.apply(uid, "orphan", record)
        assert sync.chat_db.get_conversation_by_id(record["id"]) is None
        record["messages"].append(reply)
        assert sync.apply(uid, "head", record) == "applied"
        saved = sync.chat_db.get_message_by_id("third")
        assert saved["role"] == "tool" and saved["content"] == "4"
        assert sync.require_message(native, "third") == "third"
        assert sync.outgoing(uid) is None
    with device(tmp_path, workspace, enroll=False) as (sync, _):
        sync.details_key = "details"
        with sync.chat_db.transaction() as chat:
            assert capture_tools(chat, "second") == assistant["tools"]
            assert capture_tools(chat, "third") == reply["tools"]
        sync.chat_db.update_message("third", {"content": "four"}, 1)
        edited = sync.outgoing(uid)["record"]["messages"]
        assert edited == [*record["messages"][:2], {**reply, "content": "four"}]
