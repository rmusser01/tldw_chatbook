"""Compatibility boundaries for the two native Prompt Libraries."""

import pytest

from tldw_chatbook.Sync_Interop.prompt_contract import (
    MAX_BYTES,
    canonical_keywords,
    fingerprint,
    validate_record,
)


@pytest.fixture
def record():
    return {
        "v": 1,
        "name": "  Plan  ",
        "author": None,
        "details": "",
        "system_prompt": None,
        "user_prompt": "",
        "keywords": ["Alpha", "étoile"],
        "artifact_type": "recipe",
        "prompt_format": "structured",
        "prompt_schema_version": 2,
        "prompt_definition": '  { "blocks" : [ "é", "b" ] }\r\n',
        "deleted": False,
    }


def test_wire_preserves_exact_text_and_native_keyword_spellings(record):
    assert validate_record(record.copy()) == record
    assert canonical_keywords(reversed(record["keywords"])) == record["keywords"]
    for fields in (
        {"system_prompt": ""},
        {"name": "Plan"},
        {"prompt_definition": record["prompt_definition"].strip()},
    ):
        assert fingerprint(record) != fingerprint(validate_record({**record, **fields}))
    opaque = {**record, "prompt_definition": "an older, unreadable definition\n"}
    assert validate_record(opaque) == opaque


@pytest.mark.parametrize(
    "fields",
    [
        {"v": True},
        {"deleted": 1},
        {"artifact_type": "mixin"},
        {"keywords": ["two", "one"]},
        {"keywords": ["one", "one"]},
        {"prompt_definition": '{"blocks":[{"runtime_values":{"name":"input"}}]}'},
        {"resolved_values": {}},
    ],
)
def test_wire_refuses_unsupported_or_transient_data(record, fields):
    with pytest.raises(ValueError):
        validate_record({**record, **fields})


def test_wire_enforces_size_in_utf8_bytes(record):
    with pytest.raises(ValueError, match="transfer limit"):
        validate_record({**record, "details": "é" * (MAX_BYTES // 2)})
