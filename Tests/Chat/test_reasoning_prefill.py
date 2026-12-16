"""Native reasoning inputs remain literal, strict, private, and target-bound."""

from __future__ import annotations

import importlib
import json
from dataclasses import FrozenInstanceError, replace

import pytest
from pydantic import ValidationError


def values():
    name = "tldw_chatbook.Chat.reasoning_prefill"
    assert importlib.util.find_spec(name), (
        "Native reasoning value foundation is missing"
    )
    return importlib.import_module(name)


@pytest.mark.parametrize(
    "text", ["  First,\t\r\n", "😀" * 4000, "<script>literal user reasoning</script>"]
)
def test_value_retains_exact_text_and_is_frozen(text):
    m = values()
    value = m.make_prefill_value(text, enabled=False)
    assert value.text == text
    assert value.enabled is False
    assert text not in repr(value)
    with pytest.raises(ValidationError):
        value.enabled = True


@pytest.mark.parametrize(
    "text, enabled",
    [
        ("", True),
        (" \t\r\n", True),
        ("x" * 4001, True),
        (None, True),
        (7, True),
        (b"text", True),
        ("text", 1),
        ("text", "true"),
        ("text", None),
        *[
            ("prefix" + chr(code) + "suffix", True)
            for code in (0, 1, 11, 12, 31, 127, 128, 159, 0xD800, 0xDFFF)
        ],
    ],
)
def test_invalid_value_is_rejected_without_leaking_input(text, enabled, caplog):
    m = values()
    canary = "NATIVE_PREFILL_PRIVATE_CANARY"
    if isinstance(text, str) and text.strip():
        text += canary
    with pytest.raises(m.PrefillValidationError) as caught:
        m.make_prefill_value(text, enabled)
    assert str(caught.value) == "Reasoning prefill is invalid."
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None
    assert canary not in str(caught.value) + caplog.text


def test_direct_model_is_strict_and_forbids_extra_fields():
    m = values()
    for kwargs in (
        {"text": "private", "enabled": 1},
        {"text": "private", "extra": "private"},
    ):
        with pytest.raises(ValidationError) as caught:
            m.PrefillValue(**kwargs)
        assert "private" not in str(caught.value)


def test_metadata_roundtrip_preserves_disabled_pin_and_unrelated_values():
    m = values()
    original = {"sibling": {"ids": [3, None, True], "label": "keep"}}
    value = m.make_prefill_value(" \tFirst\n", False)
    encoded = m.merge_prefill_metadata(original, value)
    assert original == {"sibling": {"ids": [3, None, True], "label": "keep"}}
    assert json.loads(encoded) == {
        **original,
        "reasoning_prefill": {"version": 1, "text": " \tFirst\n", "enabled": False},
    }
    assert m.read_prefill_metadata(encoded).value == value
    assert m.read_prefill_metadata(encoded).status == "valid"
    assert "First" not in repr(m.read_prefill_metadata(encoded))
    assert json.loads(m.merge_prefill_metadata(encoded, None)) == original
    assert m.validate_prefill_exchange(encoded) is None


@pytest.mark.parametrize("raw", [None, {}, '{"sibling": [1, 2]}'])
def test_absent_metadata_has_no_value(raw):
    m = values()
    read = m.read_prefill_metadata(raw)
    assert read.status == "absent" and read.value is None
    assert m.validate_prefill_exchange(raw) is None


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "not-json",
        "[]",
        [],
        3,
        '{"x":1,"x":2}',
        '{"x":{"nested":1,"nested":2}}',
        '{"x":NaN}',
        {"x": float("inf")},
        {1: "not-json-key"},
        {"x": (1, 2)},
        {"reasoning_prefill": None},
        {"reasoning_prefill": {"version": True, "text": "value", "enabled": True}},
        {"reasoning_prefill": {"version": 1, "text": "value"}},
        {
            "reasoning_prefill": {
                "version": 1,
                "text": "value",
                "enabled": True,
                "unexpected": 1,
            }
        },
        {"reasoning_prefill": {"version": 1, "text": "value", "enabled": "true"}},
    ],
)
def test_malformed_metadata_cannot_be_merged_or_admitted(raw):
    m = values()
    read = m.read_prefill_metadata(raw)
    assert read.status == "invalid" and read.value is None
    for operation in (
        lambda: m.merge_prefill_metadata(raw, None),
        lambda: m.validate_prefill_exchange(raw),
    ):
        with pytest.raises(m.PrefillValidationError) as caught:
            operation()
        assert caught.value.__context__ is None
        assert caught.value.__cause__ is None


def test_unknown_pin_is_preserved_until_explicit_reset():
    m = values()
    raw = {"sibling": "keep", "reasoning_prefill": {"version": 99, "future": "private"}}
    assert m.read_prefill_metadata(raw).status == "unknown"
    with pytest.raises(m.PrefillValidationError):
        m.merge_prefill_metadata(raw, m.make_prefill_value("replacement"))
    with pytest.raises(m.PrefillValidationError):
        m.validate_prefill_exchange(raw)
    assert json.loads(m.reset_prefill_metadata(raw)) == {"sibling": "keep"}
    assert raw["reasoning_prefill"]["future"] == "private"


def test_reset_removes_invalid_owned_key_but_never_erases_unreadable_outer_data():
    m = values()
    assert json.loads(
        m.reset_prefill_metadata({"sibling": 4, "reasoning_prefill": {"bad": 1}})
    ) == {"sibling": 4}
    for raw in ('{"x":1,"x":2}', "[1,2]", "not-json"):
        with pytest.raises(m.PrefillValidationError):
            m.reset_prefill_metadata(raw)


def test_read_result_invariant_and_snapshot_repr_hide_body():
    m = values()
    value = m.make_prefill_value("PRIVATE_CANARY")
    with pytest.raises(m.PrefillValidationError):
        m.PrefillRead("absent", value)
    with pytest.raises(m.PrefillValidationError):
        m.PrefillRead("valid", None)
    snapshot = m.PrefillSnapshot("submission", value, "next_send", 1)
    assert "PRIVATE_CANARY" not in repr(snapshot)
    with pytest.raises(FrozenInstanceError):
        snapshot.revision = 2


def supported():
    m = values()
    target = m.PrefillTarget(
        "fixture",
        "chat",
        "opaque-destination",
        "model",
        True,
        True,
        True,
        "build",
        "sha",
    )
    capability = m.PrefillCapability(
        target,
        "supported",
        "fixture_only",
        "native_test",
        "full",
        True,
        True,
        "fixture-evidence",
    )
    return m, target, capability


def test_capability_exact_target_and_known_native_contract_control():
    m, target, capability = supported()
    assert m.require_native_prefill(target, capability) is None
    assert capability.echo_prefix_rule == "literal"
    assert (
        m.require_native_prefill(
            target,
            replace(capability, echo_prefix_rule="strip_leading_ascii_whitespace"),
        )
        is None
    )
    with pytest.raises(FrozenInstanceError):
        target.model = "changed"


@pytest.mark.parametrize(
    "field, value",
    [
        ("provider", "other"),
        ("api_mode", "responses"),
        ("endpoint_key", "another"),
        ("model", "new"),
        ("thinking_enabled", None),
        ("tools_enabled", False),
        ("response_prefill", False),
        ("server_version", "new"),
        ("template_sha256", "new"),
    ],
)
def test_every_target_dimension_participates_in_capability_match(field, value):
    m, target, capability = supported()
    with pytest.raises(m.PrefillUnsupportedError) as caught:
        m.require_native_prefill(replace(target, **{field: value}), capability)
    assert (
        str(caught.value) == "Native reasoning prefill is unavailable for this target."
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"status": "unverified"},
        {"status": "unsupported"},
        {"supports_tools": False},
        {"supports_response_prefill": False},
    ],
)
def test_unavailable_combinations_are_refused(changes):
    m, target, capability = supported()
    with pytest.raises(m.PrefillUnsupportedError):
        m.require_native_prefill(target, replace(capability, **changes))


@pytest.mark.parametrize(
    "changes",
    [{"wire_format": None}, {"echo": None}, {"evidence_ref": None}, {"echo": "guess"}],
)
def test_supported_capability_requires_complete_contract(changes):
    m, _, capability = supported()
    with pytest.raises(m.PrefillValidationError):
        replace(capability, **changes)


def test_thinking_off_refuses_even_when_capability_claims_support():
    m, target, capability = supported()
    target = replace(target, thinking_enabled=False)
    with pytest.raises(m.PrefillUnsupportedError):
        m.require_native_prefill(target, replace(capability, target=target))


def test_actual_served_model_hash_participates_in_target_identity():
    m, target, capability = supported()
    changed = replace(target, served_model_sha256="another-model-hash")
    with pytest.raises(m.PrefillUnsupportedError):
        m.require_native_prefill(changed, capability)


@pytest.mark.parametrize(
    "field, value",
    [("thinking_enabled", 0), ("tools_enabled", "false"), ("response_prefill", 1)],
)
def test_target_execution_flags_are_actual_booleans(field, value):
    m, target, _ = supported()
    with pytest.raises(m.PrefillValidationError):
        replace(target, **{field: value})


def test_metadata_invalid_seed_canary_never_escapes_exception_boundary(caplog):
    m = values()
    canary = "RAW_METADATA_PRIVATE_CANARY"
    raw = json.dumps(
        {"reasoning_prefill": {"version": 1, "text": canary + "\x00", "enabled": True}}
    )
    for operation in (
        lambda: m.merge_prefill_metadata(raw, None),
        lambda: m.validate_prefill_exchange(raw),
    ):
        with pytest.raises(m.PrefillValidationError) as caught:
            operation()
        assert canary not in str(caught.value) + caplog.text
        assert caught.value.__context__ is None and caught.value.__cause__ is None


@pytest.mark.parametrize("flag", ["supports_tools", "supports_response_prefill"])
@pytest.mark.parametrize("value", ["false", 0, 1])
def test_capability_support_flags_require_actual_booleans(flag, value):
    m, _, capability = supported()
    with pytest.raises(m.PrefillValidationError):
        replace(capability, **{flag: value})
