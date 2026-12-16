"""Literal native input attribution across streaming boundaries."""

import pytest

from tldw_chatbook.Chat.reasoning_prefill_output import (
    PrefillEchoError,
    PrefillOutputProjector,
)


def test_full_echo_split_across_chunks_is_removed_only_by_declared_contract():
    output = PrefillOutputProjector(seed=" First,\n", echo="full")
    assert output.feed(" Fi") == ""
    assert output.feed("rst,\nnext") == "next"
    output.finish()
    assert output.continuation_text == " First,\nnext"


def test_suffix_contract_does_not_strip_generated_text_that_matches_seed():
    output = PrefillOutputProjector(seed="First", echo="suffix")
    assert output.feed("First again") == "First again"
    output.finish()
    assert output.continuation_text == "FirstFirst again"


def test_declared_parser_projection_preserves_original_seed_for_replay():
    output = PrefillOutputProjector(
        seed=" \t\nFirst, ",
        echo="full",
        echo_prefix_rule="strip_leading_ascii_whitespace",
    )
    assert output.feed("First, next") == "next"
    output.finish()
    assert output.continuation_text == " \t\nFirst, next"


@pytest.mark.parametrize("chunks", [("Secret mismatch",), ("Secret",)])
def test_mismatch_and_incomplete_echo_fail_without_private_error_body(chunks):
    output = PrefillOutputProjector(seed="Secret seed", echo="full")
    with pytest.raises(PrefillEchoError) as exc:
        for chunk in chunks:
            output.feed(chunk)
        output.finish()
    assert "Secret" not in str(exc.value)
    assert exc.value.__context__ is None


def test_literal_contract_never_retries_with_whitespace_normalization():
    output = PrefillOutputProjector(seed=" First", echo="full")
    with pytest.raises(PrefillEchoError):
        output.feed("First answer")


@pytest.mark.parametrize("split", range(9))
def test_every_echo_chunk_boundary_and_unicode_generation(split):
    seed = " seed Ω "
    output = PrefillOutputProjector(seed=seed, echo="full")
    assert output.feed(seed[:split]) == ""
    assert output.feed(seed[split:] + "🌱 suffix") == "🌱 suffix"
    assert output.feed(" more") == " more"
    output.finish()
    assert output.continuation_text == seed + "🌱 suffix more"


def test_parser_rule_strips_only_ascii_whitespace():
    output = PrefillOutputProjector(
        seed=" \t\n\u00a0Seed",
        echo="full",
        echo_prefix_rule="strip_leading_ascii_whitespace",
    )
    assert output.feed("\u00a0Seedtail") == "tail"
    output.finish()
    assert output.continuation_text == " \t\n\u00a0Seedtail"
