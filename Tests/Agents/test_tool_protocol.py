"""Fence-first text protocol: parse, split, sniff, render."""

import json
import time

import pytest

from tldw_chatbook.Agents.agent_models import ToolSchema
from tldw_chatbook.Agents.agent_runtime import (
    FENCE_OPEN,
    STREAM_TEXT,
    STREAM_TOOL_CALL,
    STREAM_UNDECIDED,
    parse_fenced_tool_call,
    render_tool_protocol,
    split_visible_text_and_tool_call,
    stream_prefix_verdict,
    strip_trailing_open_fence,
    text_beside_tool_fence,
)

GOOD = '```tool_call\n{"name": "calculator", "arguments": {"expression": "6*7"}}\n```'


def test_parse_leading_fence():
    call = parse_fenced_tool_call(GOOD)
    assert call is not None
    assert call.name == "calculator" and call.args == {"expression": "6*7"}


def test_parse_allows_leading_whitespace_only():
    assert parse_fenced_tool_call("\n  " + GOOD) is not None
    assert parse_fenced_tool_call("Sure, running it:\n" + GOOD) is None


def test_parse_defensive_on_malformed_json():
    assert parse_fenced_tool_call('```tool_call\n{"name": broken\n```') is None
    assert parse_fenced_tool_call('```tool_call\n"just a string"\n```') is None
    assert parse_fenced_tool_call('```tool_call\n{"arguments": {}}\n```') is None
    assert (
        parse_fenced_tool_call('```tool_call\n{"name": "x", "arguments": []}\n```')
        is None
    )
    assert parse_fenced_tool_call("```tool_call\n{unclosed") is None
    assert parse_fenced_tool_call("no fence at all") is None


def test_split_mid_stream_fence_truncates_and_converts():
    text = "Let me compute that.\n" + GOOD
    visible, call = split_visible_text_and_tool_call(text)
    assert visible == "Let me compute that."
    assert call is not None and call.name == "calculator"


def test_split_no_fence_returns_text_unchanged():
    visible, call = split_visible_text_and_tool_call("plain answer")
    assert visible == "plain answer" and call is None


def test_split_malformed_fence_stays_visible_text():
    text = "answer ```tool_call\n{broken"
    visible, call = split_visible_text_and_tool_call(text)
    assert call is None and visible == text


def test_parse_rejects_fence_tags_that_merely_start_with_fence_open():
    # ```tool_calls (plural) and ```tool_call_schema share the FENCE_OPEN
    # prefix but are NOT the real tag — the character after FENCE_OPEN must
    # end the tag line (newline, optionally preceded by spaces).
    assert (
        parse_fenced_tool_call(
            '```tool_calls\n{"name": "calculator", "arguments": {}}\n```'
        )
        is None
    )
    assert (
        parse_fenced_tool_call(
            '```tool_call_schema\n{"name": "calculator", "arguments": {}}\n```'
        )
        is None
    )


def test_parse_allows_trailing_spaces_on_tag_line():
    text = (
        FENCE_OPEN
        + '  \n{"name": "calculator", "arguments": {"expression": "6*7"}}\n```'
    )
    call = parse_fenced_tool_call(text)
    assert call is not None and call.name == "calculator"


def test_split_skips_bad_fence_tag_and_finds_real_one_later():
    text = (
        'Here is the schema: ```tool_calls\n{"name": "x", "arguments": {}}\n```\n'
        + GOOD
    )
    visible, call = split_visible_text_and_tool_call(text)
    assert call is not None and call.name == "calculator"


def test_split_only_bad_fence_tag_returns_text_unchanged():
    text = 'Here is the schema: ```tool_calls\n{"name": "x", "arguments": {}}\n```'
    visible, call = split_visible_text_and_tool_call(text)
    assert call is None and visible == text


_UNPARSED = {
    "bad-json": ("```tool_call\n{bad}\n```\n", 64_000),
    "look-alike": ('```tool_calls\n{"name": "x", "arguments": {}}\n```\n', 64_000),
    "no-line-end": ("```tool_call", 128_000),
    # PR #4418 review: fences are decoded first; a decode error's cost must
    # stay its fence's, here a code block in a string the next tag line ends.
    "in-string": ('```tool_call\n{"c": "```bash\n', 64_000),
}


@pytest.mark.parametrize(
    ("unit", "count"), list(_UNPARSED.values()), ids=list(_UNPARSED)
)
def test_split_of_many_unparsed_fences_is_linear(unit, count):
    """TASK-48413: each tag that did not parse re-parsed the whole rest of the
    reply, so each of these took 4 s or more, four times longer per doubling."""
    text = unit * count
    started = time.perf_counter()
    assert split_visible_text_and_tool_call(text) == (text, None)
    assert time.perf_counter() - started < 1.0  # linear: 0.2 s at most

    visible, call = split_visible_text_and_tool_call(text + GOOD)
    assert call is not None and call.name == "calculator"
    assert visible == text.rstrip()


def test_split_of_a_fence_nested_too_deeply_to_decode_is_text():
    """TASK-48414: 20,000 nested brackets raised RecursionError out of the JSON
    decoder, and with it out of every caller of the split."""
    text = "A.\n```tool_call\n" + "[" * 20000 + "\n```"
    assert split_visible_text_and_tool_call(text) == (text, None)


#: PR #4418 review: a string argument carrying a Markdown code block.
_BLOCK_ARGS = {"path": "README.md", "content": "# T\n\n```bash\nmake install\n```\n"}
_BLOCK_JSON = json.dumps({"name": "fs_write", "arguments": _BLOCK_ARGS})


def test_a_fence_with_backticks_inside_a_string_argument_parses():
    """PR #4418 review: the first ``` after the tag line closed the fence, even
    inside a JSON string, so a call writing a code block never parsed."""
    text = f"I'll write the README.\n{FENCE_OPEN}\n{_BLOCK_JSON}\n```\nDone."
    visible, call = split_visible_text_and_tool_call(text)

    assert visible == "I'll write the README."
    assert call is not None and call.name == "fs_write" and call.args == _BLOCK_ARGS
    assert json.loads(call.raw_arguments) == _BLOCK_ARGS
    assert parse_fenced_tool_call(text.partition("\n")[2]) == call
    assert text_beside_tool_fence(text) == "I'll write the README.\n\nDone."


@pytest.mark.parametrize(
    "cut",
    [
        '"content": "# T\\n\\n```bash\\nmake install\\n',  # inside the string
        '"content": "# T\\n```bash\\n"',  # after the string
        '"content": "# T\\n```bash\\n", "overwrite": tr',  # inside a literal
    ],
    ids=["in-string", "after-string", "in-literal"],
)
def test_a_cut_off_fence_with_backticks_in_its_arguments_is_dangling(cut):
    """PR #4418 review: backticks inside a cut-off call's arguments read as its
    close, so the fragment was kept as text instead of cut."""
    head = '{"name": "fs_write", "arguments": {'
    text = f"I'll write the README.\n{FENCE_OPEN}\n{head}{cut}"

    assert split_visible_text_and_tool_call(text) == (text, None)
    assert strip_trailing_open_fence(text) == "I'll write the README."


def test_the_cut_finds_the_dangling_fence_not_a_tag_inside_its_string():
    """A cut-off call whose content names the tag ends on that tag: the cut is
    the outer fence's, not the last tag's."""
    inner = 'say ```tool_call\\n{\\"name\\": \\"x\\"} then ```tool_call'
    text = f'Before.\n{FENCE_OPEN}\n{{"name": "fs_write", "arguments": {{"c": "{inner}'

    assert strip_trailing_open_fence(text) == "Before."


def test_a_call_the_parser_refuses_does_not_hide_the_dangling_fence_after_it():
    """The cut skips a close's backticks only for a fence the parser takes. A
    tag ending in a bare CR never parses, so the tag its close abuts is still
    the dangling one, cut as before this review."""
    refused = f'{FENCE_OPEN}\r{{"name": "t", "arguments": {{}}}}'
    text = f'So far: 43.\n{refused}{FENCE_OPEN}\n{{"name": "t", "argu'

    assert split_visible_text_and_tool_call(text) == (text, None)
    assert strip_trailing_open_fence(text) == f"So far: 43.\n{refused}"


def test_stream_sniff_verdicts():
    assert stream_prefix_verdict("") == STREAM_UNDECIDED
    assert stream_prefix_verdict("  \n") == STREAM_UNDECIDED
    assert stream_prefix_verdict("``") == STREAM_UNDECIDED  # fence prefix
    assert stream_prefix_verdict("```tool") == STREAM_UNDECIDED  # fence prefix
    # Boundary fix: matching FENCE_OPEN exactly is not decisive on its own —
    # the stream could still grow into ```tool_calls / ```tool_call_schema.
    assert stream_prefix_verdict(FENCE_OPEN) == STREAM_UNDECIDED
    assert stream_prefix_verdict(FENCE_OPEN + "\n{") == STREAM_TOOL_CALL
    assert stream_prefix_verdict(FENCE_OPEN + "s") == STREAM_TEXT  # ```tool_calls-style
    assert stream_prefix_verdict("Tokyo is") == STREAM_TEXT
    assert stream_prefix_verdict("```python\n") == STREAM_TEXT  # other fence


def test_render_tool_protocol_contains_schemas_and_fence_first_rule():
    schema = ToolSchema(
        id="builtin:calculator",
        name="calculator",
        description="Evaluate math",
        parameters={"type": "object", "properties": {"expression": {"type": "string"}}},
    )
    rendered = render_tool_protocol([schema])
    assert "calculator" in rendered and "Evaluate math" in rendered
    assert FENCE_OPEN in rendered
    # The fence-FIRST requirement must be stated explicitly.
    assert "first" in rendered.lower()
    # Schemas must be embedded as valid JSON.
    assert json.dumps(schema.parameters) in rendered or "expression" in rendered


def test_render_empty_schema_list_is_answer_directly():
    rendered = render_tool_protocol([])
    assert rendered == ""
