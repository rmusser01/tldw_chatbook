"""Pure streaming fence-gate: incremental visible text, fence suppression."""

import itertools
import random

import pytest

from tldw_chatbook.Agents.agent_runtime import (
    FENCE_OPEN,
    split_visible_text_and_tool_call,
)
from tldw_chatbook.Agents.agent_stream import StreamGate


def drain(chunks):
    """Feed chunks; return (streamed_visible, full_text, tool_call)."""
    gate = StreamGate()
    streamed = "".join(gate.feed(c) for c in chunks)
    streamed += gate.flush_tail()
    visible, call = gate.result()
    return streamed, gate.full_text, visible, call


def test_plain_text_streams_verbatim():
    streamed, full, visible, call = drain(["Tok", "yo is", " the capital."])
    assert streamed == "Tokyo is the capital."
    assert full == "Tokyo is the capital."
    assert visible == "Tokyo is the capital." and call is None


def test_leading_fence_streams_nothing():
    fence = (
        FENCE_OPEN + '\n{"name": "calculator", "arguments": {"expression": "6*7"}}\n```'
    )
    streamed, full, visible, call = drain([fence[:6], fence[6:20], fence[20:]])
    assert streamed == ""  # nothing visible for a tool turn
    assert full == fence  # loop still gets the full text
    assert call is not None and call.name == "calculator"


def test_leading_fence_split_across_chunks_is_never_partially_shown():
    fence = FENCE_OPEN + '\n{"name": "x", "arguments": {}}\n```'
    gate = StreamGate()
    # First chunk is only "``" — undecided, must not stream.
    assert gate.feed("``") == ""
    assert gate.feed("`tool_call") == ""  # still undecided (could be tool_calls)
    rest = "".join(gate.feed(c) for c in [fence[len(FENCE_OPEN) :]])
    assert rest == "" and gate.flush_tail() == ""


def test_mid_stream_fence_truncates_visible_at_fence():
    tail = (
        FENCE_OPEN + '\n{"name": "calculator", "arguments": {"expression": "1"}}\n```'
    )
    streamed, full, visible, call = drain(["Let me compute. ", tail])
    assert streamed == "Let me compute."  # rstripped prefix, fence content withheld
    assert visible == "Let me compute." and call is not None
    assert full == "Let me compute. " + tail


def test_holdback_prevents_streaming_a_fence_prefix_then_completes():
    # A message ending in text whose tail coincidentally starts like a fence prefix.
    streamed, full, visible, call = drain(["answer ", "``"])
    assert streamed == "answer ``"  # no real fence → tail flushed at end
    assert call is None and visible == "answer ``"


def test_lookalike_fence_is_treated_as_visible_text():
    streamed, full, visible, call = drain(["```python\nprint(1)\n```"])
    assert call is None
    assert streamed == "```python\nprint(1)\n```"


# --- Reviewer repro 1: a whole-turn look-alike fence must never seal the
# gate. `buf.find(FENCE_OPEN)` alone matches "```tool_calls" (plural) and
# "```tool_call_schema", neither of which is a real fence.


def test_lookalike_whole_turn_streams_everything_single_chunk():
    text = "```tool_calls\nSome explanation of the tools available.\n```"
    streamed, full, visible, call = drain([text])
    assert call is None
    assert visible == text
    assert streamed == text


def test_lookalike_whole_turn_streams_everything_char_by_char():
    text = "```tool_calls\nSome explanation of the tools available.\n```"
    streamed, full, visible, call = drain(list(text))
    assert call is None
    assert visible == text
    assert streamed == text


# --- Reviewer repro 2: a malformed mid-stream fence (clean tag line, but
# the JSON body doesn't parse) must not drop the text that follows it —
# `split_visible_text_and_tool_call` scans past it and finds no real fence,
# so the whole turn is visible.


def test_malformed_mid_stream_fence_flushes_everything_single_chunk():
    text = "Before text. ```tool_call\nnot json\n``` after text."
    streamed, full, visible, call = drain([text])
    assert call is None
    assert visible == text
    assert streamed == text


def test_malformed_mid_stream_fence_flushes_everything_char_by_char():
    text = "Before text. ```tool_call\nnot json\n``` after text."
    streamed, full, visible, call = drain(list(text))
    assert call is None
    assert visible == text
    assert streamed == text


# --- Invariant: no matter how a turn is chunked, whatever streamed live
# plus whatever flush_tail() releases at the end must equal the
# authoritative visible text. This is what "finalize is the single
# authority, nothing is ever silently dropped" means operationally.

_INVARIANT_TEXTS = [
    "Tokyo is the capital.",
    FENCE_OPEN + '\n{"name": "x", "arguments": {}}\n```',
    FENCE_OPEN + "\nnot json\n```",
    "Let me compute. "
    + FENCE_OPEN
    + '\n{"name": "calculator", "arguments": {"expression": "1"}}\n```',
    "Before text. ```tool_call\nnot json\n``` after text.",
    "```tool_calls\nSome explanation of the tools available.\n```",
    "```python\nprint(1)\n```",
    "answer ``",
    "Visible prefix "
    + FENCE_OPEN
    + '\u2003\n{"name":"example","arguments":{}}\n'
    + "`" * 3,
    # A disproven look-alike immediately followed by a genuine confirmed
    # fence — stresses whitespace-holdback interacting with two candidates.
    "```tool_calls\n``` Actually, let me call it: "
    + FENCE_OPEN
    + '\n{"name": "x", "arguments": {}}\n```',
]


def _chunkings(text):
    yield [text]
    yield list(text)
    mid = len(text) // 2
    if 0 < mid < len(text):
        yield [text[:mid], text[mid:]]


@pytest.mark.parametrize("text", _INVARIANT_TEXTS)
def test_streamed_plus_tail_always_equals_visible(text):
    for chunks in _chunkings(text):
        gate = StreamGate()
        streamed = "".join(gate.feed(c) for c in chunks)
        tail = gate.flush_tail()
        visible, _call = gate.result()
        assert streamed + tail == visible, chunks


@pytest.mark.parametrize(
    ("prefix", "chunk", "suffix"),
    [
        ("", "word", ""),
        ("", "    ", "visible"),
        ("Visible before " + FENCE_OPEN, " \t  ", "s remain visible"),
        (
            "Visible before " + FENCE_OPEN,
            " \t  ",
            '\n{"name":"example","arguments":{}}\n```',
        ),
    ],
)
def test_small_deltas_do_bounded_scan_and_copy_work(prefix, chunk, suffix):
    """Count ranges copied/searched by the live gate, independent of CPU speed."""
    searched = 0
    combined = 0

    class CountedDelta(str):
        def __add__(self, other):
            nonlocal combined
            combined += len(self) + len(other)
            return CountedDelta(str.__add__(self, other))

        def __radd__(self, other):
            nonlocal combined
            combined += len(other) + len(self)
            return CountedDelta(str.__add__(other, self))

        def find(self, needle, start=0):
            nonlocal searched
            searched += len(self) - start
            return super().find(needle, start)

    for count in (1000, 4000):
        gate = StreamGate()
        searched = combined = 0
        chunks = [prefix, *([chunk] * count), suffix]
        live = "".join(gate.feed(CountedDelta(part)) for part in chunks)
        raw = "".join(chunks)
        expected, _ = gate.result()
        assert live + gate.flush_tail() == expected
        assert gate.full_text == raw
        assert combined <= len(raw) + (count + 2) * len(FENCE_OPEN)
        assert searched <= len(raw) + (count + 2) * len(FENCE_OPEN)


# --- TASK-46263: the gate holds back only text that can still become the tag.
#
# feed() used to keep the last len(FENCE_OPEN) - 1 characters it had received,
# whatever they were, so a reply was shown 11 characters late until the stream
# ended. Only an ending that is the start of the tag can turn into a tag split
# across chunks, so only such an ending waits; everything before it is out at
# once. The pins below come in two kinds. "Out at once" pins fail on the old
# gate. "Never out" pins hold on both gates, as they must: the protection did
# not change, and they are what stops a later edit from holding too little.

_CALL_BODY = '\n{"name": "calculator", "arguments": {"expression": "6*7"}}\n```'
_TAG_STARTS = [FENCE_OPEN[:size] for size in range(1, len(FENCE_OPEN))]


def _possible_tag_start(text):
    """Return the longest ending of ``text`` that the tag could begin with."""
    for start in reversed(_TAG_STARTS):
        if text.endswith(start):
            return start
    return ""


def _cuts(text, pieces):
    """Yield every way to cut ``text`` into ``pieces`` non-empty chunks."""
    for inner in itertools.combinations(range(1, len(text)), pieces - 1):
        bounds = (0, *inner, len(text))
        yield [text[a:b] for a, b in itertools.pairwise(bounds)]


def test_plain_text_is_returned_by_the_feed_that_received_it():
    gate = StreamGate()
    assert gate.feed("Tok") == "Tok"
    assert gate.feed("yo is") == "yo is"
    assert gate.feed(" the capital.") == " the capital."
    assert gate.flush_tail() == ""


def test_only_trailing_white_space_waits_for_the_next_visible_character():
    gate = StreamGate()
    assert gate.feed("Tokyo ") == "Tokyo"
    assert gate.feed("\n\n") == ""
    assert gate.feed("is") == " \n\nis"
    assert gate.flush_tail() == ""


@pytest.mark.parametrize("split", range(1, len(FENCE_OPEN)))
def test_text_before_a_split_tag_is_out_at_once_and_the_tag_never_is(split):
    gate = StreamGate()
    # The prose leaves with its own chunk; the piece of the tag that came
    # with it does not, and neither does the rest.
    assert gate.feed("Let me compute. " + FENCE_OPEN[:split]) == "Let me compute."
    assert gate.feed(FENCE_OPEN[split:] + _CALL_BODY) == ""
    assert gate.flush_tail() == ""
    visible, call = gate.result()
    assert visible == "Let me compute." and call is not None


@pytest.mark.parametrize("pieces", [2, 3, 4])
@pytest.mark.parametrize(
    "prose",
    ["", "Let me compute. ", "Use `x` here:\n\n", "see `", "``` ", "one "],
    ids=["leading", "prose", "inline-code", "backtick-run", "bare-fence", "em-space"],
)
def test_no_cut_of_the_tag_lets_any_of_it_out_of_feed(prose, pieces):
    """Cut the tag at every position into two, three and four chunks."""
    for tag_chunks in _cuts(FENCE_OPEN, pieces):
        chunks = [prose + tag_chunks[0], *tag_chunks[1:-1], tag_chunks[-1] + _CALL_BODY]
        gate = StreamGate()
        expected, call = split_visible_text_and_tool_call("".join(chunks))
        assert call is not None and expected == prose.rstrip()
        live = ""
        for chunk in chunks:
            live += gate.feed(chunk)
            # Anything of the tag, or of the white space before it, would
            # make the live text stop being the start of the visible text.
            assert expected.startswith(live), (chunks, live)
        assert live == expected, chunks
        assert gate.flush_tail() == "", chunks


@pytest.mark.parametrize("start", _TAG_STARTS)
def test_a_tag_start_that_is_not_a_tag_waits_alone_for_one_chunk(start):
    gate = StreamGate()
    assert gate.feed("answer" + start) == "answer"
    assert gate.feed("!") == start + "!"
    assert gate.flush_tail() == ""


def test_only_the_part_that_can_still_become_the_tag_is_held():
    gate = StreamGate()
    # Four backticks cannot open the tag, three can: one is out at once.
    assert gate.feed("code: ````") == "code: `"
    assert gate.feed("`") == "`"
    # The closing backtick of an inline code span waits for the next chunk.
    assert gate.feed(" then `ls`") == "``` then `ls"
    assert gate.feed(" and go") == "` and go"
    assert gate.flush_tail() == ""


_MARKER_FREE_TEXTS = [
    "Tokyo is the capital.",
    "Run `ls -la`, then ``pip install x``.\n\nDone. ",
    "```python\nprint(1)\n```\n",
    "answer ``",
    "near ```tool_cal` misses ```tool_ca\nll ``` `` `",
    "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 \n\nlast line",
]


@pytest.mark.parametrize("text", _MARKER_FREE_TEXTS)
def test_text_without_a_tag_is_behind_only_by_white_space_and_a_tag_start(text):
    assert FENCE_OPEN not in text
    for chunks in [*_chunkings(text), *_cuts(text, 2), *_cuts(text[:24], 3)]:
        gate = StreamGate()
        fed = live = ""
        for chunk in chunks:
            fed += chunk
            live += gate.feed(chunk)
            settled = fed[: len(fed) - len(_possible_tag_start(fed))]
            assert live == settled.rstrip(), (chunks, fed)


@pytest.mark.parametrize("text", _INVARIANT_TEXTS)
def test_live_text_is_at_every_step_the_start_of_the_final_visible_text(text):
    expected, _call = split_visible_text_and_tool_call(text)
    for chunks in [*_chunkings(text), *_cuts(text, 2)]:
        gate = StreamGate()
        live = ""
        for chunk in chunks:
            live += gate.feed(chunk)
            assert expected.startswith(live), (chunks, live)
        assert live + gate.flush_tail() == expected, chunks


@pytest.mark.parametrize(
    "chunk",
    ["`", "``", "ab`", "word ```", FENCE_OPEN[:-1]],
    ids=["backtick", "two-backticks", "ends-in-backtick", "ends-in-fence", "longest"],
)
def test_chunks_that_end_in_a_tag_start_do_bounded_scan_and_copy_work(chunk):
    """Same counters as the small-delta pin, on the path that holds a tag start."""
    searched = 0
    combined = 0

    class CountedDelta(str):
        def __add__(self, other):
            nonlocal combined
            combined += len(self) + len(other)
            return CountedDelta(str.__add__(self, other))

        def __radd__(self, other):
            nonlocal combined
            combined += len(other) + len(self)
            return CountedDelta(str.__add__(other, self))

        def find(self, needle, start=0):
            nonlocal searched
            searched += len(self) - start
            return super().find(needle, start)

    for count in (1000, 4000):
        gate = StreamGate()
        searched = combined = 0
        live = "".join(gate.feed(CountedDelta(chunk)) for _ in range(count))
        raw = chunk * count
        expected, _ = gate.result()
        assert live + gate.flush_tail() == expected == raw
        assert combined <= len(raw) + count * len(FENCE_OPEN)
        assert searched <= len(raw) + count * len(FENCE_OPEN)


_DANGLING = {
    "cut-off": 'So far: 43.\n```tool_call\n{"name": "calculator", "argu',
    "unclosed-then-prose": (
        'So far: 43.\n```tool_call\n{"name": "t", "arguments": {}}\nThe answer is 43.'
    ),
    "padded": 'So far: 43.\n```tool_call \t\n{"name": "calculator", "argu',
    # PR #4418 review: a code block's backticks inside the cut-off arguments.
    "backticks": (
        'So far: 43.\n```tool_call\n{"name": "w", "arguments": {"c": "```sh\\nls'
    ),
}


@pytest.mark.parametrize("text", list(_DANGLING.values()), ids=list(_DANGLING))
def test_a_dangling_fence_never_leaves_the_gate(text):
    """TASK-48402 review round 9: with no call parsed, flush_tail released the
    whole reply, cut-off fence and all, into the Console bubble."""
    for chunks in [*_chunkings(text), *_cuts(text, 2)]:
        gate = StreamGate()
        live = ""
        for chunk in chunks:
            live += gate.feed(chunk)
            assert "So far: 43.".startswith(live), (chunks, live)
        assert live + gate.flush_tail() == "So far: 43.", chunks
        assert gate.result() == ("So far: 43.", None)


_PIECES = ["So far.", " ", "\n", "\r", "\u2003", "`", "```", FENCE_OPEN, "s"]
_PIECES += ['{"name": "t", "arguments": {}}', "{bad}", '{"name": "t", "argu']


#: Round 10 (reviewer): a tag the gate released just before a call that parses.
_CALL = '{"name": "t", "arguments": {}}\n```'
_TAG_THEN_CALL = [
    f"A {FENCE_OPEN}{FENCE_OPEN}\n{_CALL}",
    f"A {FENCE_OPEN}  {FENCE_OPEN}\n{_CALL}",
]


def test_live_text_is_always_the_start_of_the_final_text():
    """TASK-48402 review round 9: the final text cuts a trailing dangling fence,
    so the gate must never have streamed a character of one: it holds a tag
    from its first backtick until a non-space character ends the tag line
    (a look-alike) or a line end confirms it, the same padding rule the cut
    uses, and white space before a tag waits for visible text. Round 10: with
    a call parsed the final text is not cut, so a released tag stays in it."""
    rng = random.Random(48402)
    chunkings = [
        chunks
        for text in _TAG_THEN_CALL
        for chunks in [*_chunkings(text), *_cuts(text, 2)]
    ]
    for _ in range(3000):
        text = "".join(rng.choice(_PIECES) for _ in range(rng.randint(1, 10)))
        cuts = sorted(rng.sample(range(1, len(text)), min(3, len(text) - 1)))
        bounds = (0, *cuts, len(text))
        chunkings.append([text[a:b] for a, b in itertools.pairwise(bounds)])
    for chunks in chunkings:
        gate = StreamGate()
        live = "".join(gate.feed(chunk) for chunk in chunks)
        final, _call = gate.result()
        assert final.startswith(live) and live + gate.flush_tail() == final, chunks
