"""TASK-46537: what one streamed text update asks the screen to lay out.

A layout request from any widget lays out the whole screen, and the cost of
that pass grows with the number of mounted turns. While a reply streams, the
last paragraph is re-written on every update. On the base build each update
asked for a layout whether or not the paragraph's height changed, and every
update that did change it was followed by a second whole-screen pass, asked
for when the paragraph, its Markdown widget and the transcript recorded their
new size (154 passes per 400-word reply where 47 changed anything).

These cases drive a real ``ConsoleTranscript`` the way a stream does and count
``Compositor.reflow`` calls, which is one call per whole-screen pass.
"""

from __future__ import annotations

import importlib.util

import pytest
from textual._compositor import Compositor
from textual.app import App, ComposeResult
from textual.content import Content
from textual.geometry import Size
from textual.widget import Widget
from textual.widgets import Markdown, Static
from textual.widgets._markdown import MarkdownParagraph

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
)
from tldw_chatbook.Widgets.Console import transcript_layout
from tldw_chatbook.Widgets.Console.console_transcript import (
    ConsoleRoleplayMarkdown,
    ConsoleTranscript,
    _console_roleplay_blocks,
)
from tldw_chatbook.Widgets.Console.transcript_layout import (
    ConsoleStreamedParagraphMixin,
    TranscriptSettledSizeMixin,
    textual_size_hook_is_compatible,
)

_WORDS = [f"word{index:03d}" for index in range(400)]


class _TranscriptHost(ConsolidatedCSSApp):
    """A real transcript under the app's stylesheets.

    Without them a turn does not take its height from its content, so nothing
    above the Markdown widget would change size while a reply streams.
    """

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def __init__(self) -> None:
        super().__init__()
        self.app_config = {}

    def compose(self) -> ComposeResult:
        yield ConsoleTranscript(id="console-native-transcript")


def _assistant(content: str, status: str = "streaming") -> ConsoleChatMessage:
    return ConsoleChatMessage(
        role=ConsoleMessageRole.ASSISTANT, content=content, status=status, id="a1"
    )


def _text(words: int) -> str:
    return " ".join(_WORDS[:words])


async def _stream(pilot, transcript: ConsoleTranscript, content: str) -> None:
    """Apply one streamed update and let it settle."""
    transcript.set_messages([_assistant(content)])
    await transcript.refresh_messages()
    for _ in range(4):
        await pilot.pause()


def _paragraph(transcript: ConsoleTranscript) -> MarkdownParagraph:
    markdown = transcript.query_one("#console-message-a1").query_one(Markdown)
    return markdown.query(MarkdownParagraph).last()


def _screen_text(app: App) -> str:
    return "\n".join(
        "".join(segment.text for segment in strip._segments)
        for strip in app.screen._compositor.render_strips()
    )


class _Passes:
    """Whole-screen layout passes: every ``Compositor.reflow`` while counting."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.count = 0
        reflow = Compositor.reflow

        def counting(compositor, parent, size):
            self.count += 1
            return reflow(compositor, parent, size)

        monkeypatch.setattr(Compositor, "reflow", counting)


def _words_on_one_more_line(paragraph: MarkdownParagraph, words: int) -> int:
    """The smallest word count that wraps to one more line than ``words``."""
    width = paragraph.outer_size.width - paragraph.styles.gutter.width
    lines = Content(_text(words)).get_height(paragraph.styles, width)
    for count in range(words + 1, len(_WORDS)):
        if Content(_text(count)).get_height(paragraph.styles, width) > lines:
            return count
    raise AssertionError("the sample text never wrapped")


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_an_update_that_keeps_the_height_repaints_without_a_layout(
    monkeypatch,
) -> None:
    app = _TranscriptHost()
    async with app.run_test(size=(80, 30)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _stream(pilot, transcript, _text(2))
        paragraph = _paragraph(transcript)
        assert isinstance(paragraph, ConsoleStreamedParagraphMixin)
        height = paragraph.outer_size.height
        assert _words_on_one_more_line(paragraph, 2) > 4, "the sample wraps too soon"

        passes = _Passes(monkeypatch)
        await _stream(pilot, transcript, _text(3))
        await _stream(pilot, transcript, _text(4))

        assert passes.count == 0, "a streamed update of unchanged height laid out"
        assert _paragraph(transcript) is paragraph
        assert paragraph.outer_size.height == height
        assert _WORDS[3] in _screen_text(app), "the new text was not painted"


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_an_update_that_adds_a_line_lays_out_once(monkeypatch) -> None:
    app = _TranscriptHost()
    async with app.run_test(size=(80, 30)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _stream(pilot, transcript, _text(2))
        paragraph = _paragraph(transcript)
        height = paragraph.outer_size.height
        longer = _words_on_one_more_line(paragraph, 2)

        passes = _Passes(monkeypatch)
        await _stream(pilot, transcript, _text(longer))

        assert _paragraph(transcript) is paragraph
        assert paragraph.outer_size.height == height + 1, "the row did not grow"
        assert _WORDS[longer - 1] in _screen_text(app)
        assert passes.count == 1, (
            f"a streamed line took {passes.count} whole-screen passes; the second "
            "is the one a recorded size asks for"
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_the_streamed_paragraph_and_every_ancestor_settle_their_size() -> None:
    """One widget on the chain that still asks brings the second pass back."""
    app = _TranscriptHost()
    async with app.run_test(size=(80, 30)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _stream(pilot, transcript, _text(6))
        paragraph = _paragraph(transcript)
        chain = [paragraph]
        for node in paragraph.ancestors:
            chain.append(node)
            if node is transcript:
                break
        assert chain[-1] is transcript
        asking = [
            type(node).__name__
            for node in chain
            if not isinstance(node, TranscriptSettledSizeMixin)
            or not node._size_echo_is_redundant()
            or type(node)._size_updated is Widget._size_updated
        ]
        assert not asking, (
            f"{asking} between the streamed paragraph and the transcript still ask "
            "for a layout when their size is recorded"
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_a_first_overflow_shows_the_scrollbar_and_follows_the_tail() -> None:
    """The transcript records its size without a layout; its scrollbar must not
    depend on the pass that used to follow."""
    app = _TranscriptHost()
    async with app.run_test(size=(80, 30)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _stream(pilot, transcript, _text(4))
        assert not transcript.show_vertical_scrollbar
        assert transcript.max_scroll_y == 0

        for words in (120, 240, 400):
            await _stream(pilot, transcript, _text(words))

        assert transcript.virtual_size.height > transcript.container_size.height
        assert transcript.show_vertical_scrollbar
        assert transcript.vertical_scrollbar.display
        assert (
            transcript.vertical_scrollbar.window_virtual_size
            == transcript.virtual_size.height
        )
        assert transcript.scroll_y == transcript.max_scroll_y > 0
        assert _WORDS[399] in _screen_text(app), "the last line is not on screen"


def _witness(app: App, transcript: ConsoleTranscript) -> tuple:
    """Every box under the transcript, its scroll state and the painted screen."""
    return (
        [
            (
                type(node).__name__,
                node.id or "",
                tuple(node.region),
                tuple(node.virtual_size),
            )
            for node in (transcript, *transcript.query("*"))
        ],
        (
            transcript.scroll_y,
            transcript.max_scroll_y,
            transcript.show_vertical_scrollbar,
        ),
        _screen_text(app),
    )


async def _streamed_witnesses(steps: list[int]) -> list[tuple]:
    app = _TranscriptHost()
    witnesses = []
    async with app.run_test(size=(80, 30)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        for words in steps:
            await _stream(pilot, transcript, _text(words))
            witnesses.append(_witness(app, transcript))
    return witnesses


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_every_streamed_step_matches_textuals_own_layout(monkeypatch) -> None:
    """The same stream, laid out Textual's way on every update, as the reference.

    The steps cross line ends and stay inside lines, fill the transcript, bring
    its scrollbar in and scroll it, so a skipped layout that mattered would
    leave a box, the scroll position or the painted text behind.
    """
    steps = [2, 3, 5, 9, 10, 11, 18, 19, 27, 40, 41, 80, 160, 161, 240, 241, 320, 400]
    settled = await _streamed_witnesses(steps)

    paragraph = _console_roleplay_blocks["paragraph_open"]
    monkeypatch.setattr(
        ConsoleStreamedParagraphMixin,
        "_wraps_to_laid_out_height",
        lambda self, content: False,
    )
    for owner in (paragraph, ConsoleRoleplayMarkdown):
        monkeypatch.setattr(
            owner, "_size_echo_is_redundant", lambda self: False, raising=False
        )
    monkeypatch.setattr(ConsoleTranscript, "settles_size_when_scrolling", False)
    reference = await _streamed_witnesses(steps)

    for words, ours, theirs in zip(steps, settled, reference, strict=True):
        assert ours == theirs, f"the screen differs after {words} streamed words"
    assert settled[-1][1][2], "the stream never overflowed the transcript"
    assert settled[0] != settled[-1]


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_a_width_change_in_flight_lays_out_with_the_new_text() -> None:
    """The height check reads the last layout; a pending one must still win."""
    app = _TranscriptHost()
    async with app.run_test(size=(80, 30)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _stream(pilot, transcript, _text(2))
        paragraph = _paragraph(transcript)
        wide = paragraph.outer_size.width - paragraph.styles.gutter.width
        words = _words_on_one_more_line(paragraph, 2) - 1
        one_line = Content(_text(words))
        assert one_line.get_height(paragraph.styles, wide) == 1

        # Narrow the transcript and, before that layout runs, show text that
        # still fits the old width in one line.
        transcript.styles.width = 30
        assert paragraph._wraps_to_laid_out_height(one_line)
        paragraph.update(one_line)
        for _ in range(4):
            await pilot.pause()

        narrow = paragraph.outer_size.width - paragraph.styles.gutter.width
        assert narrow < wide
        lines = one_line.get_height(paragraph.styles, narrow)
        assert lines > 1
        assert paragraph.outer_size.height - paragraph.styles.gutter.height == lines
        assert _WORDS[words - 1] in _screen_text(app)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_the_height_check_declines_what_it_cannot_establish() -> None:
    app = _TranscriptHost()
    async with app.run_test(size=(80, 30)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _stream(pilot, transcript, _text(2))
        paragraph = _paragraph(transcript)
        same = Content(_text(3))
        assert paragraph._wraps_to_laid_out_height(same)
        # Not a Visual: Textual has to convert it first.
        assert not paragraph._wraps_to_laid_out_height(_text(3))
        # An auto width is set by the text itself.
        paragraph.styles.width = "auto"
        assert not paragraph._wraps_to_laid_out_height(same)
        paragraph.styles.width = "1fr"
        assert paragraph._wraps_to_laid_out_height(same)
        # Detached: there is no layout to compare with.
        await paragraph.remove()
        assert not paragraph._wraps_to_laid_out_height(same)


# -- Textual's private size hook ---------------------------------------------


def test_textuals_size_hook_has_the_shape_the_transcript_overrides() -> None:
    assert textual_size_hook_is_compatible(), (
        "textual.widget.Widget._size_updated no longer takes (self, size, "
        "virtual_size, container_size, layout). TranscriptSettledSizeMixin has "
        "switched itself off; read the new hook before re-enabling it."
    )
    assert "_size_updated" in vars(TranscriptSettledSizeMixin)


def test_the_size_hook_check_refuses_another_shape() -> None:
    class Renamed:
        def _size_updated(self, size, virtual_size, container_size):
            return True

    class Extended:
        def _size_updated(self, size, virtual_size, container_size, layout, extra):
            return True

    class Missing:
        pass

    assert not textual_size_hook_is_compatible(Renamed)
    assert not textual_size_hook_is_compatible(Extended)
    assert not textual_size_hook_is_compatible(Missing)


def test_another_hook_shape_leaves_textuals_own_behaviour(monkeypatch) -> None:
    """The module, loaded against a Textual whose hook changed, overrides nothing."""

    def other_shape(self, size, virtual_size, container_size, layout=True, extra=None):
        return False

    monkeypatch.setattr(Widget, "_size_updated", other_shape)
    spec = importlib.util.spec_from_file_location(
        "transcript_layout_other_textual", transcript_layout.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert not module._SIZE_HOOK_COMPATIBLE
    for mixin in (
        module.TranscriptSettledSizeMixin,
        module.SettledScrollSizeMixin,
        module.ConsoleStreamedParagraphMixin,
    ):
        assert "_size_updated" not in vars(mixin)

        class Probe(mixin, Static):
            pass

        assert Probe._size_updated is other_shape


class _PlainHost(App):
    def compose(self) -> ComposeResult:
        yield Static("plain", id="plain")


@pytest.mark.asyncio
async def test_textual_records_a_size_without_a_layout_when_told_to(
    monkeypatch,
) -> None:
    """What ``layout=False`` means to Textual itself, on a widget of its own."""
    app = _PlainHost()
    async with app.run_test(size=(40, 10)) as pilot:
        await pilot.pause()
        plain = app.query_one("#plain", Static)
        requests: list[dict] = []
        refresh = plain.refresh

        def recording(*args, **kwargs):
            requests.append(kwargs)
            return refresh(*args, **kwargs)

        monkeypatch.setattr(plain, "refresh", recording)
        first = Size(21, 3)
        assert plain._size_updated(first, first, first, layout=False)
        assert plain.virtual_size == first
        assert plain.outer_size == first
        assert not any(request.get("layout") for request in requests)

        second = Size(22, 4)
        assert plain._size_updated(second, second, second)
        assert plain.virtual_size == second
        assert any(request.get("layout") for request in requests)
