"""Bounded, inert text preparation for saved Watchlists articles."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from html import escape
from time import thread_time

from markdown_it import MarkdownIt

from tldw_chatbook.Subscriptions.article_listening_models import MAX_TEXT_BYTES
from tldw_chatbook.Subscriptions.html_text import (
    _AUTOLINK,
    _DisplayTextExtractor,
    looks_like_html,
    strip_control_characters,
)

CONVERTER = "article-speech-v1"
MAX_CHUNKS = 128
#: CPU seconds for one article's markup. Real 256 KiB articles take well under
#: one; a malformed body can make either parser run for minutes.
MAX_PARSE_SECONDS = 3.0


class ArticleSpeechError(ValueError):
    """Bounded preparation failure suitable for the listening service."""


@dataclass(frozen=True, slots=True)
class PreparedArticleSpeech:
    text: str = field(repr=False)
    sha256: str
    converter: str


def _bounded_bytes(text: str) -> bytes:
    if type(text) is not str or len(text) > MAX_TEXT_BYTES:
        raise ArticleSpeechError("article_text_limit")
    try:
        encoded = text.encode("utf-8")
    except UnicodeError:
        raise ArticleSpeechError("invalid_article_text") from None
    if len(encoded) > MAX_TEXT_BYTES:
        raise ArticleSpeechError("article_text_limit")
    return encoded


class _SpeechTextExtractor(_DisplayTextExtractor):
    def __init__(self) -> None:
        super().__init__(speech=True)
        self._deadline = thread_time() + MAX_PARSE_SECONDS

    def check(self, *_args) -> bool:
        """Stop over the deadline; as a Markdown rule, never match anything."""
        if thread_time() > self._deadline:
            raise ArticleSpeechError("article_text_limit")
        return False

    def handle_data(self, data: str) -> None:
        self.check()
        super().handle_data(data)


def _markdown_text(body: str, parser: _SpeechTextExtractor) -> None:
    # Feed raw HTML through the same parser state across tokens. Text/code tokens
    # have already been decoded by CommonMark and must remain literal text.
    markdown = MarkdownIt("commonmark").enable("table")
    # Joining text pieces takes quadratic time and nothing here needs them joined.
    # Older markdown-it versions name these rules differently, so ignore a miss.
    markdown.inline.ruler2.disable("fragments_join", True)
    markdown.core.ruler.disable("text_join", True)
    markdown.inline.ruler.before("text", "deadline", parser.check)
    # Fed as one piece: an unclosed <script> makes the parser hold and rescan
    # everything after it on every feed.
    pieces = []
    for block in markdown.parse(body):
        for token in block.children if block.type == "inline" else (block,):
            if token.type in {"html_inline", "html_block"}:
                pieces.append(token.content)
            elif token.type in {
                "text",
                "text_special",
                "code_inline",
                "code_block",
                "fence",
            }:
                pieces.append(escape(token.content, quote=False))
            elif token.block or token.type in {"softbreak", "hardbreak"}:
                pieces.append("\n")
    parser.feed("".join(pieces))


def prepare_article_speech(body: str, *, content_format: str) -> PreparedArticleSpeech:
    """Extract visible saved prose. Limits apply both before and after conversion."""
    _bounded_bytes(body)
    if content_format not in ("html", "text", "markdown"):
        raise ArticleSpeechError("unsupported_article_format")
    if content_format == "text" and not looks_like_html(body):
        text = body
    else:
        parser = _SpeechTextExtractor()
        try:
            if content_format == "markdown":
                _markdown_text(body, parser)
            else:
                # html.parser reads <https://...> as an unknown tag and drops it.
                parser.feed(_AUTOLINK.sub(r"\1", body))
            parser.close()
        except ArticleSpeechError:
            raise
        except (AssertionError, ValueError, RecursionError):
            raise ArticleSpeechError("invalid_article_markup") from None
        text = parser.text()
    text = strip_control_characters(text).strip()
    if not text:
        raise ArticleSpeechError("empty_article")
    return PreparedArticleSpeech(
        text, sha256(_bounded_bytes(text)).hexdigest(), CONVERTER
    )


def article_chunks(text: str) -> list[str]:
    """Split the complete snapshot into the bounded provider submission sequence."""
    from tldw_chatbook.Subscriptions.briefing_audio import _hard_split_piece

    _bounded_bytes(text)
    if not text.strip():
        raise ArticleSpeechError("empty_article")
    chunks = [piece for piece in _hard_split_piece(text) if piece.strip()]
    if len(chunks) > MAX_CHUNKS:
        raise ArticleSpeechError("article_chunk_limit")
    return chunks


def prepare_saved_text(body: str, kind: str | None, fmt: str | None) -> str:
    """Store preparation callback. Empty prose becomes an unavailable placeholder."""
    try:
        speech = prepare_article_speech(body, content_format=fmt or "text")
    except ValueError as error:
        if error.args == ("empty_article",):
            return ""
        raise
    article_chunks(speech.text)
    return speech.text
