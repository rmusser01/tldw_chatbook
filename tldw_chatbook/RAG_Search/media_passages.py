"""Find the passages of Library media that match a natural-language question.

``search_media_fts5`` answers a search box: every caller gets one row per media
item, holding the start of its text. A question needs the text around the
matching words instead, so callers that ground an answer opt in to this reader.
"""

from __future__ import annotations

import math
import re
import unicodedata
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ..Utils.fts5_match_forms import (
    FTS5_STOPWORDS,
    fts5_query_is_searchable,
    fts5_query_tokens,
    fts5_token_runs,
    quote_fts5_token,
)

_PASSAGE_CHARS = 1200
#: Text kept before the first match, so a passage does not open mid-thought.
_LEAD_CHARS = 200
_MAX_TERMS = 200
_MAX_MEDIA = 100
# Unicode noncharacters: they never occur in stored text.
_OPEN, _CLOSE = "\ufdd0", "\ufdd1"
_MARKED = re.compile(f"{_OPEN}(.*?){_CLOSE}", re.DOTALL)
#: Kana, CJK ideographs and Hangul. Their words are not separated by spaces, so
#: FTS5 indexes a whole run as one token that a question never matches.
_UNSPACED = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")


@dataclass(frozen=True, slots=True)
class MediaPassage:
    """One matching stretch of a media item; ``media`` is its search row."""

    media: Mapping[str, Any]
    text: str
    start: int
    end: int


def _content_words(query: str) -> list[str]:
    """The question's words without function words, each with its plural forms."""
    from ..Library.library_fts_query import expand_keyword_term

    tokens = fts5_query_tokens(query)
    words = [
        token
        for token in tokens
        # "U.S." and "AT&T" are words of several runs; "it's" is a function word.
        if (len(fts5_token_runs(token)) > 1 and not re.search("['\u2019]", token))
        or any(
            run.lower() not in FTS5_STOPWORDS
            and not (len(run) == 1 and run.isascii() and run.isalpha())
            for run in fts5_token_runs(token)
        )
    ]
    terms: dict[str, None] = {}
    # "Who are they?" has only function words; search for those instead.
    for token in words or tokens:
        runs = fts5_token_runs(token)
        for term in expand_keyword_term(runs[0]) if len(runs) == 1 else (token,):
            terms.setdefault(term.lower())
    return list(terms)[:_MAX_TERMS]


def _fold(term: str) -> str:
    """Spell a matched word the way FTS5 compares it: no case, no accents."""
    folded = unicodedata.normalize("NFKD", term.casefold())
    return "".join(c for c in folded if not unicodedata.combining(c)).rstrip("s")


def _marked_text(marked: str) -> tuple[str, list[tuple[int, str]]]:
    """Split ``highlight()`` output into the plain text and its matches."""
    pieces, hits, length = [], [], 0
    for index, piece in enumerate(_MARKED.split(marked)):
        if index % 2:
            hits.append((length, _fold(piece)))
        pieces.append(piece)
        length += len(piece)
    return "".join(pieces), hits


def _windows(
    text: str, hits: list[tuple[int, str]]
) -> list[tuple[int, int, frozenset[str]]]:
    """Cover every match with bounded windows, cut at line or word breaks."""
    if not hits:
        # Only the title matched: the opening is the best guess at the subject.
        return [(0, min(len(text), _PASSAGE_CHARS), frozenset())]
    windows, covered = [], 0
    for position, _ in hits:
        if position < covered:
            continue
        start = max(0, position - _LEAD_CHARS)
        if start:
            line = text.rfind("\n", start, position)
            space = line if line >= 0 else text.find(" ", start, position)
            start = space + 1 if space >= 0 else start
        end = start + _PASSAGE_CHARS
        if end < len(text):
            space = text.rfind(" ", start + _PASSAGE_CHARS // 2, end)
            end = space if space > position else end
        else:
            end = len(text)
        covered = end
        first, last = bisect_left(hits, (start,)), bisect_left(hits, (end,))
        words = frozenset(word for _, word in hits[first:last])
        windows.append((start, end, words))
    return windows


def _matched_media(
    media_db: Any, query: str, media_ids: list[str] | None
) -> Iterable[tuple[Mapping[str, Any], str, list[tuple[int, str]]]]:
    """Yield each matching item, best first, with its text and match positions."""
    unspaced = _UNSPACED.findall(query)
    if unspaced:
        # Match pairs of characters; other scripts in the question match as typed.
        pairs = [
            run[i : i + 2] for run in unspaced for i in range(max(1, len(run) - 1))
        ]
        rest = _UNSPACED.sub(" ", query)
        words = _content_words(rest) if fts5_query_is_searchable(rest) else []
        terms = list(dict.fromkeys((*pairs, *words)))[:_MAX_TERMS]
        pattern = re.compile("|".join(map(re.escape, terms)), re.IGNORECASE)
        scope = f" AND id IN ({','.join('?' * len(media_ids))})" if media_ids else ""
        rows = media_db.execute_query(
            "SELECT id, title, type, author, ingestion_date, content FROM Media "
            f"WHERE deleted = 0 AND is_trash = 0{scope} ORDER BY last_modified DESC, id DESC",
            tuple(media_ids or ()),
        )
        remaining = _MAX_MEDIA
        for row in rows:
            media = dict(row)
            text = media.pop("content") or ""
            hits = [(m.start(), _fold(m[0])) for m in pattern.finditer(text)]
            if hits or pattern.search(media["title"] or ""):
                yield media, text, hits
                remaining -= 1
            if not remaining:
                break
        return
    # Any word may match: the ranking puts passages with more of them first, and a
    # question such as "How much cover was lost?" always has a word the source lacks.
    match = " OR ".join(quote_fts5_token(term) for term in _content_words(query))
    rows, _ = media_db.search_media_db(
        query,
        search_fields=["title", "content"],
        sort_by="relevance",
        media_ids_filter=media_ids,
        results_per_page=_MAX_MEDIA,
        fts_match_query=match,
        include_total=False,
    )
    for media in rows:
        marked = media_db.execute_query(
            "SELECT highlight(media_fts, 1, ?, ?) FROM media_fts "
            "WHERE rowid = ? AND media_fts MATCH ?",
            (_OPEN, _CLOSE, media["id"], match),
        ).fetchone()
        yield media, *_marked_text((marked and marked[0]) or "")


def read_media_passages(
    media_db: Any, query: str, media_ids: list[str] | None, limit: int
) -> list[MediaPassage]:
    """Read the passages that match most of a question's telling words.

    Reads on the calling thread; run it in a database worker.

    Args:
        media_db: The app's ``MediaDatabase``.
        query: The question, as typed.
        media_ids: The only media items to read, or None for all of them.
        limit: Maximum number of passages.

    Returns:
        Passages: the best one of each matching item, best item first, then the
        others by score. A long item therefore does not crowd out the rest.
    """
    if not fts5_query_is_searchable(query):
        return []
    # ponytail: reads each matching item whole, up to 100. That is the most sources
    # an answer can select; an unscoped caller would need an index of passages.
    found = [
        (media, text[start:end], start, end, words)
        for media, text, hits in _matched_media(media_db, query, media_ids)
        for start, end, words in _windows(text, hits)
    ]
    counts = Counter(word for *_, words in found for word in words)
    scored = sorted(
        (
            (sum(math.log1p(len(found) / counts[word]) for word in row[-1]), row)
            for row in found
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    seen: Counter[int] = Counter()
    ranked = []
    for score, (media, text, start, end, _) in scored:
        seen[media["id"]] += 1
        turn = seen[media["id"]]
        rank = (turn > 1, -score / turn)
        ranked.append((rank, MediaPassage(media, text, start, end)))
    ranked.sort(key=lambda item: item[0])
    return [passage for _, passage in ranked[:limit]]


def read_media_openings(
    media_db: Any, media_ids: list[str], limit: int
) -> list[MediaPassage]:
    """Read how each chosen item starts, for a question none of them matches.

    "Summarize this" names no word of the text it is about.

    Args:
        media_db: The app's ``MediaDatabase``; read on the calling thread.
        media_ids: The media items to read.
        limit: Maximum number of openings.

    Returns:
        One passage per item, in the order of ``media_ids``.
    """
    rows = media_db.execute_query(
        "SELECT id, title, type, author, ingestion_date, "
        "substr(content, 1, ?) AS opening FROM Media WHERE deleted = 0 "
        f"AND is_trash = 0 AND id IN ({','.join('?' * len(media_ids))})",
        (_PASSAGE_CHARS, *media_ids),
    )
    found = {str(row["id"]): dict(row) for row in rows}
    openings = []
    for media in (found[key] for key in media_ids if key in found):
        text = media.pop("opening") or ""
        openings.append(MediaPassage(media, text, 0, len(text)))
    return openings[:limit]
