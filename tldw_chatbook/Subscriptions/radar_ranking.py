"""Explainable, local ordering of a watch's stored discoveries (ADR-418)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..DB.research_radar import RadarStore
from ..Utils.input_validation import validate_text_input
from .radar_history import notices_for

if TYPE_CHECKING:
    from ..DB.Subscriptions_DB import SubscriptionsDB

WEIGHTS = {"relevant": 2.0, "already-known": -1.0, "irrelevant": -2.0}
STOP = set(
    "the and for with from under about this that how can are does what which was into using".split()
)
Encoder = Callable[[list[str]], Sequence[Sequence[float]]]


@dataclass(frozen=True)
class Ranked:
    item_id: int
    title: str
    url: str
    score: float
    reason: str
    decision: str | None
    seed: bool
    suggestions: tuple[str, ...]
    citations: tuple[str, ...]


def _change(db, source, item, *, decision=None, seed=None):
    with db.transaction(immediate=True) as conn:
        if not conn.execute(
            """SELECT 1 FROM radar_observations o JOIN subscription_items i
            ON i.id=o.item_id AND i.subscription_id=o.source_id
            WHERE o.source_id=? AND o.item_id=?""",
            (source, item),
        ).fetchone():
            raise ValueError("Paper outside this watch")
        conn.execute(
            """INSERT INTO radar_choices(source_id,item_id,decision,seed)
            VALUES(?,?,?,?) ON CONFLICT(source_id,item_id) DO UPDATE SET
            decision=CASE WHEN ? THEN excluded.decision ELSE decision END,
            seed=CASE WHEN ? THEN excluded.seed ELSE seed END""",
            (source, item, decision, bool(seed), seed is None, seed is not None),
        )


def decide(db: SubscriptionsDB, source: int, item: int, decision: str | None) -> None:
    """Replace one local judgment, or undo it with None."""
    if decision is not None and decision not in WEIGHTS:
        raise ValueError("Unknown feedback")
    _change(db, source, item, decision=decision)


def set_seed(db: SubscriptionsDB, source: int, item: int, enabled: bool) -> None:
    """Change the example set independently of relevance and reading state."""
    if type(enabled) is not bool:
        raise ValueError("Expected a seed switch")
    _change(db, source, item, seed=enabled)


def reset(db: SubscriptionsDB, source: int) -> None:
    """Clear only this source's judgments. Preserve selected examples."""
    with db.transaction(immediate=True) as conn:
        conn.execute(
            "DELETE FROM radar_choices WHERE source_id=? AND seed=0", (source,)
        )
        conn.execute(
            "UPDATE radar_choices SET decision=NULL WHERE source_id=?", (source,)
        )


def _words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def _local_vectors(texts):
    from ..Utils.optional_deps import check_dependency

    if not check_dependency("sklearn", "scikit-learn"):
        raise ImportError
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    matrix = TfidfVectorizer(max_features=12000, stop_words="english").fit_transform(
        texts
    )
    dims = min(32, math.isqrt(len(texts)), matrix.shape[1] - 1)
    if dims < 2:
        raise ValueError("Insufficient corpus")
    return TruncatedSVD(n_components=dims, random_state=0).fit_transform(matrix)


def _unit(vector):
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or not norm:
        raise ValueError("Invalid embedding")
    return [v / norm for v in vector]


def _similarity(a, b):
    return max(0.0, sum(x * y for x, y in zip(a, b, strict=True)))


def _references(raw):
    try:
        refs = json.loads(raw or "{}").get("radar_references")
    except (ValueError, AttributeError, TypeError):
        return ()
    if not isinstance(refs, list):
        return ()
    return tuple(
        x
        for x in refs[:25]
        if isinstance(x, str) and re.fullmatch(r"https://openalex\.org/W[0-9]{1,20}", x)
    )


def rank(
    db: SubscriptionsDB,
    source: int,
    *,
    question: str = "",
    semantic: bool = False,
    encoder: Encoder | None = None,
) -> list[Ranked]:
    """Rank every non-excluded reader item. Local embeddings require explicit opt-in."""
    profile = RadarStore(db).get(source).profile
    query = question.strip() or profile.query
    if not query.isprintable() or not validate_text_input(query, max_length=512):
        raise ValueError("Invalid question")
    terms = set(_words(query))
    rows = []
    texts = [query]
    for row in db.conn.execute(
        """SELECT i.id,i.title,i.url,i.content,i.extracted_data,c.decision,c.seed
        FROM subscription_items i LEFT JOIN radar_choices c
        ON c.source_id=i.subscription_id AND c.item_id=i.id
        WHERE i.subscription_id=? AND i.id IN (SELECT item_id FROM radar_observations
        WHERE source_id=?) ORDER BY i.id""",
        (source, source),
    ):
        text = f"{row['title'] or ''} {row['content'] or ''}".casefold()
        if any(term.casefold() in text for term in profile.exclusions):
            continue
        rows.append(row)
        texts.append(text[:6000])
    words = [Counter(_words(text)) for text in texts]
    seeds = [i for i, row in enumerate(rows, 1) if row["seed"]]
    # One aggregate local preference vector keeps the cost linear in votes.
    preference = Counter()
    votes = 0
    for i, row in enumerate(rows, 1):
        if row["decision"] in ("relevant", "irrelevant"):
            votes += 1
            sign = 1 if row["decision"] == "relevant" else -1
            preference.update({w: sign for w in words[i] if w not in STOP})
    vectors = None
    if semantic is True and rows:
        try:
            candidate = [_unit(v) for v in (encoder or _local_vectors)(texts)]
            if len(candidate) == len(texts) and len({len(v) for v in candidate}) == 1:
                vectors = candidate
        except Exception:  # noqa: BLE001 - optional numerical backend can fail to load
            pass

    def similarity(i, j):
        if vectors:
            return _similarity(vectors[i], vectors[j])
        return len(words[i].keys() & words[j].keys()) / max(
            1, len(words[i].keys() | words[j].keys())
        )

    notices = notices_for(db, [row["id"] for row in rows])
    results = []
    for i, row in enumerate(rows, 1):
        hits = sorted(terms.intersection(words[i]))
        score = len(hits) / max(1, len(terms))
        reasons = [f"Matched {', '.join(hits) or 'no terms'} (+{score:.2f})"]
        if notice := notices.get(row["id"]):
            # The order is unchanged. Say first why the paper needs a check.
            reasons.insert(0, "Notice: " + ", ".join(sorted({n[0] for n in notice})))
        if vectors:
            sim = similarity(i, 0)
            score += sim
            reasons.append(f"local semantic similarity +{sim:.2f}")
        else:
            reasons.append(
                "offline terms"
                if not semantic
                else "semantic unavailable · offline terms"
            )
        if seeds:
            sim, seed = max((similarity(i, j), j) for j in seeds)
            score += sim
            reasons.append(f"seed #{rows[seed - 1]['id']} similarity +{sim:.2f}")
        decision = row["decision"]
        if decision:
            score += WEIGHTS[decision]
            reasons.append(f"{decision} {WEIGHTS[decision]:+.2f}")
        elif votes:
            adjustment = (
                0.4
                * sum(preference[w] for w in words[i])
                / (votes * max(1, len(words[i])))
            )
            if adjustment:
                score += adjustment
                reasons.append(f"terms shared with rated papers {adjustment:+.3f}")
        suggestions = tuple(
            w
            for w, _ in words[i].most_common()
            if len(w) > 3 and w not in terms | STOP and w.isalpha()
        )[:4]
        results.append(
            Ranked(
                row["id"],
                row["title"] or "Untitled",
                row["url"],
                score,
                " · ".join(reasons),
                decision,
                bool(row["seed"]),
                suggestions,
                _references(row["extracted_data"]),
            )
        )
    return sorted(results, key=lambda r: (-r.score, r.item_id))
