"""Conservative, user-initiated comparisons of two source-local paper cards."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from itertools import batched

from .radar_cards import Passage
from .radar_review import MAX_SELECTED, Paper, paper_batch, papers_for


@dataclass(frozen=True)
class Pair:
    source: int
    first: int
    second: int
    fingerprint: str
    kind: str
    status: str
    text: str


def _field(paper, field):
    passage = paper.card.passage(field) if paper.card else None
    return " ".join(passage.quote.casefold().split()) if passage else ""


def _outcome(text):
    """Accept a single explicit endpoint and direction. Abstain on qualifiers."""
    match = re.fullmatch(
        r"([\w -]+?) (increased|improved|decreased|declined|worsened)\.?", text
    )
    if not match or re.search(
        r"\b(may|might|not|never|possibly|probably|perhaps|could|and|or|no)\b", text
    ):
        return None
    endpoint, verb = match.groups()
    # Increasing an endpoint such as pain does not imply improvement.
    scale = "amount" if verb in ("increased", "decreased") else "quality"
    return endpoint, scale, verb in ("increased", "improved")


CLASSIFIER_VERSION = "context-4"


def _intact_finding(paper: Paper) -> bool:
    """Require the server's sentence boundaries and an unambiguous local span."""
    finding = paper.card.passage("findings") if paper.card else None
    if not finding or finding.section != "abstract":
        return False
    return finding.intact_in(paper.abstract, truncated=paper.abstract_truncated)


def _intact_context(paper: Paper) -> bool:
    """Require complete study descriptions, allowing a shared method/sample sentence."""
    if not paper.card:
        return False
    text = paper.abstract
    method, sample, question = (
        paper.card.passage(k) for k in ("method", "sample", "question")
    )
    if any(
        not span or span.section != "abstract" or not span.unique_in(text)
        for span in (method, sample, question)
    ):
        return False

    def whole(start: int, end: int) -> bool:
        if text[end : end + 1] in (".", "!", "?"):
            end += 1
        return Passage("abstract", start, text[start:end]).intact_in(
            text, truncated=paper.abstract_truncated
        )

    if not whole(question.start, question.end):
        return False
    first, second = sorted((method, sample), key=lambda span: span.start)
    if first.end > second.start:
        return False
    if whole(first.start, first.end) and whole(second.start, second.end):
        return True
    return text[first.end : second.start].isspace() and whole(first.start, second.end)


def _population(sample: str) -> str:
    """Remove a leading sample count while retaining age ranges and qualifiers."""
    sample = re.sub(r"\s*\(n\s*=\s*[\d,]+\)\.?$", "", sample)
    population = re.sub(
        r"^(?:n\s*=\s*)?\d[\d,]*\s+(?!(?:years?|months?|weeks?|days?|yrs?|y/o)\b)(?=[a-z])",
        "",
        sample,
    ).strip(" .")
    if not re.search(r"[a-z]", population) or re.fullmatch(
        r"(?:n\s*=?\s*\d+|people|subjects|participants|patients|individuals|volunteers|unknown|not reported)",
        population,
    ):
        return ""
    return population


def _assessment(left: Paper, right: Paper) -> tuple[str, str]:
    """Require matching quoted context before comparing outcome directions."""
    if left.notices or right.notices or left.work == right.work:
        return "incomparable", "Check editorial history and distinct works."
    population, other = (_population(_field(p, "sample")) for p in (left, right))
    if not population or population != other:
        return (
            "incomparable",
            "Population missing or different. Sample counts alone are insufficient.",
        )
    method = _field(left, "method")
    if not method or method != _field(right, "method"):
        return "incomparable", "Study methods missing or different."
    question = _field(left, "question")
    # Exact matching avoids inferring intervention equivalence from related terms.
    if (
        question != _field(right, "question")
        or not re.fullmatch(
            r"(?:does|did|do|can|will) .+? (?:help|affect|improve|reduce|increase|decrease|change|prevent|alter|influence|impact|lower|raise|enhance|worsen)(?: .+)?[?.]?",
            question,
        )
        or re.search(
            r"\b(it|this|they|intervention|treatment|not|no|never)\b", question
        )
    ):
        return "incomparable", "Intervention context missing, ambiguous or different."
    if not all(_intact_context(p) for p in (left, right)):
        return (
            "uncertain",
            "Review the full study context. A label is incomplete or ambiguous.",
        )
    if not all(_intact_finding(p) for p in (left, right)):
        return (
            "uncertain",
            "Review the full finding in context. Its sentence is incomplete or ambiguous.",
        )
    a, b = (_outcome(_field(p, "findings")) for p in (left, right))
    if not a or not b:
        return "uncertain", "Endpoint or direction is missing, qualified or ambiguous."
    if a[:2] != b[:2]:
        return "incomparable", "Reported endpoints differ."
    return (
        "replication" if a[2] == b[2] else "contradiction"
    ), "Review both quotations before deciding."


def classify(left: Paper, right: Paper) -> str:
    """Return a suggestion only. A human decides whether to retain it."""
    return _assessment(left, right)[0]


def _resolve(db, source, a, b):
    left, right = papers_for(db, source, (a, b))
    row = db.conn.execute(
        """SELECT fingerprint,decision FROM radar_pairs
        WHERE source_id=? AND first_item=? AND second_item=?""",
        (source, a, b),
    ).fetchone()
    return _pair(source, left, right, row)


def _pair(source: int, left: Paper, right: Paper, row) -> Pair:
    if left.work == right.work:
        raise ValueError("Choose two distinct works")
    kind, reason = _assessment(left, right)
    key = hashlib.sha256(
        json.dumps(
            [CLASSIFIER_VERSION, kind, asdict(left), asdict(right)], sort_keys=True
        ).encode()
    ).hexdigest()
    status = row["decision"] if row and row["fingerprint"] == key else "candidate"
    lines = [f"{status.title()} · {kind} · {reason}"]
    for paper in (left, right):
        version = f"v{paper.version}" if paper.version else "version unknown"
        lines.append(
            f"[item {paper.item}] {paper.title} · {paper.provider} {version} · {paper.url}"
        )
        if paper.notices:
            lines.append("Editorial notice · review history. Earlier judgment invalid.")
        elif paper.card:
            lines.append(paper.card.render(reported_only=True))
            if not _intact_finding(paper) or not _intact_context(paper):
                lines.append("Source abstract · " + paper.abstract)
        else:
            lines.append("No ready card.")
    return Pair(source, left.item, right.item, key, kind, status, "\n".join(lines))


def validate_pair(db, pair: Pair) -> None:
    """Reject a superseded card or concurrent decision without writing a row."""
    with db.transaction():
        if _resolve(db, pair.source, pair.first, pair.second) != pair:
            raise ValueError("Pair changed")


def inspect_pair(db, source: int, first: int, second: int) -> Pair:
    """Remember only the two paper identities and digest for later review."""
    a, b = sorted((first, second))
    with db.transaction(immediate=True) as conn:
        pair = _resolve(db, source, a, b)
        conn.execute(
            """INSERT INTO radar_pairs VALUES(?,?,?,?,'candidate')
            ON CONFLICT(source_id,first_item,second_item) DO UPDATE SET
            fingerprint=excluded.fingerprint,decision='candidate'
            WHERE fingerprint<>excluded.fingerprint""",
            (source, a, b, pair.fingerprint),
        )
        return pair


def judge(db, pair: Pair, decision: str) -> Pair:
    """Fence both late editorial changes and concurrent human reviews."""
    if decision not in ("confirmed", "dismissed"):
        raise ValueError("Invalid decision")
    with db.transaction(immediate=True) as conn:
        current = _resolve(db, pair.source, pair.first, pair.second)
        if current != pair or current.kind not in ("replication", "contradiction"):
            raise ValueError("Review a comparable, current pair")
        cursor = conn.execute(
            """UPDATE radar_pairs SET decision=? WHERE source_id=? AND first_item=?
            AND second_item=? AND fingerprint=? AND decision=?""",
            (
                decision,
                pair.source,
                pair.first,
                pair.second,
                pair.fingerprint,
                pair.status,
            ),
        )
        if not cursor.rowcount:
            raise ValueError("Review expired")
        return _resolve(db, pair.source, pair.first, pair.second)


def current_pairs(db, items: list[int]) -> list[Pair]:
    """Return only judgments that still match both selected inputs."""
    if len(items) < 2:
        return []
    pairs = []
    with db.artifact_read_snapshot() as conn:
        rows = conn.execute(
            """WITH chosen AS (SELECT value FROM json_each(?))
            SELECT * FROM radar_pairs WHERE first_item IN chosen AND second_item IN chosen
            ORDER BY first_item,second_item""",
            (json.dumps(items),),
        ).fetchall()
        selected: dict[int, set[int]] = {}
        for row in rows:
            selected.setdefault(row["source_id"], set()).update(
                (row["first_item"], row["second_item"])
            )
        papers: dict[int, dict[int, Paper]] = {}
        for source, members in selected.items():
            papers[source] = {}
            for batch in batched(sorted(members), MAX_SELECTED):
                papers[source].update(paper_batch(db, source, batch))

        for row in rows:
            source = row["source_id"]
            left = papers[source].get(row["first_item"])
            right = papers[source].get(row["second_item"])
            if not left or not right or left.work == right.work:
                continue
            pair = _pair(source, left, right, row)
            if pair.fingerprint == row["fingerprint"] and pair.kind in (
                "contradiction",
                "replication",
            ):
                pairs.append(pair)
    return pairs


def briefing_reviews(db, items: list[int]) -> str:
    """Resolve judgments at publication, never in the provider prompt."""
    lines = []
    for pair in current_pairs(db, items):
        label = (
            "Candidate" if pair.status == "candidate" else f"Reviewed · {pair.status}"
        )
        lines.append(
            f"- {label} {pair.kind} · [item {pair.first}] and [item {pair.second}]"
        )
    return "\n".join(lines)
