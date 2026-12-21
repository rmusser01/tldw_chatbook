"""End-to-end evidence, ranking and discovery periods for local paper watches."""

from contextlib import closing
from datetime import date, timedelta
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from Tests.Subscriptions import test_radar_collection as shared
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.DB.research_radar import Publication, RadarProfile, RadarStore
from tldw_chatbook.Subscriptions import (
    radar_analysis as analysis,
    radar_collection as collector,
)
from tldw_chatbook.Subscriptions.item_persist import persist_subscription_item

setup = shared.setup
pytestmark = pytest.mark.bootstrap_profile
DAY = date(2026, 9, 1)


def add(db, sid, title, number, day=DAY, *, abstract="", doi=None):
    url = f"https://example.org/{number}"
    with db.transaction() as conn:
        item = persist_subscription_item(
            conn,
            sid,
            dict(
                title=title,
                content=abstract,
                url=url,
                content_hash=str(number),
                content_kind="article",
                content_format="text",
            ),
            None,
            day.isoformat() + "T12:00:00+00:00",
        )
        RadarStore(db).observe(
            sid,
            Publication(
                provider="openalex",
                title=title,
                url=url,
                record_id=f"W{number}",
                doi=doi or f"10.1234/{number}",
            ),
            item_id=item,
        )
    return item


def test_unsupported_passages_and_full_text_permission():
    assert hasattr(analysis, "PaperCard")
    card = analysis.PaperCard
    raw = json.dumps(
        dict(
            question="Does it work?",
            sample="40 people",
            findings="Fabricated",
            inference="Possible confounder",
            opportunity="Replicate",
        )
    )
    title = card.parse(raw, title="Does it work?", abstract="", full_text="40 people")
    assert title.scope == "title only" and title.passage("sample") is None
    assert title.passage("question").quote == "Does it work?"
    for malformed in (
        "not json",
        "[]",
        '{"findings":{"quote":"real","claim":"invented"}}',
    ):
        assert (
            card.parse(malformed, title="Study", abstract="real").passage("findings")
            is None
        )
    full = card.parse(
        raw,
        title="Study",
        abstract="",
        full_text="Sample: 40 people",
        allow_full_text=True,
    )
    assert full.scope == "full text" and full.passage("sample").start == 8
    assert full.passage("findings") is None and "Fabricated" not in full.render()
    assert "Inference" in full.render() and "Opportunity" in full.render()


@pytest.mark.asyncio
async def test_card_rechecks_input_and_briefing_reads_available_passages(setup):
    from tldw_chatbook.Subscriptions.radar_briefing import annotate
    from tldw_chatbook.Subscriptions.briefing_service import build_briefing_prompt

    db, service, sid, wid, clock = setup
    item = add(db, sid, "Study", 1, abstract="We surveyed 40 people. Recall improved.")
    assert hasattr(analysis, "ready_cards")
    chat = Mock(
        return_value=json.dumps(
            {
                "method": "We surveyed 40 people.",
                "findings": "Recall improved.",
                "sample": "400 people",
                "inference": "not a fact",
            }
        )
    )
    q = analysis.AnalysisQueue(
        db,
        policy=Mock(),
        chat=chat,
        route=lambda: SimpleNamespace(endpoint="local", model="m", ready=True),
        pricing=lambda *_: SimpleNamespace(input_per_mtok=0, output_per_mtok=0),
    )
    q.enable(sid, "local", "m", tokens=5000, usd=1)
    await q.step()
    ready = analysis.ready_cards(db, [item])[item]
    assert ready.scope == "abstract" and ready.passage("findings").start == 23
    assert "400 people" not in ready.render() and "Unknown" in ready.render()
    items = [
        {
            "item_id": item,
            "title": "Study",
            "content": "We surveyed 40 people. Recall improved.",
        }
    ]
    annotate(db, wid, items)
    prompt = build_briefing_prompt(items, set(), 0)[1]
    assert (
        "Findings" in prompt
        and "400 people" not in prompt
        and "not a fact" not in prompt
    )
    assert chat.call_count == 1
    db.conn.execute(
        "UPDATE subscription_items SET content='changed' WHERE id=?", (item,)
    )
    assert item not in analysis.ready_cards(db, [item])


def test_feedback_is_local_reversible_and_seeds_never_override_exclusions(setup):
    db, service, sid, wid, clock = setup
    assert db.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 10
    from tldw_chatbook.Subscriptions.radar_ranking import rank, decide, reset, set_seed

    store = RadarStore(db)
    profile = RadarProfile(query="recall", exclusions=("blocked",))
    store.edit(sid, 1, profile, frequency=3600, paused=False)
    second = collector.save_watch(
        db, "Other", profile, frequency=3600, watchlist_id=wid
    )
    a, b, c, d = [
        add(db, sid, title, n)
        for n, title in enumerate(
            ("recall", "memory retrieval", "unknown", "blocked recall"), 1
        )
    ]
    other = add(db, second, "memory retrieval", 2)
    spy = Mock(side_effect=RuntimeError("offline"))
    before = rank(db, sid, encoder=spy)
    spy.assert_not_called()
    assert [r.item_id for r in before] == [a, b, c]
    decide(db, sid, b, "relevant")
    assert rank(db, sid)[0].item_id == b
    assert "relevant" in rank(db, sid)[0].reason
    assert not rank(db, second)[0].decision
    with pytest.raises(ValueError):
        decide(db, sid, other, "irrelevant")
    with closing(SubscriptionsDB(db.db_path_str)) as opened:
        assert rank(opened, sid)[0].decision == "relevant"
        decide(opened, sid, b, None)
        assert rank(opened, sid) == before
        decide(opened, sid, b, "irrelevant")
        decide(opened, sid, c, "already-known")
        decide(opened, second, other, "relevant")
        reset(opened, sid)
        assert (
            rank(opened, sid) == before
            and rank(opened, second)[0].decision == "relevant"
        )
    assert {r[0] for r in db.conn.execute("SELECT status FROM subscription_items")} == {
        "new"
    }
    set_seed(db, sid, b, True)
    assert all(r.item_id != d for r in rank(db, sid))
    assert "seed" in rank(db, sid)[0].reason.lower()
    rows = rank(db, sid, semantic=True, encoder=spy)
    spy.assert_called_once()
    assert [r.item_id for r in rows] == [r.item_id for r in rank(db, sid)]
    assert "offline" in rows[0].reason
    assert {r.item_id for r in rows} == {a, b, c}


@pytest.mark.asyncio
async def test_daily_receipts_are_atomic_and_idempotent(setup, monkeypatch):
    db, service, sid, wid, clock = setup
    assert db.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 10

    async def fetch(profile, provider, window):
        return shared.ProviderPage(provider, "q", "complete", (shared.PAPER,), 1)

    monkeypatch.setattr(collector, "fetch_page", fetch)
    await shared.check(service, sid)
    await shared.check(service, sid)
    assert [
        tuple(r) for r in db.conn.execute("SELECT complete,backfill FROM radar_days")
    ] == [(1, 1)]
    clock[0] += timedelta(days=1)
    await shared.check(service, sid)
    assert (
        db.conn.execute(
            "SELECT count(*) FROM radar_days WHERE complete AND NOT backfill"
        ).fetchone()[0]
        == 1
    )


def add_discovery(db, sid, title, number, day, **kwargs):
    """Create the same immutable discovery receipt as a collected paper."""
    item = add(db, sid, title, number, day, **kwargs)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE subscription_items SET run_id=? WHERE id=?", (number + 1, item)
        )
        conn.execute(
            """INSERT INTO radar_evidence
        SELECT o.source_id,o.provider,o.record_id,o.version,i.run_id,i.id,i.created_at,
        o.doi,o.url,'fixture',o.title,i.content,NULL FROM radar_observations o
        JOIN subscription_items i ON i.id=o.item_id WHERE i.id=?""",
            (item,),
        )


def test_equal_periods_unique_works_and_cooccurrence(setup):
    db, service, sid, wid, clock = setup
    assert db.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 10
    from tldw_chatbook.Subscriptions.radar_trends import report

    for n in range(3):
        day = DAY + timedelta(days=n)
        db.conn.execute(
            "INSERT INTO radar_days VALUES (?,?,?,1,0)", (sid, day.isoformat(), "scope")
        )
        db.conn.commit()
        for k in range(10):
            title = (
                " ".join(
                    word
                    for word, size in [
                        ("memory", [2, 3, 7][n]),
                        ("agents", [7, 6, 4][n]),
                        ("graphs", [0, 0, 4][n]),
                    ]
                    if k < size
                )
                or "other"
            )
            add_discovery(db, sid, title, 10 * n + k, day)
        add_discovery(db, sid, "memory agents", 100 + n, day, doi=f"10.1234/{10 * n}")

    def compare():
        return report(
            db, sid, ["memory", "agents", "graphs"], days=1, end=DAY + timedelta(days=2)
        )

    rows = compare()
    assert rows[0].counts == (2, 3, 7) and rows[0].totals == (10, 10, 10)
    assert (
        "accelerating" in rows[0].text
        and "70.0%" in rows[0].text
        and "+4" in rows[0].text
    )
    assert "declining" in rows[1].text and "emerging" in rows[2].text
    assert "convergence" in rows[3].text and len(rows[3].papers) == 4
    assert "baseline" in rows[2].text
    for field, value, expected in [
        ("complete", 0, "incomplete"),
        ("backfill", 1, "backfill"),
        ("scope", "different", "scope"),
    ]:
        with db.transaction() as conn:
            conn.execute(
                {
                    "complete": "UPDATE radar_days SET complete=? WHERE day=?",
                    "backfill": "UPDATE radar_days SET backfill=? WHERE day=?",
                    "scope": "UPDATE radar_days SET scope=? WHERE day=?",
                }[field],
                (value, DAY.isoformat()),
            )
        text = compare()[0].text
        assert expected in text and "%" not in text and "accelerating" not in text
        db.conn.execute("UPDATE radar_days SET scope='scope',backfill=0,complete=1")
        db.conn.commit()
    db.conn.execute(
        "DELETE FROM subscription_items WHERE created_at LIKE '2026-09-01%'"
    )
    assert "empty" in compare()[0].text


@pytest.mark.asyncio
async def test_preview_references_survive_cross_provider_merge(setup, monkeypatch):
    from tldw_chatbook.Research_Interop.academic_providers import _openalex_metadata
    from tldw_chatbook.Subscriptions.radar_ranking import rank

    db, service, sid, wid, clock = setup
    ref = "https://openalex.org/W202"

    async def fetch(profile, provider, window):
        data = (
            _openalex_metadata(
                {"referenced_works": [ref, "https://example.org/W12", ref]}
            )
            if provider == "openalex"
            else {}
        )
        return shared.ProviderPage(
            provider, "q", "complete", ({**shared.PAPER, **data},), 1
        )

    monkeypatch.setattr(collector, "fetch_page", fetch)
    await shared.check(service, sid)
    (row,) = rank(db, sid)
    assert row.citations == (ref,) and "memory" in row.suggestions


def test_new_discoveries_use_local_feedback_and_semantics_require_opt_in(setup):
    from tldw_chatbook.Subscriptions.radar_ranking import rank, decide

    db, service, sid, wid, clock = setup
    voted = add(db, sid, "memory retrieval", 1)
    decide(db, sid, voted, "relevant")
    add(db, sid, "other", 2)
    add(db, sid, "retrieval models", 3)
    assert "rated papers" in rank(db, sid)[1].reason
    encoder = Mock(return_value=[[1, 0], [1, 0], [0, 1], [1, 0]])
    result = rank(db, sid, semantic=True, encoder=encoder)
    assert "semantic similarity" in result[0].reason
    assert encoder.call_args.args[0] == [
        "agents",
        "memory retrieval ",
        "other ",
        "retrieval models ",
    ]


def test_held_out_rankings(setup):
    """Hold the example out of both metrics. Labels never enter ranking."""
    from pathlib import Path
    from tldw_chatbook.Subscriptions.radar_ranking import rank, set_seed

    fixture = json.loads(
        (Path(__file__).parent / "fixtures/radar_ranking.json").read_text()
    )
    db, service, sid, wid, clock = setup
    seed = add(db, sid, fixture["seed"], 1)
    labels = {
        add(db, sid, title, i): label
        for i, (title, label) in enumerate(fixture["held_out"], 2)
    }

    def measure(mode, semantic=False):
        rows = [
            r
            for r in rank(db, sid, question=fixture["question"], semantic=semantic)
            if r.item_id != seed
        ]
        assert set(labels) == {r.item_id for r in rows}
        hits = sum(labels[r.item_id] for r in rows[:10])
        print(
            f"{mode} · precision@10 {hits / 10:.3f} · known-paper recall@10 {hits / sum(labels.values()):.3f} ({hits}/{sum(labels.values())}) · {rows[0].reason}"
        )
        return hits

    assert measure("keywords") == 6
    set_seed(db, sid, seed, True)
    assert measure("keywords and seed") >= 6
    measure("opt-in local semantics and seed", True)


def test_joint_growth_alone_is_not_convergence(setup):
    from tldw_chatbook.Subscriptions.radar_trends import report

    db, service, sid, wid, clock = setup
    for n in range(3):
        day = DAY + timedelta(days=n)
        with db.transaction() as conn:
            conn.execute(
                "INSERT INTO radar_days VALUES (?,?,?,1,0)",
                (sid, day.isoformat(), "scope"),
            )
        for k in range(10):
            title = (
                "memory agents"
                if k < 3 or (n == 2 and k == 3)
                else ("agents" if n == 2 else "other")
            )
            add_discovery(db, sid, title, 10 * n + k, day)
    pair = report(db, sid, ["memory", "agents"], days=1, end=DAY + timedelta(days=2))[
        -1
    ]
    assert pair.counts == (3, 3, 4) and "convergence" not in pair.text
    assert pair.label == "Co-occurrence · memory + agents"
