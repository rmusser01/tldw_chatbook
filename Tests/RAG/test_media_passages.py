"""A question finds the passage that answers it, on a real ``MediaDatabase``.

The shared media search matches the whole query as one string and returns the start
of each item; ``media_passages=True`` is the opt-in that Research Workspace uses.
"""

import time

import pytest

from tldw_chatbook.Chat.rag_scope import EffectiveScope
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.RAG_Search import pipeline_builder_simple as pbs
from tldw_chatbook.RAG_Search import pipeline_functions_simple as pfs
from tldw_chatbook.RAG_Search.media_passages import _content_words, _windows

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

ANSWER = "The reef lost 47 percent of its coral cover in 2019 because of bleaching."
FILLER = "Divers logged water temperature, visibility and current at every station. "
MEDIA_ONLY = {"media": True, "conversations": False, "notes": False}


class _App:
    chachanotes_db = None

    def __init__(self, media_db):
        self.media_db = media_db


@pytest.fixture
def media_db(tmp_path):
    db = MediaDatabase(tmp_path / "media.db", client_id="passages")
    yield db
    db.close_connection()


def add(db, title, content) -> str:
    media_id, _, _ = db.add_media_with_keywords(
        title=title, media_type="document", content=content, keywords=[]
    )
    return str(media_id)


async def ask(db, question, *ids, search=pbs.perform_plain_rag_search, **options):
    rows, _ = await search(
        _App(db),
        question,
        MEDIA_ONLY,
        enable_rerank=False,
        scope=EffectiveScope("scoped", {"media": frozenset(ids)}, None),
        media_passages=True,
        **options,
    )
    return rows


@pytest.mark.parametrize(
    "question",
    [
        "How much coral cover was lost?",
        "What does the survey say about coral bleaching?",
        'Why was the "coral cover" lost (in 2019)?',
        "coral AND NOT cover* OR title:reef -- NEAR(",
        "CORALS?",
    ],
)
@pytest.mark.parametrize(
    "search", [pbs.perform_plain_rag_search, pbs.perform_hybrid_rag_search]
)
async def test_a_natural_question_returns_the_passage_that_answers_it(
    media_db, monkeypatch, question, search
):
    async def no_vectors(*_args, **_kwargs):
        return []

    monkeypatch.setitem(pbs.RETRIEVAL_FUNCTIONS, "search_semantic", no_vectors)
    survey = add(media_db, "Reef survey", f"{FILLER * 40}\n\n{ANSWER} {FILLER * 40}")
    rows = await ask(media_db, question, survey, search=search)

    assert ANSWER in rows[0]["content"]
    assert len(rows[0]["content"]) <= 1200
    metadata = rows[0]["metadata"]
    assert metadata["source_id"] == survey
    text = f"{FILLER * 40}\n\n{ANSWER} {FILLER * 40}"
    assert text[metadata["start_char"] : metadata["end_char"]] == rows[0]["content"]


async def test_common_words_do_not_bury_the_telling_passage(media_db):
    noise = "The survey team wrote about the coral survey and the survey boat. " * 200
    survey = add(media_db, "Survey", f"{noise}{ANSWER} {noise}")
    rows = await ask(media_db, "What does the survey say about bleaching?", survey)
    assert ANSWER in rows[0]["content"]


async def test_several_sources_answer_and_the_scope_is_respected(media_db):
    long_text = f"{ANSWER} {FILLER * 20}" * 30
    long_id = add(media_db, "Long report", long_text)
    short_id = add(media_db, "Note", "In 2020 the coral cover began to recover.")
    title_id = add(media_db, "Coral atlas", "A list of maps and their scales.")
    private = add(media_db, "Private", f"Unselected: {ANSWER}")

    rows = await ask(
        media_db, "How did coral cover change?", long_id, short_id, title_id, top_k=5
    )
    found = {row["metadata"]["source_id"] for row in rows}
    assert {long_id, short_id} <= found and private not in found
    assert len({row["id"] for row in rows}) == len(rows)

    # Only the title matches: the opening is offered rather than nothing.
    [row] = await ask(media_db, "Is there an atlas?", title_id)
    assert row["content"].startswith("A list of maps")
    assert await ask(media_db, "Is there an atlas?", short_id) == []
    assert await ask(media_db, "?!", short_id) == []


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("Quelle part du récif a été perdue ?", "Le recif a perdu 47 % en 2019."),
        ("Сколько кораллов погибло?", "В 2019 году погибло 47 процентов кораллов."),
        ("प्रवाल कितना नष्ट हुआ?", "वर्ष 2019 में प्रवाल का भाग नष्ट हुआ।"),
        ("珊瑚白化的原因是什么？", "调查显示二零一九年珊瑚白化由海水升温造成。"),
        ("サンゴはなぜ減ったのか", "水温の上昇によりサンゴが減った。"),
        ("산호는 왜 줄었나요?", "수온 상승으로 산호가 줄었다."),
    ],
)
async def test_questions_in_other_languages_find_their_passage(
    media_db, question, answer
):
    survey = add(media_db, "Survey", f"{FILLER * 40}\n{answer}\n{FILLER * 40}")
    other = add(media_db, "Other", FILLER)
    rows = await ask(media_db, question, survey, other)
    assert answer in rows[0]["content"]
    assert {row["metadata"]["source_id"] for row in rows} == {survey}


async def test_callers_that_do_not_opt_in_keep_the_shared_search(media_db):
    survey = add(media_db, "Reef survey", f"{FILLER * 40}{ANSWER}")
    scope = EffectiveScope("scoped", {"media": frozenset((survey,))}, None)
    question = "How much coral cover was lost?"
    assert await pfs.search_media_fts5(_App(media_db), question, scope=scope) == []
    [row] = await pfs.search_media_fts5(
        _App(media_db), "because of bleaching", scope=scope
    )
    assert (row.id, row.content) == (survey, (FILLER * 40)[:500])


async def test_passages_that_open_with_the_same_text_all_reach_the_answer(media_db):
    same = f"{FILLER * 40}Bleaching at the northern reef "
    text = f"{same}cost 47%. {same}slowed in 2021."
    survey = add(media_db, "Reef survey", text)
    rows = await ask(media_db, "How bad was the bleaching?", survey)
    assert len(rows) == 2 and rows[0]["content"][:200] == rows[1]["content"][:200]
    found = " ".join(row["content"] for row in rows)
    assert "cost 47%" in found and "slowed in 2021" in found


async def test_every_matching_source_is_read_before_one_of_them_repeats(media_db):
    story = f"{FILLER * 30}Coral bleaching spread along the reef. " * 12
    long = add(media_db, "Long survey", story)
    short = add(media_db, "Short note", "A visitor once photographed the coral.")
    titled = add(media_db, "Coral bleaching atlas", "Plates and captions only.")
    rows = await ask(
        media_db, "Where did coral bleaching spread?", long, short, titled, top_k=3
    )
    assert {row["metadata"]["source_id"] for row in rows[:3]} == {long, short, titled}


async def test_an_abbreviation_of_single_letters_is_searched(media_db):
    general = add(media_db, "General", "The policy was reviewed by the committee.")
    american = add(media_db, "American", "In the U.S. a federal agency decides.")
    rows = await ask(media_db, "What is the U.S. policy?", general, american)
    assert {row["metadata"]["source_id"] for row in rows} == {general, american}
    # A contraction has two runs as well, but it is no search word.
    assert _content_words("What's the U.S. policy?") == _content_words(
        "the U.S. policy"
    )


async def test_a_large_source_is_searched_in_reasonable_time():
    text = "coral " * 200_000
    hits = [(at, "coral") for at in range(0, len(text), 6)]
    started = time.process_time()
    windows = _windows(text, hits)
    assert time.process_time() - started < 2
    assert len(windows) > 1000
    assert all(words == {"coral"} for *_, words in windows)
