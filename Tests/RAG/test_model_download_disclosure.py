"""TASK-34000.33 (L-33c): a first import that downloads the embedding model says so, first.

The review's fresh profile spent ~15.7 s fetching a model from Hugging Face
with nothing on screen but a log warning painted over the tab bar. That
download happens while the shared RAG service is BUILT (``RAGService.__init__``
-> ``_get_embedding_dimension()`` -> a probe embed), so the line is decided
from the RAG config before the build. The indexer tests run through the real
``get_shared_rag_service`` path (``rag_service=None``) and replace only its
construction seam, ``create_rag_service`` -- where the model loader runs --
and the config it builds from: the two seams ``TestSharedRagServiceLockDeadlock``
already patches. The hub probes ``_hub_offline``/``_model_cached`` are patched
as well (TASK-21562: the suite runs offline, frozen at import), so nothing
reaches the network.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from Tests.RAG.test_ingestion_indexing import FakeRAGService, _entry
from tldw_chatbook.DB.RAG_Indexing_DB import RAGIndexingDB
from tldw_chatbook.RAG_Search import ingestion_indexing
from tldw_chatbook.RAG_Search import model_download_disclosure as disclosure
from tldw_chatbook.RAG_Search.ingestion_indexing import (
    IngestionIndexer,
    get_ingestion_indexer,
    install_media_ingest_hook,
    reset_ingestion_indexer,
    uninstall_media_ingest_hook,
)

REPO = "sentence-transformers/all-MiniLM-L6-v2"
LINE = f"Preparing search index — one-time model download: {REPO} from Hugging Face…"


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """Online hub, empty cache, default endpoint -- the review's fresh profile."""
    state = SimpleNamespace(offline=False, cached=set(), probes=0)

    def model_cached(repo, cache_dir):
        state.probes += 1
        return repo in state.cached

    monkeypatch.setattr(disclosure, "_hub_offline", lambda: state.offline)
    monkeypatch.setattr(disclosure, "_model_cached", model_cached)
    monkeypatch.setattr(disclosure, "_model_cache_dir", lambda: str(tmp_path / "models"))
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    return state


@pytest.fixture
def rag_config(monkeypatch):
    """The config the shared build resolves: ``all-MiniLM-L6-v2``, as on a fresh profile."""
    import tldw_chatbook.RAG_Search.simplified.active_config as active_config

    config = SimpleNamespace(embedding_model="all-MiniLM-L6-v2")
    monkeypatch.setattr(
        active_config, "resolve_active_rag_config", lambda *args, **kwargs: config
    )
    return config


def test_an_uncached_hub_model_is_disclosed_with_its_repo_and_source(hub, rag_config):
    found = disclosure.pending_model_download()
    assert found is not None
    assert (found.repo_id, found.source) == (REPO, "Hugging Face")
    assert found.line == LINE


@pytest.mark.parametrize(
    "case", ["cached", "offline", "openai", "mock", "local-folder", "config-fails"]
)
def test_no_disclosure_when_nothing_will_be_fetched(hub, rag_config, monkeypatch, tmp_path, case):
    """Review Focus 5."""
    if case == "cached":
        hub.cached.add(REPO)
    elif case == "offline":
        hub.offline = True
    elif case == "openai":
        rag_config.embedding_model = "openai/text-embedding-3-small"
    elif case == "mock":
        rag_config.embedding_model = "mock"
    elif case == "local-folder":
        rag_config.embedding_model = str(tmp_path)
    else:
        import tldw_chatbook.RAG_Search.simplified.active_config as active_config

        def broken(*args, **kwargs):
            raise RuntimeError("no profiles")

        monkeypatch.setattr(active_config, "resolve_active_rag_config", broken)
    assert disclosure.pending_model_download() is None


def test_a_mirror_endpoint_is_named(hub, rag_config, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.example.org")
    found = disclosure.pending_model_download()
    assert found.source == "Hugging Face mirror hf-mirror.example.org"


def test_a_half_downloaded_model_is_still_disclosed(monkeypatch, tmp_path):
    """Review Focus 5. LOCAL EVIDENCE where ``huggingface_hub`` is absent (skips)."""
    hub_module = pytest.importorskip("huggingface_hub")
    cached = {"config.json"}

    def fake_try_to_load_from_cache(repo_id, filename, cache_dir=None, **kwargs):
        return f"/cache/{filename}" if filename in cached else None

    monkeypatch.setattr(hub_module, "try_to_load_from_cache", fake_try_to_load_from_cache)
    assert disclosure._model_cached(REPO, str(tmp_path)) is False
    cached.add("model.safetensors")
    assert disclosure._model_cached(REPO, str(tmp_path)) is True


def test_the_hub_repo_rule_is_the_wrappers_own(tmp_path):
    """One source: the wrapper decides mock/openai/local/alias; the probe asks it."""
    from tldw_chatbook.RAG_Search.simplified.embeddings_wrapper import (
        hub_repo_for_model,
        is_mock_embedding_model,
    )

    assert hub_repo_for_model("all-MiniLM-L6-v2") == REPO
    assert hub_repo_for_model("intfloat/e5-small-v2") == "intfloat/e5-small-v2"
    assert hub_repo_for_model("openai/text-embedding-3-small") is None
    for name in ("mock", "Mock-Embedding-Model", "mock/anything"):
        assert is_mock_embedding_model(name)
        assert hub_repo_for_model(name) is None
    assert hub_repo_for_model(str(tmp_path)) is None


class _RecordingService(FakeRAGService):
    """The real batch API (FakeRAGService), recording each embed."""

    def __init__(self, events: list):
        super().__init__()
        self._events = events

    async def index_batch_optimized(self, documents, show_progress=True, batch_size=32):
        self._events.append(("embed",))
        return await super().index_batch_optimized(documents, show_progress, batch_size)


@pytest.fixture
def shared_build(monkeypatch, rag_config, hub):
    """The real ``get_shared_rag_service`` path; only its construction is recorded.

    ``create_rag_service`` is where a fresh profile's model loader runs, so the
    recorder stands exactly where the download would be -- and, like a
    successful download, it leaves the model in the cache.
    """
    import tldw_chatbook.RAG_Search.simplified as simplified_pkg

    events: list = []

    def build(**kwargs):
        events.append(("build",))
        hub.cached.add(REPO)
        return _RecordingService(events)

    monkeypatch.setattr(simplified_pkg, "create_rag_service", build)
    monkeypatch.setattr(ingestion_indexing, "_shared_service_build_lock", threading.Lock())
    ingestion_indexing.reset_shared_rag_service()
    try:
        yield events
    finally:
        ingestion_indexing.reset_shared_rag_service()


def _run_batches(tmp_path, events: list, *item_ids: str) -> None:
    indexer = IngestionIndexer(indexing_db=RAGIndexingDB(tmp_path / "rag_indexing.db"))
    indexer.set_preparation_notifier(lambda line: events.append(("line", line)))
    try:
        for item_id in item_ids:
            assert indexer.submit(_entry(item_id))
            assert indexer.wait_until_idle(15.0)
    finally:
        indexer.stop()


def test_the_line_is_up_before_the_shared_build_and_cleared_after_the_embed(
    hub, shared_build, tmp_path
):
    """AC#7, ruling Q1: line -> build (where the download is) -> embed -> clear."""
    _run_batches(tmp_path, shared_build, "1")
    assert shared_build == [("line", LINE), ("build",), ("embed",), ("line", None)]


def test_a_second_batch_after_the_build_says_nothing(hub, shared_build, tmp_path):
    """Review Focus 5: once the shared service exists its model is loaded."""
    _run_batches(tmp_path, shared_build, "1", "2")
    assert shared_build == [
        ("line", LINE),
        ("build",),
        ("embed",),
        ("line", None),
        ("embed",),
    ]


@pytest.mark.parametrize("failure", ["build", "indexing"])
def test_the_line_clears_when_the_build_or_the_indexing_fails(
    hub, shared_build, monkeypatch, tmp_path, failure
):
    """The line never outlives a failed download/build or a crashed batch."""
    import tldw_chatbook.RAG_Search.simplified as simplified_pkg

    if failure == "build":

        def failing_build(**kwargs):
            shared_build.append(("build",))
            raise OSError("model download failed")

        monkeypatch.setattr(simplified_pkg, "create_rag_service", failing_build)
        expected = [("line", LINE), ("build",), ("line", None)]
    else:

        async def crashing_index_entries(service, indexing_db, entries):
            shared_build.append(("crash",))
            raise RuntimeError("indexing crashed")

        monkeypatch.setattr(ingestion_indexing, "index_entries", crashing_index_entries)
        expected = [("line", LINE), ("build",), ("crash",), ("line", None)]
    _run_batches(tmp_path, shared_build, "1")
    assert shared_build == expected


def test_a_failed_first_download_is_disclosed_again_on_the_next_import(
    hub, shared_build, monkeypatch, tmp_path
):
    """Fix round 1, Minor 2 (AC#7 "whenever").

    The first build's download fails, but ``RAGService`` swallows its
    dimension probe and is built anyway, so the shared service exists with
    no model in the cache. The next import's embed fetches again: its line
    is back. Once the retried fetch has landed, later imports say nothing,
    and a confirmed cache is not probed again.
    """
    import tldw_chatbook.RAG_Search.simplified as simplified_pkg

    class _FirstFetchFails(_RecordingService):
        embeds = 0

        async def index_batch_optimized(self, documents, show_progress=True, batch_size=32):
            type(self).embeds += 1
            if type(self).embeds >= 2:
                hub.cached.add(REPO)  # the retried fetch lands
            return await super().index_batch_optimized(documents, show_progress, batch_size)

    def build_without_the_model(**kwargs):
        shared_build.append(("build",))
        return _FirstFetchFails(shared_build)

    monkeypatch.setattr(simplified_pkg, "create_rag_service", build_without_the_model)
    _run_batches(tmp_path, shared_build, "1", "2", "3", "4")
    assert shared_build == [
        ("line", LINE),
        ("build",),
        ("embed",),
        ("line", None),
        ("line", LINE),
        ("embed",),
        ("line", None),
        ("embed",),
        ("embed",),
    ]
    assert hub.probes == 3


def _hand_built_hub_cache(root, repo_id: str, files: dict[str, str]):
    """A Hugging Face cache laid out as the hub writes it (``refs/main`` -> snapshot)."""
    commit = "0123456789abcdef0123456789abcdef01234567"
    repo_dir = root / ("models--" + repo_id.replace("/", "--"))
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text(commit, encoding="utf-8")
    snapshot = repo_dir / "snapshots" / commit
    snapshot.mkdir(parents=True)
    for name, text in files.items():
        (snapshot / name).write_text(text, encoding="utf-8")
    return snapshot


def test_a_cached_sharded_checkpoint_is_not_a_download(monkeypatch, tmp_path, rag_config):
    """Fix round 1, Minor 3. LOCAL EVIDENCE where ``huggingface_hub`` is absent (skips).

    A large model is stored as an index plus shards. Fully cached, it is no
    download; with a shard missing (a half-finished earlier fetch) it still is.
    Real ``try_to_load_from_cache`` over a hand-built cache; nothing reaches
    the network.
    """
    pytest.importorskip("huggingface_hub")
    repo = "example-org/sharded-embedder"
    shards = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
    index = '{"metadata": {}, "weight_map": {"a": "%s", "b": "%s"}}' % shards
    cache = tmp_path / "models"
    snapshot = _hand_built_hub_cache(
        cache,
        repo,
        {"config.json": "{}", "model.safetensors.index.json": index}
        | {name: "weights" for name in shards},
    )
    monkeypatch.setattr(disclosure, "_hub_offline", lambda: False)
    monkeypatch.setattr(disclosure, "_model_cache_dir", lambda: str(cache))
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    rag_config.embedding_model = repo

    assert disclosure.pending_model_download() is None

    (snapshot / shards[1]).unlink()
    found = disclosure.pending_model_download()
    assert found is not None and found.repo_id == repo


def test_a_cached_model_builds_without_a_line(hub, shared_build, tmp_path):
    hub.cached.add(REPO)
    _run_batches(tmp_path, shared_build, "1")
    assert shared_build == [("build",), ("embed",)]


def test_install_media_ingest_hook_installs_the_preparation_notifier():
    reset_ingestion_indexer()

    def notifier(line):
        return None

    try:
        install_media_ingest_hook(preparation_notifier=notifier)
        assert get_ingestion_indexer()._preparation_notifier is notifier
    finally:
        uninstall_media_ingest_hook()
        reset_ingestion_indexer()
