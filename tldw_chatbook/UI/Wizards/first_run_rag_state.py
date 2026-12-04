"""Pure facts and copy for the first-run Search step (TASK-34100.13).

The step used to pick ``[embedding_config] default_model_id``, a legacy key
the RAG pipeline never reads, and the Summary then claimed "✓ RAG" for it
(fulltrack-01). The runtime resolves its embedding model from the active RAG
profile, and new Console conversations decide whether to search the Library
from ``[chat_defaults] rag_auto_retrieve_on_send``. This module holds the
step's one real control (that flag), the read-only description of the model
RAG actually resolves, and the Summary row built from both.

Everything here is I/O-free except ``resolve_active_embedding_model``, which
callers run off the event loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
from urllib.parse import urlsplit

#: Where the embedding model is changed. Settings groups the RAG category
#: under "Domain Defaults" (settings_screen.py's rail groups).
SEARCH_SETTINGS_PATH = "Settings ▸ Domain Defaults ▸ RAG"

#: The optional extras package that adds meaning (embedding) search.
RAG_EXTRAS_PACKAGE = "tldw_chatbook[embeddings_rag]"

#: The one config key the step writes, and the Console reads for every new
#: conversation (Console_Modules/session.py, Chat/console_runtime.py).
AUTO_RETRIEVE_SECTION = "chat_defaults"
AUTO_RETRIEVE_KEY = "rag_auto_retrieve_on_send"

SEARCH_TITLE = "Search your documents (optional)"
SEARCH_SUBTITLE = (
    "chatbook can look up passages from your Library (documents, notes, "
    "media) and give them to the model while you chat. Nothing is indexed "
    "until you add something."
)
SEARCH_CHOICE_LABEL = "When you chat:"
SEARCH_ON_REQUEST_LABEL = "Search my Library only when I ask (default)"
SEARCH_AUTOMATIC_LABEL = "Search my Library automatically"

#: TASK-34100.35 (replacing TASK-34100.13 AC#5's "unavailable", owner ruling
#: 2026-10-20 that the fallback is this task): without the extras, Console's
#: automatic search falls back to the Library's keyword search
#: (``library_local_rag_search_service._search_rag``) instead of pausing every
#: send at "Library search failed", and each searched turn's Library line says
#: "keyword search". So the choice is offered as usual, and this line, directly
#: under it, says what it will do. It holds for either saved choice.
#: Review r1: the Library's keyword query needs every word of the message
#: (its prefix rescue drops only small function words), so the copy says that
#: rather than "shares your words" (R1-1); and only the fallback marks a turn,
#: not a BM25 Only profile's keyword search, so the mark is scoped (R1-2).
#: Review r2 V2-F3: a contraction such as "what's" is never dropped, so the
#: copy says so rather than implying every small word is.
SEARCH_KEYWORD_MODE_COPY = (
    "Keyword mode: the optional search extras aren't installed, so automatic "
    "search finds Library passages that contain every word of your message "
    '(small words like "the" are skipped, but contractions like "what\'s" are '
    "not), not ones that only mean the same thing. "
    "A message searched by keyword because the extras are missing is marked "
    '"keyword search".'
)
#: The secondary line under the package name: what the extras add (no longer
#: a precondition for automatic search). No installer is assumed.
SEARCH_EXTRAS_INSTALL_COPY = (
    "It adds search by meaning: install it with the tool you installed "
    "chatbook with, then restart chatbook."
)


@dataclass(frozen=True)
class EmbeddingModelFacts:
    """What the step says about the embedding model RAG resolves.

    Attributes:
        name: The model id exactly as the active profile stores it.
        cloud: True when indexing sends text to a hosted API.
        local_server: True for an ``openai/`` model served from this machine.
    """

    name: str
    cloud: bool
    local_server: bool = False


def _loopback(base_url: str | None) -> bool:
    if not base_url:
        return False
    host = (urlsplit(base_url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"} or host.startswith("127.")


def describe_embedding_model(
    model: str, *, base_url: str | None = None
) -> EmbeddingModelFacts:
    """Classify a profile embedding model the way the embeddings wrapper does.

    ``RAG_Search/simplified/embeddings_wrapper.py`` treats an ``openai/``
    prefix as an OpenAI(-compatible) API model and everything else as a
    model that runs on this computer.

    Args:
        model: The resolved ``RAGConfig.embedding.model``.
        base_url: The resolved ``RAGConfig.embedding.base_url``, if any.

    Returns:
        The facts the step and the Summary render.
    """
    name = str(model or "").strip()
    if not name.startswith("openai/"):
        return EmbeddingModelFacts(name=name, cloud=False)
    if _loopback(base_url):
        return EmbeddingModelFacts(name=name, cloud=False, local_server=True)
    return EmbeddingModelFacts(name=name, cloud=True)


def embedding_location_phrase(facts: EmbeddingModelFacts) -> str:
    """Where indexing runs, in the words the step and the Summary share."""
    if facts.cloud:
        return "OpenAI API"
    if facts.local_server:
        return "a server on this computer"
    return "on this computer"


def embedding_model_line(
    facts: EmbeddingModelFacts | None, *, extras_installed: bool = True
) -> str:
    """The step's read-only model line (no control: changing it rebuilds the index).

    Args:
        facts: The resolved model, or None when the profile cannot be read.
        extras_installed: Whether the RAG extras are installed. Without them
            no model runs (automatic search is keyword, TASK-34100.35), so the
            line names the model the extras would use (review r1 R1-6/F1).

    Returns:
        The line shown under the keyword-mode note.
    """
    label = "Embedding model"
    if not extras_installed:
        label = "Embedding model (with the search extras)"
    if facts is None or not facts.name:
        return f"{label}: see {SEARCH_SETTINGS_PATH}."
    return (
        f"{label}: {facts.name} · {embedding_location_phrase(facts)} · "
        f"change it in {SEARCH_SETTINGS_PATH}"
    )


def cloud_privacy_copy() -> str:
    """Settings' own Library privacy sentence, reused verbatim for a cloud model."""
    from tldw_chatbook.UI.Screens.settings_library_rag_defaults import (
        LIBRARY_CLOUD_MODEL_PRIVACY_COPY,
    )

    return LIBRARY_CLOUD_MODEL_PRIVACY_COPY


def resolve_active_embedding_model() -> EmbeddingModelFacts | None:
    """Read the embedding model RAG would use right now (blocking I/O).

    Returns:
        The facts, or None when the RAG config cannot be resolved (for
        example, a broken profile); callers then name the Settings path
        instead of a model.
    """
    try:
        from tldw_chatbook.RAG_Search.simplified.active_config import (
            resolve_active_rag_config,
        )

        embedding = resolve_active_rag_config().embedding
    except Exception:  # noqa: BLE001 -- a read-only label must never break setup
        return None
    return describe_embedding_model(
        str(getattr(embedding, "model", "") or ""),
        base_url=getattr(embedding, "base_url", None),
    )


def read_auto_retrieve(app_config: Mapping[str, Any]) -> bool:
    """The persisted flag, read with Settings' own strict boolean rules."""
    from tldw_chatbook.UI.Screens.settings_library_rag_defaults import (
        load_rag_auto_retrieve_on_send,
    )

    return load_rag_auto_retrieve_on_send(app_config)


def build_search_commit(
    *, auto_retrieve: bool, current: bool
) -> dict[str, dict[str, Any]]:
    """The delta the step writes: nothing unless the choice changed.

    Args:
        auto_retrieve: The choice on screen.
        current: The persisted value.

    Returns:
        ``{}`` when they match, else the one ``chat_defaults`` key.
    """
    if bool(auto_retrieve) == bool(current):
        return {}
    return {AUTO_RETRIEVE_SECTION: {AUTO_RETRIEVE_KEY: bool(auto_retrieve)}}


def automatic_download_note(facts: EmbeddingModelFacts | None) -> str:
    """What turning automatic search on can fetch, for a model run here.

    Live (TASK-34100.13): on a fresh profile the first automatic search built
    the RAG service and downloaded all-MiniLM-L6-v2 (87 MB) from Hugging
    Face in the background; that first send paused while it happened.
    Review G13-R1-02: Console's start-up budget is 60 s
    (``LIBRARY_INITIALIZATION_TIMEOUT_SECONDS``), so a slower download still
    pauses the send at "Library search timed out", with Retry.
    """
    if facts is None or facts.cloud or facts.local_server or not facts.name:
        return ""
    return (
        f"If {facts.name} isn't on this computer yet, your first automatic "
        "search downloads it: that first message may wait for it, or on a "
        'slow connection stop at "Library search timed out" until you choose '
        "Retry."
    )


#: The Summary's half-sentence for missing extras.
SEARCH_EXTRAS_MISSING_SUMMARY = "the optional search extras aren't installed"


def search_summary_detail(
    *,
    auto_retrieve: bool,
    facts: EmbeddingModelFacts | None,
    extras_installed: bool = True,
) -> str:
    """The Summary's Search row detail: the flag, then the resolved model.

    Without the extras no model runs, so the row names keyword search (what
    automatic search runs then, TASK-34100.35) instead of a model. On "only
    when you ask" it is scoped to automatic search (review r1 R1-3): the
    Console's on-request search has no keyword fallback.
    """
    when = "automatic when you chat" if auto_retrieve else "only when you ask"
    if not extras_installed:
        kind = "keyword search"
        if not auto_retrieve:
            kind = "automatic search would use keyword search"
        return f"{when} · {kind}: {SEARCH_EXTRAS_MISSING_SUMMARY}"
    if facts is None or not facts.name:
        return when
    return f"{when} · {facts.name} ({embedding_location_phrase(facts)})"
