"""
Vector store implementations with citations support.

This module provides vector store interfaces and implementations that support
both basic search and search with citations for source attribution.
"""

# Handle numpy as optional dependency
try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

    # Create a minimal stub for type hints
    class np:
        class ndarray:
            pass


import json
import time
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Dict, List, Mapping, Optional, Protocol, Sequence, Union

import psutil
from loguru import logger
from ..activation import guarded as activation_guarded
from ..activation import execution as activation_execution
from contextlib import nullcontext

from tldw_chatbook.Metrics.metrics_logger import (
    log_counter,
    log_histogram,
    log_gauge,
    timeit,
)
from tldw_chatbook.Backup_Recovery.rag_projection_lifetime import (
    participant as projection_lifetime, store_operation,
)
from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage
from ..generation import store_query
from .citations import Citation, CitationType, SearchResultWithCitations
from .config import validate_chroma_persist_directory


# Import constants from rag_service
MIN_SYSTEM_MEMORY_MB = 500  # Minimum system memory to avoid pressure
MEMORY_PRESSURE_REDUCTION = 0.2  # Fraction to reduce on memory pressure


def _get_cached_process_memory_mb(memory_cache: Dict[str, Any]) -> float:
    """Return process RSS in MB using a short TTL cache to reduce psutil overhead."""
    current_time = time.time()
    if (
        memory_cache["value"] is not None
        and current_time - memory_cache["timestamp"] < memory_cache["ttl"]
    ):
        return memory_cache["value"]

    process = psutil.Process()
    memory_mb = process.memory_info().rss / (1024 * 1024)
    memory_cache["value"] = memory_mb
    memory_cache["timestamp"] = current_time
    return memory_mb

#: Maximum document ids per ``$in`` where-delete in
#: ``ChromaVectorStore.delete_documents``. Chroma's where-delete is a linear
#: metadata scan over the collection, so N changed documents cost N scans
#: when deleted one by one; batching them into ``$in`` lists of this size
#: drops a re-index sweep to ceil(N / 500) scans.
_DOC_ID_DELETE_CHUNK_SIZE = 500


class VectorStoreSearchError(RuntimeError):
    """A vector-store search failed at the underlying backend.

    TASK-38591: ``ChromaVectorStore.search`` used to catch every exception
    and return ``[]``. An empty list is a legitimate, cacheable "no
    matches" answer, while a transient backend failure (connection drop,
    locked store, corrupt index read) is NOT -- ``RAGService.search``
    cached that swallowed ``[]`` for the full cache TTL (default 3600s),
    poisoning the query for an hour. The store now raises this typed error
    instead, and callers that must not hard-fail the app
    (``RAGService.search``) catch it, log it, and degrade to keyword-only
    or empty results WITHOUT writing them to the cache.
    """


@dataclass
class SearchResult:
    """Basic search result for backward compatibility."""

    id: str
    score: float
    document: str
    metadata: dict

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "score": self.score,
            "document": self.document,
            "metadata": self.metadata,
        }


def _build_chroma_where(
    metadata_allowlist: Optional[Mapping[str, Collection[str]]],
) -> Optional[Dict[str, Any]]:
    """Translate a metadata allowlist into a ChromaDB ``where`` clause.

    Args:
        metadata_allowlist: Metadata key -> allowed values. A candidate must
            match every key's allowlist (AND semantics across keys).

    Returns:
        ``None`` when no allowlist is given, so callers omit ``where``
        entirely and keep today's unfiltered query shape. A single-key
        allowlist becomes ``{key: {"$in": sorted(values)}}``; multiple keys
        are combined with ``{"$and": [...]}``, one clause per key.
    """
    if not metadata_allowlist:
        return None

    clauses = [
        {key: {"$in": sorted(values)}} for key, values in metadata_allowlist.items()
    ]
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _passes_metadata_allowlist(
    metadata: Optional[dict],
    metadata_allowlist: Optional[Mapping[str, Collection[str]]],
) -> bool:
    """Check whether stored metadata satisfies an allowlist filter.

    Used by ``InMemoryVectorStore`` to skip candidates before ranking, so
    scoped searches never lose in-scope documents to top-k truncation.

    Args:
        metadata: The candidate's stored metadata (values may be any type,
            e.g. ints, since ChromaDB and the in-memory store both accept
            non-string metadata values).
        metadata_allowlist: Metadata key -> allowed values (allowlist values
            are always strings). ``None``/empty means "no filter".

    Returns:
        True if `metadata` is missing no key's allowlist (i.e. for every
        key in `metadata_allowlist`, ``str(metadata.get(key))`` is a member
        of that key's allowed values). True unconditionally when no
        allowlist is given.
    """
    if not metadata_allowlist:
        return True
    metadata = metadata or {}
    return all(
        str(metadata.get(key)) in values for key, values in metadata_allowlist.items()
    )


class VectorStore(Protocol):
    """
    Protocol defining vector store interface with citations support.

    Using Protocol instead of ABC for lighter weight and better type checking.
    """

    def add(
        self,
        ids: List[str],
        embeddings: Union[np.ndarray, List[List[float]]],
        documents: List[str],
        metadata: List[dict],
    ) -> None:
        """Add documents with embeddings to the store."""
        ...

    def search(
        self,
        query_embedding: Union[np.ndarray, List[float]],
        top_k: int = 10,
        *,
        metadata_allowlist: Optional[Mapping[str, Collection[str]]] = None,
    ) -> List[SearchResult]:
        """Basic search without citations (backward compatibility)."""
        ...

    def search_with_citations(
        self,
        query_embedding: Union[np.ndarray, List[float]],
        query_text: str,
        top_k: int = 10,
        *,
        metadata_allowlist: Optional[Mapping[str, Collection[str]]] = None,
    ) -> List[SearchResultWithCitations]:
        """Enhanced search that includes citations."""
        ...

    def delete_collection(self, name: str) -> bool:
        """Delete a collection by name. Returns True when it was deleted."""
        ...

    def delete_document(self, doc_id: str) -> None:
        """Delete all chunks whose metadata `doc_id` matches (no-op when absent)."""
        ...

    def get_collection_stats(self) -> dict:
        """Get statistics about the collection."""
        ...

    def clear(self) -> None:
        """Clear all data from the store."""
        ...


class ChromaVectorStore:
    """
    ChromaDB implementation with citations support.

    Provides persistent vector storage with metadata support for citations.
    """

    @projection_lifetime.sync_operation
    @activation_guarded
    def __init__(
        self,
        persist_directory: Union[str, Path],
        collection_name: str = "default",
        distance_metric: str = "cosine",
        collection_metadata: Optional[dict] = None,
    ):
        """
        Initialize ChromaDB vector store.

        Args:
            persist_directory: Directory to persist the database
            collection_name: Name of the collection to use
            distance_metric: Distance metric for similarity (cosine, l2, ip)
            collection_metadata: Extra metadata merged into the collection's
                metadata at creation time (alongside ``hnsw:space``)
        """
        # Validated/normalized once here so this and collection_indexes.py's
        # _client() (the other PersistentClient construction site for the
        # same directory) always agree on the exact path string -- see
        # validate_chroma_persist_directory's docstring for why a divergence
        # here would collide with chromadb's SharedSystemClient cache.
        self.persist_directory = validate_chroma_persist_directory(persist_directory)
        self.collection_name = collection_name
        self.distance_metric = distance_metric
        self.collection_metadata = dict(collection_metadata or {})
        self._client = None
        self._collection = None
        self._projection_lock = threading.RLock()

        # Admission precedes the constructor's first filesystem mutation.
        with acquire_storage(self.persist_directory):
            self.persist_directory.mkdir(parents=True, exist_ok=True)

        # Log initialization
        logger.info(
            f"Initializing ChromaVectorStore: collection={collection_name}, "
            f"metric={distance_metric}, persist_dir={persist_directory}"
        )
        log_counter(
            "vector_store_initialized",
            labels={
                "type": "chroma",
                "collection": collection_name,
                "metric": distance_metric,
            },
        )

        # Metrics
        self._add_count = 0
        self._search_count = 0
        self._last_operation_time = None
        self._embedding_dim = None

        # ``$in``-on-delete capability, feature-detected on the first
        # ``delete_documents`` call (None = not probed yet). Per store, not
        # per process: different stores may sit on different Chroma builds.
        self._batch_delete_supported: Optional[bool] = None

        # Memory usage cache
        self._memory_cache = {
            "value": None,
            "timestamp": 0,
            "ttl": 5.0,  # Cache for 5 seconds
        }

    def _get_cached_memory_info(self) -> float:
        """Get memory info with caching to reduce psutil overhead.

        Returns:
            Memory usage in MB
        """
        return _get_cached_process_memory_mb(self._memory_cache)

    @property
    @store_operation
    def client(self):
        """Lazy load ChromaDB client."""
        if self._client is None:
            try:
                import chromadb
                from chromadb.config import Settings

                settings = Settings(anonymized_telemetry=False, allow_reset=True)
                creation = (
                    activation_execution(self)
                    if not (self.persist_directory / "chroma.sqlite3").exists()
                    else nullcontext()
                )
                with creation, projection_lifetime.opening(self.persist_directory) as borrower:
                    self._client = chromadb.PersistentClient(
                        path=str(self.persist_directory), settings=settings
                    )
                    borrower.attach(self._client, self)
                logger.info(
                    f"Initialized ChromaDB PersistentClient at {self.persist_directory}"
                )

            except ImportError:
                raise ImportError(
                    "ChromaDB not installed. Install with: pip install chromadb"
                )
        return self._client

    @property
    @store_operation
    def collection(self):
        """Get or create collection."""
        if self._collection is None:
            # Map distance metrics to ChromaDB's hnsw:space parameter
            metric_map = {
                "cosine": "cosine",
                "l2": "l2",
                "ip": "ip",  # inner product
            }

            from chromadb.errors import NotFoundError

            try:
                self._collection = self.client.get_collection(self.collection_name)
            except NotFoundError:
                with activation_execution(self):
                    self._collection = self.client.get_or_create_collection(
                        name=self.collection_name,
                        metadata={
                            **self.collection_metadata,
                            # hnsw:space is index-determining — keep it LAST so a stray
                            # collection_metadata key can never override the real metric.
                            "hnsw:space": metric_map.get(self.distance_metric, "cosine"),
                        },
                    )
            logger.info(f"Using collection: {self.collection_name}")
        return self._collection

    @property
    def indexing_collection_id(self) -> str:
        """Identify this physical collection independently of query configuration."""
        return f"{self.persist_directory}:{self.collection.id}"

    @timeit("vector_store_add_documents")
    @store_operation
    @activation_guarded
    def add(
        self,
        ids: List[str],
        embeddings: Union[np.ndarray, List[List[float]]],
        documents: List[str],
        metadata: List[dict],
    ) -> None:
        """
        Add documents to the collection.

        Metadata should include fields needed for citations:
        - doc_id: Original document ID
        - doc_title: Human-readable document title
        - chunk_start: Character offset in original document
        - chunk_end: End character offset
        - chunk_index: Index of this chunk
        - author, date, url: Optional citation metadata
        """
        if len(ids) == 0:
            logger.warning("add() called with empty documents")
            return

        start_time = time.time()

        # Log operation metrics
        log_counter(
            "vector_store_add_attempt", labels={"collection": self.collection_name}
        )
        log_histogram("vector_store_batch_size", len(ids))

        # Validate inputs
        if len(ids) != len(documents) or len(ids) != len(metadata):
            raise ValueError("ids, documents, and metadata must have same length")

        # Handle embeddings conversion
        if NUMPY_AVAILABLE and isinstance(embeddings, np.ndarray):
            if embeddings.shape[0] != len(ids):
                raise ValueError(
                    f"embeddings shape {embeddings.shape} doesn't match {len(ids)} documents"
                )

            # Store embedding dimension if not set
            if self._embedding_dim is None and embeddings.shape[1] > 0:
                self._embedding_dim = embeddings.shape[1]
                log_gauge("vector_store_embedding_dim", self._embedding_dim)
                logger.info(f"Detected embedding dimension: {self._embedding_dim}")
            elif (
                self._embedding_dim is not None
                and embeddings.shape[1] != self._embedding_dim
            ):
                # Validate dimension matches for subsequent adds
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self._embedding_dim}, got {embeddings.shape[1]}. "
                    f"All embeddings must have the same dimension."
                )

            # task-34398: chromadb accepts numpy arrays directly (verified on
            # 1.5.8, which types Embeddings as ndarray[int32|float32]), so
            # converting the whole (m, d) matrix to Python lists here -- a
            # full per-add copy on the ingest hot path -- is gone. Coerce
            # dtype/layout only; np.ascontiguousarray is a no-op for an
            # already-contiguous float32 array.
            embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        elif isinstance(embeddings, list):
            # Validate list structure
            if len(embeddings) != len(ids):
                raise ValueError(
                    f"embeddings length {len(embeddings)} doesn't match {len(ids)} documents"
                )
            # Store embedding dimension from first embedding
            if self._embedding_dim is None and embeddings and len(embeddings[0]) > 0:
                self._embedding_dim = len(embeddings[0])
                log_gauge("vector_store_embedding_dim", self._embedding_dim)
                logger.info(f"Detected embedding dimension: {self._embedding_dim}")
            elif self._embedding_dim is not None and embeddings:
                # Validate all embeddings have correct dimension
                for i, emb in enumerate(embeddings):
                    if len(emb) != self._embedding_dim:
                        raise ValueError(
                            f"Embedding dimension mismatch at index {i}: expected {self._embedding_dim}, got {len(emb)}. "
                            f"All embeddings must have the same dimension."
                        )

        # Log document statistics
        doc_lengths = [len(doc) for doc in documents]
        log_histogram(
            "vector_store_document_length", sum(doc_lengths) / len(doc_lengths)
        )

        # Ensure metadata is properly formatted
        processed_metadata = []
        metadata_sizes = []
        for i, meta in enumerate(metadata):
            # ChromaDB requires all metadata values to be strings, ints, or floats
            processed_meta = {}
            for key, value in meta.items():
                if value is None:
                    continue
                elif isinstance(value, (str, int, float)):
                    processed_meta[key] = value
                else:
                    # Convert other types to string
                    processed_meta[key] = str(value)
            processed_metadata.append(processed_meta)
            metadata_sizes.append(len(json.dumps(processed_meta)))

        # Log metadata statistics
        if metadata_sizes:
            log_histogram(
                "vector_store_metadata_size", sum(metadata_sizes) / len(metadata_sizes)
            )

        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=processed_metadata,
            )

            self._add_count += len(ids)
            self._last_operation_time = time.time()

            # Log success metrics
            elapsed = time.time() - start_time
            log_counter("vector_store_documents_added", value=len(ids))
            log_histogram("vector_store_add_time", elapsed)
            log_gauge("vector_store_total_documents", self._add_count)

            logger.info(f"Added {len(ids)} documents to collection in {elapsed:.3f}s")

        except Exception as e:
            log_counter("vector_store_add_error", labels={"error": type(e).__name__})
            logger.opt(exception=True).error(f"Failed to add to ChromaDB: {e}")
            raise

    @timeit("vector_store_search")
    @store_operation
    @store_query
    def search(
        self,
        query_embedding: Union[np.ndarray, List[float]],
        top_k: int = 10,
        *,
        metadata_allowlist: Optional[Mapping[str, Collection[str]]] = None,
    ) -> List[SearchResult]:
        """Basic search without citations (backward compatibility).

        Args:
            query_embedding: Query vector.
            top_k: Number of results to return.
            metadata_allowlist: Optional metadata key -> allowed values.
                Pushed down into ChromaDB's own ``where=`` clause so
                out-of-scope candidates are excluded before ranking/
                truncation, instead of being discarded afterward by a
                caller-side post-filter (which starves top-k for narrow
                scopes). ``None`` (the default) omits ``where`` entirely,
                keeping the exact call shape used before this parameter
                existed.

        Returns:
            List of matching ``SearchResult`` objects, most similar first.

        Raises:
            VectorStoreSearchError: The underlying ChromaDB query failed
                (TASK-38591). Raised instead of the historical swallow to
                ``[]``: an empty list means "no matches" and is cacheable
                by callers, a backend failure is not.
        """
        start_time = time.time()

        # Log search attempt
        log_counter(
            "vector_store_search_attempt", labels={"collection": self.collection_name}
        )
        log_histogram("vector_store_search_top_k", top_k)

        # task-34398: pass ndarray query vectors through to chromadb (which
        # accepts them, verified 1.5.8) instead of paying a list conversion
        # per search. Coerce dtype/layout only -- a no-op for a contiguous
        # float32 vector, the common case.
        if NUMPY_AVAILABLE and isinstance(query_embedding, np.ndarray):
            query_embedding = np.ascontiguousarray(query_embedding, dtype=np.float32)
        elif not isinstance(query_embedding, list):
            raise TypeError(
                f"query_embedding must be numpy array or list, got {type(query_embedding)}"
            )

        try:
            query_kwargs: Dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": top_k,
                "include": ["documents", "metadatas", "distances"],
            }
            where = _build_chroma_where(metadata_allowlist)
            if where is not None:
                query_kwargs["where"] = where

            results = self.collection.query(**query_kwargs)

            search_results = []
            scores = []

            if results["ids"] and results["ids"][0]:
                for i in range(len(results["ids"][0])):
                    score = (
                        1 - results["distances"][0][i]
                    )  # Convert distance to similarity
                    scores.append(score)
                    search_results.append(
                        SearchResult(
                            id=results["ids"][0][i],
                            score=score,
                            document=results["documents"][0][i],
                            metadata=results["metadatas"][0][i] or {},
                        )
                    )

            # Log search metrics
            elapsed = time.time() - start_time
            log_histogram("vector_store_search_time", elapsed)
            log_histogram("vector_store_search_results_count", len(search_results))

            if scores:
                log_histogram(
                    "vector_store_search_avg_score", sum(scores) / len(scores)
                )
                log_histogram("vector_store_search_max_score", max(scores))
                log_histogram("vector_store_search_min_score", min(scores))

            self._search_count += 1
            self._last_operation_time = time.time()
            log_gauge("vector_store_total_searches", self._search_count)

            logger.info(
                f"Search completed in {elapsed:.3f}s, found {len(search_results)} results"
            )
            return search_results

        except Exception as e:
            log_counter("vector_store_search_error", labels={"error": type(e).__name__})
            logger.opt(exception=True).error(f"Search failed: {e}")
            # TASK-38591: never swallow a store failure into ``[]`` -- an
            # empty result is cacheable, a failure is not. See
            # ``VectorStoreSearchError``.
            raise VectorStoreSearchError(
                f"ChromaDB query failed for collection "
                f"{self.collection_name!r}: {e}"
            ) from e

    @store_operation
    @store_query
    def search_with_citations(
        self,
        query_embedding: Union[np.ndarray, List[float]],
        query_text: str,
        top_k: int = 10,
        score_threshold: float = 0.0,
        *,
        metadata_allowlist: Optional[Mapping[str, Collection[str]]] = None,
    ) -> List[SearchResultWithCitations]:
        """
        Enhanced search that includes citations.

        Args:
            query_embedding: Query vector
            query_text: Original query text (used for citation context)
            top_k: Number of results to return
            score_threshold: Minimum score threshold for results
            metadata_allowlist: Optional metadata key -> allowed values,
                forwarded to :meth:`search`'s store-level filtering. See
                :meth:`search` for semantics.

        Returns:
            List of results with citations
        """
        # First, get basic search results
        basic_results = self.search(
            query_embedding, top_k * 2, metadata_allowlist=metadata_allowlist
        )  # Get extra for filtering

        # Filter by score threshold
        filtered_results = [r for r in basic_results if r.score >= score_threshold]

        # Convert to results with citations
        results_with_citations = []

        for result in filtered_results[:top_k]:
            # Create citations from metadata
            citations = self._create_citations_from_result(result, query_text)

            # Create result with citations
            result_with_citations = SearchResultWithCitations(
                id=result.id,
                score=result.score,
                document=result.document,
                metadata=result.metadata,
                citations=citations,
            )
            results_with_citations.append(result_with_citations)

        logger.debug(
            f"Search with citations returned {len(results_with_citations)} results"
        )
        return results_with_citations

    def _create_citations_from_result(
        self, result: SearchResult, query_text: str
    ) -> List[Citation]:
        """Create citations from a search result."""
        citations = []
        metadata = result.metadata

        # Create semantic citation for the chunk
        citation = Citation(
            document_id=metadata.get("doc_id", result.id),
            document_title=metadata.get("doc_title", "Unknown Document"),
            chunk_id=result.id,
            text=result.document[:300] + "..."
            if len(result.document) > 300
            else result.document,
            start_char=int(metadata.get("chunk_start", 0)),
            end_char=int(metadata.get("chunk_end", len(result.document))),
            confidence=result.score,
            match_type=CitationType.SEMANTIC,
            metadata={
                "author": metadata.get("author"),
                "date": metadata.get("date"),
                "url": metadata.get("url"),
                "chunk_index": metadata.get("chunk_index", 0),
                "query": query_text,  # Include query for context
            },
        )
        citations.append(citation)

        # If we have keyword matches in metadata, add exact citations
        if "keyword_matches" in metadata:
            try:
                keyword_matches = json.loads(metadata["keyword_matches"])
                for match in keyword_matches:
                    exact_citation = Citation(
                        document_id=metadata.get("doc_id", result.id),
                        document_title=metadata.get("doc_title", "Unknown Document"),
                        chunk_id=result.id,
                        text=match.get("text", ""),
                        start_char=int(match.get("start", 0)),
                        end_char=int(match.get("end", 0)),
                        confidence=1.0,  # Exact match
                        match_type=CitationType.EXACT,
                        metadata=citation.metadata,
                    )
                    citations.append(exact_citation)
            except (json.JSONDecodeError, TypeError) as e:
                logger.warning(f"Failed to parse keyword_matches: {e}")

        return citations

    @store_operation
    @activation_guarded
    def delete_collection(self, name: str) -> bool:
        """Delete a collection.

        Args:
            name: Name of the collection to delete.

        Returns:
            True when the collection was deleted; False when the underlying
            Chroma delete failed (including "collection not found"). Failures
            are logged, not raised — matching InMemoryVectorStore's
            bool-returning contract — so callers that need hard failure
            (e.g. the retrieval-admin surface) must check the return value.
        """
        try:
            self.client.delete_collection(name)
            if name == self.collection_name:
                self._collection = None
            logger.info(f"Deleted collection: {name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            return False

    @store_operation
    @activation_guarded
    def delete_document(self, doc_id: str) -> None:
        """Delete all chunks belonging to a document (no-op when absent).

        Used before re-indexing an updated document: ChromaDB's ``add``
        silently keeps existing IDs, so without this stale chunks from the
        previous version would survive a re-index.

        Note:
            Deliberately NOT a thin wrapper over :meth:`delete_documents`:
            callers like ``remove_entries`` rely on delete failures raising
            so they can retain tracking state for orphan reconciliation.
            :meth:`delete_documents` is best-effort (never raises delete
            failures); this method keeps the raise-through contract.

        Args:
            doc_id: The document id stored in each chunk's ``doc_id`` metadata.
        """
        self.collection.delete(where={"doc_id": doc_id})
        logger.debug(
            f"Deleted chunks for document {doc_id} from collection {self.collection_name}"
        )

    @store_operation
    @activation_guarded
    def delete_documents(self, doc_ids: Sequence[str]) -> None:
        """Delete all chunks belonging to many documents (no-op when absent).

        The batched form of :meth:`delete_document` for re-index sweeps:
        ids are chunked into ``{"doc_id": {"$in": [...]}}`` where-deletes of
        at most ``_DOC_ID_DELETE_CHUNK_SIZE`` ids each, turning N changed
        documents from N linear metadata scans into ceil(N/500).

        ``$in``-on-delete support is feature-detected once per store (the
        first call doubles as the probe). When the installed Chroma rejects
        it, one warning is logged at detection time and every delete goes
        through the per-document loop from then on. A batch call that fails
        after the probe succeeded (e.g. one poison id in the chunk) falls
        back to per-document deletes for that chunk only, so a single bad
        id cannot block the rest.

        Best-effort like the re-index caller that feeds it: delete failures
        are logged (never raised) because re-indexing is idempotent and
        ``index_batch_optimized`` rewrites the chunks either way.

        Args:
            doc_ids: The document ids stored in each chunk's ``doc_id``
                metadata. Iterated once; duplicates are harmless (a repeat
                delete of an absent document is a no-op).
        """
        ids = list(doc_ids)
        if not ids:
            return
        for start in range(0, len(ids), _DOC_ID_DELETE_CHUNK_SIZE):
            chunk = ids[start : start + _DOC_ID_DELETE_CHUNK_SIZE]
            if self._batch_delete_supported is False:
                # Feature detection already rejected $in: per-doc loop, no
                # repeated probing and no repeated warning.
                self._delete_documents_one_by_one(chunk)
                continue
            try:
                self.collection.delete(where={"doc_id": {"$in": chunk}})
            except Exception as e:
                if self._batch_delete_supported is None:
                    # First call ever: treat the rejection as "this Chroma
                    # build does not accept $in on delete"; probe no further.
                    self._batch_delete_supported = False
                    logger.warning(
                        "Chroma rejected $in on delete; stale-chunk removal "
                        "falls back to per-document deletes "
                        f"(error_type={type(e).__name__})"
                    )
                else:
                    logger.warning(
                        f"Batched stale-chunk delete failed for {len(chunk)} "
                        "documents; retrying them one by one "
                        f"(error_type={type(e).__name__})"
                    )
                self._delete_documents_one_by_one(chunk)
                continue
            self._batch_delete_supported = True
            logger.debug(
                f"Deleted chunks for {len(chunk)} documents from collection "
                f"{self.collection_name}"
            )

    def _delete_documents_one_by_one(self, doc_ids: Sequence[str]) -> None:
        """Best-effort per-document fallback for :meth:`delete_documents`.

        Always called under ``delete_documents``' ``store_operation`` lock
        (reentrant), so no decoration of its own. Each failure is logged and
        skipped so one poison id never blocks the remaining ids.
        """
        for doc_id in doc_ids:
            try:
                self.collection.delete(where={"doc_id": doc_id})
            except Exception as e:
                logger.debug(
                    f"Stale-chunk delete failed for document {doc_id} "
                    f"in collection {self.collection_name} "
                    f"(error_type={type(e).__name__})"
                )

    @store_operation
    @activation_guarded
    def clear(self) -> None:
        """Clear all data from the current collection."""
        try:
            # Get all IDs and delete them
            all_data = self.collection.get()
            if all_data["ids"]:
                self.collection.delete(ids=all_data["ids"])
                logger.info(f"Cleared {len(all_data['ids'])} documents from collection")
        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")

    @timeit("vector_store_get_stats")
    @store_operation
    def get_collection_stats(self) -> dict:
        """Get collection statistics."""
        try:
            count = self.collection.count()

            # Log collection statistics
            log_gauge(
                "vector_store_collection_size",
                count,
                labels={"collection": self.collection_name},
            )

            # Get sample of metadata to show available fields
            sample_data = self.collection.peek(limit=1)
            metadata_fields = set()
            if sample_data["metadatas"]:
                for meta in sample_data["metadatas"]:
                    metadata_fields.update(meta.keys())

            stats = {
                "name": self.collection_name,
                "count": count,
                "persist_directory": str(self.persist_directory),
                "distance_metric": self.distance_metric,
                "metadata_fields": list(metadata_fields),
                "add_count": self._add_count,
                "search_count": self._search_count,
                "last_operation": self._last_operation_time,
            }

            # Try to get embedding dimension. ChromaDB returns "embeddings"
            # as a numpy array (chromadb 1.5.8+); a bare truthiness check
            # on it (or on a multi-value row within it) raises
            # "truth value of an array ... is ambiguous" for both the
            # empty-collection and populated-collection cases, which was
            # silently swallowed by the except below and made every
            # collection -- fresh or not -- report a masked "error" stats
            # payload instead of a trustworthy count. Use explicit length
            # checks instead of truthiness so numpy arrays behave the same
            # as plain lists here.
            sample_embeddings = sample_data.get("embeddings")
            if sample_embeddings is not None and len(sample_embeddings) > 0:
                first_embedding = sample_embeddings[0]
                if first_embedding is not None and len(first_embedding) > 0:
                    stats["embedding_dimension"] = len(first_embedding)
                    self._embedding_dim = stats["embedding_dimension"]

            # Log comprehensive stats
            logger.info(
                f"Collection stats: {count} documents, {len(metadata_fields)} metadata fields"
            )

            return stats
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            return {"name": self.collection_name, "count": 0, "error": str(e)}

    @store_operation
    @activation_guarded
    def add_documents(
        self,
        collection_name: str,
        documents: List[str],
        embeddings: Union[List[List[float]], np.ndarray],
        metadatas: List[dict],
        ids: List[str],
    ) -> bool:
        """
        Add documents to a collection (compatibility method).

        Args:
            collection_name: Name of the collection
            documents: List of document texts
            embeddings: Document embeddings
            metadatas: List of metadata dicts
            ids: Document IDs

        Returns:
            True if successful
        """
        # Switch to the specified collection if different
        if collection_name != self.collection_name:
            self.collection_name = collection_name
            self._collection = None  # Force reload

        # Convert embeddings to numpy array if needed and numpy is available
        if NUMPY_AVAILABLE and isinstance(embeddings, list):
            embeddings = np.array(embeddings)
        # If numpy not available, keep as list - the add method will handle it

        try:
            self.add(ids, embeddings, documents, metadatas)
            return True
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            return False

    @store_operation
    def list_collections(self) -> List[str]:
        """List all collection names."""
        try:
            # Get all collections from ChromaDB
            collections = self.client.list_collections()
            return [col.name for col in collections]
        except Exception as e:
            logger.error(f"Failed to list collections: {e}")
            return []

    @store_operation
    def recovery_snapshot(self, *, written=None):
        """Observe an existing qualified collection without creating or embedding."""
        import chromadb
        from chromadb.api.rust import RustBindingsAPI

        from ..recovery import _LIMIT, _rows, _written_rows

        if chromadb.__version__ != "1.5.8" or not (
            self.persist_directory / "chroma.sqlite3"
        ).is_file():
            raise ValueError("projection_native_format_unavailable")
        client = self.client
        if type(client._server) is not RustBindingsAPI:
            raise ValueError("projection_native_format_unavailable")
        collection = client.get_collection(
            self.collection_name, embedding_function=None, data_loader=None
        )
        metric = collection._model.configuration_json.get("hnsw", {}).get("space")
        count = collection.count()
        if count > _LIMIT:
            raise ValueError("projection_record_limit")
        rows = {}
        expected_count = count if written is None else len(written[0])
        if expected_count > _LIMIT:
            raise ValueError("projection_record_limit")
        for offset in range(0, expected_count, 128):
            if written is None:
                batch = collection.get(
                    limit=128, offset=offset,
                    include=["documents", "metadatas", "embeddings"],
                )
                observed = _rows(
                    batch["ids"], batch["documents"], batch["metadatas"], batch["embeddings"]
                )
            else:
                part = tuple(values[offset:offset + 128] for values in written)
                batch = collection.get(
                    ids=part[0], include=["documents", "metadatas", "embeddings"]
                )
                observed = _written_rows(batch, *part, metric)
            if set(rows) & set(observed):
                raise ValueError("projection_membership_changed")
            rows.update(observed)
        if len(rows) != expected_count or collection.count() != count:
            raise ValueError("projection_membership_changed")
        info = self.persist_directory.stat()
        return {
            "root": (str(self.persist_directory), info.st_dev, info.st_ino),
            "collection": str(collection.id), "rows": rows, "metric": metric,
        }

    def close(self) -> None:
        """Close the native borrower, retaining failed retirement for maintenance."""
        with self._projection_lock:
            client = self._client
            if client is not None and projection_lifetime.close_client(client):
                self._collection = None
                self._client = None


class InMemoryVectorStore:
    """
    Simple in-memory vector store for testing or when persistence isn't needed.

    Implements the same interface as ChromaVectorStore but keeps everything in memory.
    """

    def __init__(
        self,
        distance_metric: str = "cosine",
        max_documents: int = 10000,
        max_collections: int = 10,
        memory_threshold_mb: float = 1024.0,
        collection_metadata: Optional[dict] = None,
    ):
        """
        Initialize in-memory vector store with memory limits.

        Args:
            distance_metric: Distance metric for similarity (cosine, l2, ip)
            max_documents: Maximum number of documents to store (default: 10000)
            max_collections: Maximum number of collections to keep (default: 10)
            memory_threshold_mb: Memory threshold in MB for triggering eviction (default: 1024MB)
            collection_metadata: Accepted for interface parity with
                ChromaVectorStore; unused (in-memory store has no persisted
                collection metadata)
        """
        self.distance_metric = distance_metric
        self.max_documents = max_documents
        self.max_collections = max_collections
        self.memory_threshold_mb = memory_threshold_mb
        # Search and indexing run in different worker threads.
        self._lock = threading.RLock()
        self.ids: List[str] = []
        self.embeddings: List[Union[np.ndarray, List[float]]] = []
        self.documents: List[str] = []
        self.metadata: List[dict] = []

        # Track access order for LRU eviction. Review-B B3: an OrderedDict
        # (front = least recently used) replaces the plain list, so an LRU
        # touch is O(1) `move_to_end` instead of an O(n) `list.remove`.
        self._access_order: "OrderedDict[str, None]" = OrderedDict()
        # Review-B B3: id -> index into the parallel lists above, so the
        # dedupe check and in-place replace in `add` are dict lookups
        # instead of O(n) `in`/`index` scans. Rebuilt wherever the parallel
        # lists shift (eviction, delete_document).
        self._index_by_id: Dict[str, int] = {}
        # Review-B B3: cached (n, d) float32 matrix over `self.embeddings`
        # plus per-row norms, so a cosine search is ONE matmul over
        # pre-normalized rows instead of a per-vector Python loop that
        # recomputed the query norm for every candidate. Appended on add;
        # invalidated (and rebuilt lazily on the next search) wherever the
        # row set shifts -- replace, eviction, delete_document, clear.
        self._matrix: Optional["np.ndarray"] = None
        self._row_norms: Optional["np.ndarray"] = None

        # Collection support (for compatibility) with access tracking
        self._collections: Dict[str, Dict[str, Any]] = {}
        self._collection_access_time: Dict[str, float] = {}
        self._current_collection = "default"

        # Metrics
        self._add_count = 0
        self._search_count = 0
        self._eviction_count = 0
        self._collection_eviction_count = 0
        self._memory_pressure_evictions = 0

        # Memory monitoring
        self._last_memory_check = time.time()
        self._memory_check_interval = 10.0  # Check every 10 seconds
        self._memory_cache = {
            "value": None,
            "timestamp": 0,
            "ttl": 5.0,  # Cache for 5 seconds
        }

        # Track embedding dimension
        self._embedding_dim: Optional[int] = None

        logger.info(
            f"InMemoryVectorStore initialized with max_documents={max_documents}, "
            f"max_collections={max_collections}, memory_threshold_mb={memory_threshold_mb}"
        )

    def _get_cached_memory_info(self) -> float:
        """Get memory info with caching to reduce psutil overhead.

        Returns:
            Memory usage in MB
        """
        return _get_cached_process_memory_mb(self._memory_cache)

    def _check_memory_pressure(self) -> bool:
        """
        Check if memory usage exceeds threshold.

        Returns:
            True if memory pressure detected, False otherwise
        """
        # Only check periodically to avoid performance impact
        current_time = time.time()
        if current_time - self._last_memory_check < self._memory_check_interval:
            return False

        self._last_memory_check = current_time

        try:
            # Get current process memory usage
            memory_mb = self._get_cached_memory_info()

            # Also check system-wide memory if available
            vm = psutil.virtual_memory()
            available_mb = vm.available / (1024 * 1024)

            # Trigger eviction if:
            # 1. Process memory exceeds threshold, OR
            # 2. System available memory is very low
            if (
                memory_mb > self.memory_threshold_mb
                or available_mb < MIN_SYSTEM_MEMORY_MB
            ):
                logger.warning(
                    f"Memory pressure detected: process={memory_mb:.1f}MB, "
                    f"available={available_mb:.1f}MB, threshold={self.memory_threshold_mb}MB"
                )
                return True

        except Exception as e:
            logger.debug(f"Could not check memory pressure: {e}")

        return False

    def _evict_for_memory_pressure(
        self, target_reduction_ratio: float = MEMORY_PRESSURE_REDUCTION
    ):
        """
        Evict documents to reduce memory pressure.

        Args:
            target_reduction_ratio: Fraction of documents to evict (default: 20%)
        """
        num_to_evict = max(1, int(len(self.ids) * target_reduction_ratio))
        logger.info(f"Evicting {num_to_evict} documents due to memory pressure")

        for _ in range(num_to_evict):
            if self._access_order:
                self._evict_lru()
                self._memory_pressure_evictions += 1
            else:
                break

    @activation_guarded
    def add(
        self,
        ids: List[str],
        embeddings: Union[np.ndarray, List[List[float]]],
        documents: List[str],
        metadata: List[dict],
    ) -> None:
        """Add documents to memory with LRU eviction and memory pressure handling."""
        with self._lock:
            if len(ids) == 0:
                return

            # Check memory pressure before adding
            if self._check_memory_pressure():
                self._evict_for_memory_pressure()

            # Handle embeddings based on numpy availability
            if NUMPY_AVAILABLE:
                if not isinstance(embeddings, np.ndarray) or embeddings.dtype != np.float32:
                    embeddings = np.asarray(embeddings, dtype=np.float32)

                # Validate and store embedding dimension
                if self._embedding_dim is None and embeddings.shape[1] > 0:
                    self._embedding_dim = embeddings.shape[1]
                    logger.info(f"Detected embedding dimension: {self._embedding_dim}")
                elif (
                    self._embedding_dim is not None
                    and embeddings.shape[1] != self._embedding_dim
                ):
                    raise ValueError(
                        f"Embedding dimension mismatch: expected {self._embedding_dim}, got {embeddings.shape[1]}. "
                        f"All embeddings must have the same dimension."
                    )
            else:
                # Without numpy, ensure embeddings is a list
                if not isinstance(embeddings, list):
                    raise TypeError(
                        "Without numpy, embeddings must be provided as a list of lists"
                    )

                # Validate embedding dimensions for lists
                if embeddings:
                    # Check first embedding to establish dimension
                    if self._embedding_dim is None and len(embeddings[0]) > 0:
                        self._embedding_dim = len(embeddings[0])
                        logger.info(f"Detected embedding dimension: {self._embedding_dim}")

                    # Validate all embeddings have the same dimension
                    for i, emb in enumerate(embeddings):
                        if len(emb) != self._embedding_dim:
                            raise ValueError(
                                f"Embedding dimension mismatch at index {i}: expected {self._embedding_dim}, got {len(emb)}. "
                                f"All embeddings must have the same dimension."
                            )

            # Add documents, updating existing ones. Review-B B3: the dedupe
            # check is a dict lookup (was an O(n) `in` scan + O(n) `index`).
            new_rows: List[Union[np.ndarray, List[float]]] = []
            for i, id_val in enumerate(ids):
                idx = self._index_by_id.get(id_val)
                if idx is not None:
                    # Update existing
                    self.embeddings[idx] = embeddings[i]
                    self.documents[idx] = documents[i]
                    self.metadata[idx] = metadata[i]
                    # Update access order (O(1) move, was a list remove+append)
                    self._access_order.move_to_end(id_val)
                    # A replaced row invalidates the cached matrix (its norms
                    # are stale); rebuilt lazily on the next search.
                    self._matrix = None
                    self._row_norms = None
                else:
                    # Check if we need to evict due to document limit
                    if len(self.ids) >= self.max_documents:
                        # Evict least recently used
                        self._evict_lru()

                    # Add new
                    self.ids.append(id_val)
                    self.embeddings.append(embeddings[i])
                    self.documents.append(documents[i])
                    self.metadata.append(metadata[i])
                    self._index_by_id[id_val] = len(self.ids) - 1
                    self._access_order[id_val] = None
                    new_rows.append(embeddings[i])

            # Review-B B3: append the new rows to the cached matrix in ONE
            # step per `add` call (a batched index never pays per-vector
            # numpy calls). An invalidated matrix stays None and is rebuilt
            # lazily by the next search.
            if new_rows and self._matrix is not None and NUMPY_AVAILABLE:
                try:
                    stacked = np.vstack(
                        [
                            self._matrix,
                            np.asarray(new_rows, dtype=np.float32).reshape(
                                len(new_rows), -1
                            ),
                        ]
                    )
                    self._matrix = stacked
                    self._row_norms = np.linalg.norm(stacked, axis=1)
                except (ValueError, TypeError):
                    # Ragged rows (should be impossible past the dimension
                    # check above): fall back to a full lazy rebuild.
                    self._matrix = None
                    self._row_norms = None

            self._add_count += len(ids)
            logger.debug(
                f"Added {len(ids)} documents to in-memory store (current size: {len(self.ids)})"
            )

    def _default_collection_cosine_cache(self):
        """Return the cached ``(matrix, row_norms)`` for cosine searches.

        Review-B B3. The cache is appended on ``add`` and invalidated on
        any structural change (replace, eviction, ``delete_document``,
        ``clear``); this helper rebuilds it lazily from the parallel lists
        when invalid. Returns ``(None, None)`` when there is nothing to
        search (keeps the caller on the plain empty-return path).

        Returns:
            Tuple of the (n, d) float32 matrix over ``self.embeddings`` and
            the (n,) float32 row norms, or ``(None, None)`` when empty.
        """
        n = len(self.ids)
        if n == 0:
            return None, None
        if (
            self._matrix is not None
            and self._row_norms is not None
            and self._matrix.shape[0] == n
        ):
            return self._matrix, self._row_norms
        rows = [
            np.asarray(emb, dtype=np.float32).reshape(1, -1)
            for emb in self.embeddings
        ]
        matrix = np.vstack(rows)
        self._matrix = matrix
        self._row_norms = np.linalg.norm(matrix, axis=1)
        return self._matrix, self._row_norms

    def _evict_lru(self) -> None:
        """Evict the least recently used document."""
        if not self._access_order:
            return

        # Review-B B3: the OrderedDict's front IS the LRU entry -- no list
        # scan to find it. Removing the row still shifts the parallel lists
        # after `idx`, so the id index is repaired for the tail (the same
        # O(n) the old `.index`+`.pop` pair cost) and the matrix cache is
        # invalidated for a lazy rebuild.
        lru_id, _ = self._access_order.popitem(last=False)
        idx = self._index_by_id.pop(lru_id)
        self.ids.pop(idx)
        self.embeddings.pop(idx)
        self.documents.pop(idx)
        self.metadata.pop(idx)
        for shifted in range(idx, len(self.ids)):
            self._index_by_id[self.ids[shifted]] = shifted
        self._matrix = None
        self._row_norms = None

        self._eviction_count += 1
        logger.debug(
            f"Evicted document {lru_id} (total evictions: {self._eviction_count})"
        )

    def _compute_similarity(
        self,
        query_embedding: Union[np.ndarray, List[float]],
        doc_embedding: Union[np.ndarray, List[float]],
    ) -> float:
        """Compute similarity based on distance metric with numerical stability."""
        if NUMPY_AVAILABLE:
            # Use numpy for efficiency when available
            if self.distance_metric == "cosine":
                # Cosine similarity with proper zero vector handling
                query_norm = np.linalg.norm(query_embedding)
                doc_norm = np.linalg.norm(doc_embedding)

                # Check for zero vectors
                if query_norm < 1e-6 or doc_norm < 1e-6:
                    # Zero vectors have no meaningful similarity
                    return 0.0

                # Normalize vectors
                query_normalized = query_embedding / query_norm
                doc_normalized = doc_embedding / doc_norm

                # Compute cosine similarity (clamp to [-1, 1] for numerical stability)
                similarity = np.dot(query_normalized, doc_normalized)
                return float(np.clip(similarity, -1.0, 1.0))

            elif self.distance_metric == "l2":
                # Negative L2 distance (so higher is more similar)
                distance = np.linalg.norm(query_embedding - doc_embedding)
                # Convert to similarity score (bounded between 0 and 1)
                return float(1.0 / (1.0 + distance))

            elif self.distance_metric == "ip":
                # Inner product
                return float(np.dot(query_embedding, doc_embedding))
        else:
            # Pure Python implementations
            # Ensure we're working with lists
            if not isinstance(query_embedding, list):
                query_embedding = list(query_embedding)
            if not isinstance(doc_embedding, list):
                doc_embedding = list(doc_embedding)

            if self.distance_metric == "cosine":
                # Compute dot product and norms
                dot_product = sum(q * d for q, d in zip(query_embedding, doc_embedding))
                query_norm = sum(q * q for q in query_embedding) ** 0.5
                doc_norm = sum(d * d for d in doc_embedding) ** 0.5

                # Check for zero vectors
                if query_norm < 1e-6 or doc_norm < 1e-6:
                    return 0.0

                # Compute cosine similarity
                similarity = dot_product / (query_norm * doc_norm)
                # Clamp to [-1, 1]
                return float(max(-1.0, min(1.0, similarity)))

            elif self.distance_metric == "l2":
                # Compute L2 distance
                distance = (
                    sum((q - d) ** 2 for q, d in zip(query_embedding, doc_embedding))
                    ** 0.5
                )
                # Convert to similarity score
                return float(1.0 / (1.0 + distance))

            elif self.distance_metric == "ip":
                # Inner product
                return float(sum(q * d for q, d in zip(query_embedding, doc_embedding)))

        raise ValueError(f"Unknown distance metric: {self.distance_metric}")

    def search(
        self,
        query_embedding_or_collection: Optional[
            Union[str, np.ndarray, List[float]]
        ] = None,
        query_embedding_or_top_k: Optional[Union[np.ndarray, List[float], int]] = None,
        top_k: int = 10,
        *,
        metadata_allowlist: Optional[Mapping[str, Collection[str]]] = None,
        **kwargs,
    ) -> List[SearchResult]:
        """Search using the specified distance metric.

        Supports both the current API, ``search(query_embedding, top_k=10)``,
        and the collection-compatible API used by older callers,
        ``search(collection_name, query_embedding, top_k=10)``.

        Args:
            query_embedding_or_collection: Query vector, or (legacy API) a
                collection name with the vector passed as the next argument.
            query_embedding_or_top_k: Query vector (legacy API) or ``top_k``
                when the first argument is the query vector directly.
            top_k: Number of results to return.
            metadata_allowlist: Optional metadata key -> allowed values.
                Candidates are excluded *before* similarity ranking/
                truncation to ``top_k``, so an in-scope document is never
                starved out by higher-ranked out-of-scope documents.
                ``None`` (the default) keeps every candidate, exactly as
                before this parameter existed.
            **kwargs: ``n_results`` (legacy alias for ``top_k``) or
                ``query_embedding`` (legacy alias for the query vector).

        Returns:
            List of matching ``SearchResult`` objects, most similar first.
            Scores are on the metric's own scale (TASK-38592), unified with
            ``ChromaVectorStore``: raw cosine in ``[-1, 1]``,
            ``1/(1+distance)`` in ``(0, 1]`` for l2, and inner product
            clamped to ``[0, 1]``.
        """
        with self._lock:
            if "n_results" in kwargs:
                top_k = int(kwargs.pop("n_results"))
            if query_embedding_or_collection is None and "query_embedding" in kwargs:
                query_embedding_or_collection = kwargs.pop("query_embedding")
            if kwargs:
                unexpected = ", ".join(sorted(kwargs.keys()))
                raise TypeError(f"Unexpected search keyword argument(s): {unexpected}")
            if query_embedding_or_collection is None:
                raise TypeError("query_embedding is required")

            collection_name: Optional[str] = None
            if isinstance(query_embedding_or_collection, str):
                collection_name = query_embedding_or_collection
                query_embedding = query_embedding_or_top_k
                if query_embedding is None or isinstance(query_embedding, int):
                    raise TypeError(
                        "query_embedding is required when searching a named collection"
                    )
            else:
                query_embedding = query_embedding_or_collection
                if isinstance(query_embedding_or_top_k, int):
                    top_k = query_embedding_or_top_k

            if collection_name is not None:
                collection = self._collections.get(collection_name)
                if not collection or not collection["embeddings"]:
                    return []
                ids = collection["ids"]
                embeddings = collection["embeddings"]
                documents = collection["documents"]
                metadata = collection["metadata"]
                self._collection_access_time[collection_name] = time.time()
            else:
                if not self.embeddings:
                    return []
                ids = self.ids
                embeddings = self.embeddings
                documents = self.documents
                metadata = self.metadata

            if (
                isinstance(query_embedding, list)
                and len(query_embedding) == 1
                and isinstance(query_embedding[0], (list, tuple))
            ):
                query_embedding = query_embedding[0]

            if (
                NUMPY_AVAILABLE
                and isinstance(query_embedding, np.ndarray)
                and query_embedding.ndim == 2
                and query_embedding.shape[0] == 1
            ):
                query_embedding = query_embedding[0]

            if not embeddings:
                return []

            # Handle query embedding conversion based on numpy availability
            if NUMPY_AVAILABLE:
                if not isinstance(query_embedding, np.ndarray):
                    query_embedding = np.array(query_embedding)
            else:
                # Without numpy, ensure it's a list
                if not isinstance(query_embedding, list):
                    raise TypeError("Without numpy, query_embedding must be a list")

            # Compute similarities, skipping candidates outside the allowlist
            # *before* ranking so a narrow scope can't be starved out by
            # higher-similarity out-of-scope candidates being truncated first.
            #
            # Review-B B3 fast path: for the numpy cosine metric over the
            # default collection, one matmul over the cached matrix replaces
            # the per-vector Python loop (which recomputed the QUERY norm for
            # every candidate). The math is the same cosine the per-vector
            # helper computes: rows pre-normalized by their cached norms, the
            # query normalized once, zero vectors scoring 0.0, results clamped
            # to [-1, 1]. Every other metric (l2/ip) and the no-numpy fallback
            # keep the per-vector loop below, unchanged.
            fast_path = (
                NUMPY_AVAILABLE
                and self.distance_metric == "cosine"
                and collection_name is None
            )
            if fast_path:
                matrix, row_norms = self._default_collection_cosine_cache()
                if matrix is not None:
                    query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
                    if query_vec.shape[0] != matrix.shape[1]:
                        # Dimension mismatch falls through to the per-vector
                        # helper so its error surfaces exactly as before.
                        fast_path = False
                    else:
                        query_norm = float(np.linalg.norm(query_vec))
                        if metadata_allowlist is not None:
                            allowed = [
                                i
                                for i in range(matrix.shape[0])
                                if _passes_metadata_allowlist(
                                    metadata[i], metadata_allowlist
                                )
                            ]
                        else:
                            allowed = list(range(matrix.shape[0]))
                        if query_norm < 1e-6:
                            # Zero query vector: no meaningful similarity to
                            # anything (the per-vector helper returns 0.0).
                            similarities = [(i, 0.0) for i in allowed]
                        elif not allowed:
                            similarities = []
                        else:
                            indices = np.asarray(allowed, dtype=np.intp)
                            unit_query = query_vec / query_norm
                            sims = matrix[indices] @ unit_query
                            norms = row_norms[indices]
                            # Zero-norm rows score 0.0, mirroring the
                            # per-vector helper's zero-vector guard.
                            sims = np.where(norms < 1e-6, 0.0, sims / norms)
                            sims = np.clip(sims, -1.0, 1.0)
                            similarities = list(zip(allowed, (float(s) for s in sims)))

            if not fast_path:
                similarities = []
                for i, emb in enumerate(embeddings):
                    if not _passes_metadata_allowlist(metadata[i], metadata_allowlist):
                        continue
                    similarity = self._compute_similarity(query_embedding, emb)
                    similarities.append((i, similarity))

            # Sort by similarity (descending)
            similarities.sort(key=lambda x: x[1], reverse=True)
            top_results = similarities[:top_k]

            # Convert to SearchResult
            results = []
            for idx, score in top_results:
                # Update access order for LRU
                id_val = ids[idx]
                if collection_name is None:
                    self._access_order.move_to_end(id_val)

                # TASK-38592: cosine and l2 similarities from
                # `_compute_similarity` (and the B3 fast path) are already
                # on their FINAL scales -- RAW cosine in [-1, 1], matching
                # ChromaVectorStore's ``1 - distance`` mapping, and
                # ``1/(1+distance)`` in (0, 1] for l2. The historical
                # remapping here double-normalized l2 (a perfect match
                # scored 0.5, and the farther a chunk was the HIGHER it
                # scored) and rescaled cosine to [0, 1], so the same
                # score_threshold meant different things per backend. Only
                # inner product, which is unbounded, still needs clamping.
                if self.distance_metric == "ip":
                    normalized_score = max(0, min(1, score))  # Clamp to [0, 1]
                else:  # cosine (raw) and l2 (1/(1+distance))
                    normalized_score = score

                results.append(
                    SearchResult(
                        id=ids[idx],
                        score=normalized_score,
                        document=documents[idx],
                        metadata=metadata[idx],
                    )
                )

            self._search_count += 1
            return results

    def search_with_citations(
        self,
        query_embedding: Union[np.ndarray, List[float]],
        query_text: str,
        top_k: int = 10,
        score_threshold: float = 0.0,
        *,
        metadata_allowlist: Optional[Mapping[str, Collection[str]]] = None,
    ) -> List[SearchResultWithCitations]:
        """Enhanced search with citations.

        Args:
            query_embedding: Query vector.
            query_text: Original query text (kept for interface parity with
                ``ChromaVectorStore``; unused for citation generation here).
            top_k: Number of results to return.
            score_threshold: Minimum score threshold for results.
            metadata_allowlist: Optional metadata key -> allowed values,
                forwarded to :meth:`search`'s store-level filtering. See
                :meth:`search` for semantics.

        Returns:
            List of results with citations.
        """
        # Get basic results (get extra to account for filtering)
        basic_results = self.search(
            query_embedding, top_k * 2, metadata_allowlist=metadata_allowlist
        )

        # Filter by score threshold
        filtered_results = [r for r in basic_results if r.score >= score_threshold]

        # Convert to results with citations
        results_with_citations = []
        for result in filtered_results[:top_k]:
            # Create citation
            citation = Citation(
                document_id=result.metadata.get("doc_id", result.id),
                document_title=result.metadata.get("doc_title", "Unknown Document"),
                chunk_id=result.id,
                text=result.document[:300] + "..."
                if len(result.document) > 300
                else result.document,
                start_char=int(result.metadata.get("chunk_start", 0)),
                end_char=int(result.metadata.get("chunk_end", len(result.document))),
                confidence=result.score,
                match_type=CitationType.SEMANTIC,
                metadata={
                    "author": result.metadata.get("author"),
                    "date": result.metadata.get("date"),
                    "url": result.metadata.get("url"),
                    "chunk_index": result.metadata.get("chunk_index", 0),
                },
            )

            result_with_citations = SearchResultWithCitations(
                id=result.id,
                score=result.score,
                document=result.document,
                metadata=result.metadata,
                citations=[citation],
            )
            results_with_citations.append(result_with_citations)

        return results_with_citations

    @activation_guarded
    def delete_collection(self, name: str) -> bool:
        """Delete a specific collection."""
        with self._lock:
            deleted = False
            if name in self._collections:
                del self._collections[name]
                if name in self._collection_access_time:
                    del self._collection_access_time[name]
                logger.info(f"Deleted collection: {name}")
                deleted = True

            # If it's the current collection, also clear main storage
            if name == self._current_collection or name == "default":
                self.clear()
                deleted = True

            return deleted

    @activation_guarded
    def delete_document(self, doc_id: str) -> None:
        """Delete all chunks belonging to a document (no-op when absent).

        Mirrors ``ChromaVectorStore.delete_document`` so re-indexing an
        updated document never leaves stale chunks behind.

        Args:
            doc_id: The document id stored in each chunk's ``doc_id`` metadata.
        """
        with self._lock:
            keep_indices = [
                i
                for i, meta in enumerate(self.metadata)
                if not (isinstance(meta, dict) and meta.get("doc_id") == doc_id)
            ]
            if len(keep_indices) == len(self.ids):
                return

            keep_set = set(keep_indices)
            removed_ids = {self.ids[i] for i in range(len(self.ids)) if i not in keep_set}
            self.ids = [self.ids[i] for i in keep_indices]
            self.embeddings = [self.embeddings[i] for i in keep_indices]
            self.documents = [self.documents[i] for i in keep_indices]
            self.metadata = [self.metadata[i] for i in keep_indices]
            # Review-B B3: the row set shifted wholesale -- rebuild the id
            # index and the OrderedDict LRU together with the lists, and drop
            # the matrix cache (rebuilt lazily on the next search).
            self._index_by_id = {id_val: i for i, id_val in enumerate(self.ids)}
            self._access_order = OrderedDict(
                (id_val, None)
                for id_val in self._access_order
                if id_val not in removed_ids
            )
            self._matrix = None
            self._row_norms = None
            logger.debug(
                f"Deleted {len(removed_ids)} chunks for document {doc_id} from in-memory store"
            )

    @activation_guarded
    def clear(self) -> None:
        """Clear all data."""
        with self._lock:
            self.ids.clear()
            self.embeddings.clear()
            self.documents.clear()
            self.metadata.clear()
            self._access_order.clear()
            self._index_by_id.clear()
            self._matrix = None
            self._row_norms = None
            self._eviction_count = 0
            self._memory_pressure_evictions = 0
            logger.info("Cleared in-memory vector store")

    def get_collection_stats(self) -> dict:
        """Get stats."""
        with self._lock:
            stats = {
                "type": "in_memory",
                "count": len(self.ids),
                "max_documents": self.max_documents,
                "max_collections": self.max_collections,
                "distance_metric": self.distance_metric,
                "memory_threshold_mb": self.memory_threshold_mb,
                "add_count": self._add_count,
                "search_count": self._search_count,
                "eviction_count": self._eviction_count,
                "collection_eviction_count": self._collection_eviction_count,
                "memory_pressure_evictions": self._memory_pressure_evictions,
                "collections_count": len(self._collections),
                "memory_usage_pct": (len(self.ids) / self.max_documents * 100)
                if self.max_documents > 0
                else 0,
            }

            # Add embedding dimension if we have data
            if self.embeddings:
                if NUMPY_AVAILABLE and hasattr(self.embeddings[0], "shape"):
                    stats["embedding_dimension"] = self.embeddings[0].shape[0]
                    # Estimate memory usage in MB
                    embedding_size = (
                        self.embeddings[0].nbytes * len(self.embeddings) / (1024 * 1024)
                    )
                else:
                    # For lists, get length of first embedding
                    stats["embedding_dimension"] = len(self.embeddings[0])
                    # Estimate memory usage for lists (8 bytes per float)
                    embedding_size = (
                        len(self.embeddings) * len(self.embeddings[0]) * 8 / (1024 * 1024)
                    )

                text_size = sum(len(doc) for doc in self.documents) / (1024 * 1024)
                stats["estimated_memory_mb"] = embedding_size + text_size

            # Add current memory status
            try:
                stats["process_memory_mb"] = self._get_cached_memory_info()

                vm = psutil.virtual_memory()
                stats["system_available_mb"] = vm.available / (1024 * 1024)
                stats["system_percent_used"] = vm.percent
            except Exception:
                pass

            return stats

    @activation_guarded
    def add_documents(
        self,
        collection_name: str,
        documents: List[str],
        embeddings: Union[List[List[float]], np.ndarray],
        metadatas: List[dict],
        ids: List[str],
    ) -> bool:
        """
        Add documents to a collection (compatibility method).

        Args:
            collection_name: Name of the collection
            documents: List of document texts
            embeddings: Document embeddings
            metadatas: List of metadata dicts
            ids: Document IDs

        Returns:
            True if successful
        """
        with self._lock:
            # Store current collection
            self._current_collection = collection_name

            # Convert embeddings to numpy array if needed and numpy is available
            if NUMPY_AVAILABLE:
                embeddings = np.asarray(embeddings, dtype=np.float32)

            # Initialize collection if it doesn't exist
            if collection_name not in self._collections:
                # Check if we need to evict a collection
                if len(self._collections) >= self.max_collections:
                    # Find and remove least recently used collection
                    lru_collection = min(
                        self._collection_access_time.keys(),
                        key=lambda k: self._collection_access_time.get(k, 0),
                    )
                    del self._collections[lru_collection]
                    del self._collection_access_time[lru_collection]
                    self._collection_eviction_count += 1
                    logger.debug(
                        f"Evicted collection '{lru_collection}' (total evictions: {self._collection_eviction_count})"
                    )

                self._collections[collection_name] = {
                    "ids": [],
                    "embeddings": [],
                    "documents": [],
                    "metadata": [],
                }

            # Update access time
            self._collection_access_time[collection_name] = time.time()

            # Add to the main store (for backward compatibility)
            self.add(ids, embeddings, documents, metadatas)

            # Also track in collections with size limit per collection
            collection = self._collections[collection_name]

            # Limit collection size to prevent unbounded growth
            max_per_collection = self.max_documents // max(len(self._collections), 1)

            # If adding would exceed limit, remove oldest items
            total_after_add = len(collection["ids"]) + len(ids)
            if total_after_add > max_per_collection:
                items_to_remove = total_after_add - max_per_collection
                collection["ids"] = collection["ids"][items_to_remove:]
                collection["embeddings"] = collection["embeddings"][items_to_remove:]
                collection["documents"] = collection["documents"][items_to_remove:]
                collection["metadata"] = collection["metadata"][items_to_remove:]

            # Now add the new items
            collection["ids"].extend(ids)
            collection["embeddings"].extend(
                list(embeddings) if isinstance(embeddings, np.ndarray) else embeddings
            )
            collection["documents"].extend(documents)
            collection["metadata"].extend(metadatas)

            return True

    def list_collections(self) -> List[str]:
        """List all collection names."""
        with self._lock:
            return list(self._collections.keys())

    def close(self) -> None:
        """Close the store and clean up resources."""
        with self._lock:
            # For in-memory store, just clear everything
            self.clear()
            self._collections.clear()
            self._collection_access_time.clear()
            logger.info("InMemoryVectorStore closed")


# Factory function for creating vector stores


def create_vector_store(
    store_type: str,
    persist_directory: Optional[Union[str, Path]] = None,
    collection_name: str = "default",
    distance_metric: str = "cosine",
    collection_metadata: Optional[dict] = None,
    **kwargs,
) -> VectorStore:
    """
    Factory function to create vector stores.

    Args:
        store_type: Type of vector store - "chroma", "memory"
        persist_directory: Directory for persistent stores (required for chroma)
        collection_name: Name of the collection
        distance_metric: Distance metric to use
        collection_metadata: Extra metadata to stamp on a newly created
            collection (e.g. fingerprint provenance); forwarded to both
            store implementations
        **kwargs: Additional arguments passed to the store constructor

    Returns:
        Vector store instance

    Raises:
        ValueError: If required parameters are missing or store type is unknown
    """
    store_type = store_type.lower()

    if store_type == "chroma":
        if persist_directory is None:
            raise ValueError("persist_directory required for ChromaDB")
        return ChromaVectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
            distance_metric=distance_metric,
            collection_metadata=collection_metadata,
            **kwargs,
        )

    elif store_type == "memory" or store_type == "inmemory":
        max_documents = kwargs.pop("max_documents", 10000)
        return InMemoryVectorStore(
            distance_metric=distance_metric,
            max_documents=max_documents,
            collection_metadata=collection_metadata,
            **kwargs,
        )

    else:
        # Default to in-memory if unknown type
        logger.warning(
            f"Unknown vector store type: {store_type}. Using in-memory store."
        )
        max_documents = kwargs.pop("max_documents", 10000)
        return InMemoryVectorStore(
            distance_metric=distance_metric,
            max_documents=max_documents,
            collection_metadata=collection_metadata,
            **kwargs,
        )
