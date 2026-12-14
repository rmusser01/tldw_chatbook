"""
Simple database connection pool for FTS5 searches.
"""

import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional
from loguru import logger

from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase


# Global connection pools: one pooled `MediaDatabase` per db_path, reused
# across searches. `MediaDatabase` already manages a thread-local SQLite
# connection internally (see `_get_thread_connection`/`transaction()`), which
# is the pooling behavior callers (`RAGService._perform_fts5_search`, via its
# `pool.transaction()` call) need -- so the pool IS the `MediaDatabase`
# instance, not a bare path/size record.
_connection_pools: Dict[str, MediaDatabase] = {}

# Qodo PR #1428 finding 3: the dict above was guarded only by an unlocked
# check-then-set (`if db_path not in _connection_pools: ... [construct] ...`).
# `MediaDatabase.__init__` runs schema init immediately, so two threads
# racing the first keyword search for the same path could both pass the
# `not in` check before either stored its instance, each construct their own
# `MediaDatabase`, and the loser's instance (and its open sqlite connection)
# is simply overwritten and leaked. This lock makes first-construction
# single-flight: one thread builds, the rest reuse it.
_connection_pools_lock = threading.Lock()


class _PoolThread(ThreadPoolExecutor):
    """One pool's only thread (TASK-38714).

    The database is built here and every search runs here, so they reuse its
    one thread-local connection, and `close_all_pools()` closes it here: a
    close on any other thread reaches only that thread's own connection.
    Work queued behind the close is refused instead of reopening it.
    """

    def __init__(self) -> None:
        super().__init__(1, thread_name_prefix="rag-fts5-pool")
        self.retired = False  # written and read only on the pool thread

    def submit(self, fn, /, *args, **kwargs):
        return super().submit(self._unless_retired, fn, *args, **kwargs)

    def _unless_retired(self, fn, *args, **kwargs):
        if self.retired:
            raise RuntimeError("media search pool closed")
        return fn(*args, **kwargs)

    def retire(self, db) -> None:
        try:
            db.close_connection()
        finally:
            self.retired = True


# Kept past `close_all_pools()`, so a search still holding a closed pool gets
# its shut-down thread (and an error to retry on), never the default executor.
_pool_threads: "weakref.WeakKeyDictionary[object, _PoolThread]" = (
    weakref.WeakKeyDictionary()
)


# The services using each pool (TASK-38956). Pools are shared by db_path, so a
# service's close retires only the pools no other live service still uses.
_pool_users: "dict[str, weakref.WeakSet[object]]" = {}


def get_connection_pool(
    db_path: str, pool_size: int = 3, *, user: object = None
) -> MediaDatabase:
    """
    Get or create the pooled `MediaDatabase` connection for the given database.

    `pool_size` is accepted for backward API compatibility but unused --
    `MediaDatabase` hands out one connection per calling thread rather than
    capping a fixed pool. A `user` keeps the pool open until it calls
    `release_pools`.
    """
    # Fast path: no lock needed once the pool for this path already exists.
    pool = _connection_pools.get(db_path)
    if pool is not None and (user is None or user in _pool_users.get(db_path, ())):
        return pool

    # Slow path: double-checked locking so only one thread ever constructs
    # the `MediaDatabase` for a given path, even under concurrent first
    # callers.
    with _connection_pools_lock:
        pool = _connection_pools.get(db_path)
        if pool is None:
            logger.debug(f"Opening pooled media database connection: {db_path}")
            _register_pause_listener()
            thread = _PoolThread()
            try:
                pool = thread.submit(
                    MediaDatabase, db_path=db_path, client_id="rag_service_fts5"
                ).result()
            except BaseException:
                thread.shutdown(wait=False)
                raise
            _pool_threads[pool] = thread
            _connection_pools[db_path] = pool
        if user is not None:
            _pool_users.setdefault(db_path, weakref.WeakSet()).add(user)
        return pool


def pool_executor(pool: object) -> Optional[ThreadPoolExecutor]:
    """Return the one thread ``pool``'s searches must run on.

    Args:
        pool: A pool returned by ``get_connection_pool``.

    Returns:
        The pool's own one-thread executor, or ``None`` (the loop's default
        executor) for a pool this module never built, such as a test double.
    """
    try:
        return _pool_threads.get(pool)
    except TypeError:  # a double that takes no weak reference
        return None


def _retire_pool(db_path: str, db: MediaDatabase) -> None:
    """Close one pool's connection on its own thread, then that thread."""
    thread = _pool_threads[db]
    try:
        thread.submit(thread.retire, db).result()
    except Exception as e:
        logger.debug(f"Error closing pooled connection for {db_path}: {e}")
    thread.shutdown(wait=True)


def release_pools(user: object) -> None:
    """Drop ``user`` from its pools, retiring each one it was the last user of."""
    with _connection_pools_lock:
        for db_path, users in list(_pool_users.items()):
            if user not in users:
                continue
            users.discard(user)
            if users:
                continue
            del _pool_users[db_path]
            db = _connection_pools.pop(db_path, None)
            if db is not None:
                _retire_pool(db_path, db)


def _register_pause_listener() -> None:
    """Have a backup's local pause retire the pools (TASK-34100.16.1.5).

    Each pool's thread keeps its Media connection open between searches, and a
    pause can only wait for another thread's connection to close, not close it.
    Called with ``_connection_pools_lock`` held, whenever a pool is built.
    """
    from tldw_chatbook.Backup_Recovery import storage_admission

    if _retire_pools_for_local_pause not in storage_admission._pause_listeners:
        storage_admission._pause_listeners.append(_retire_pools_for_local_pause)


def _retire_pools_for_local_pause() -> None:
    """Close every pool's connection on its own thread, without waiting.

    A local-pause listener: it takes no storage and returns promptly, and the
    pause's drain then waits for the closes. Users stay registered, so the next
    search (``get_connection_pool``) builds a fresh pool; a search still holding
    a retired pool gets an error and retries on a fresh one (TASK-38714).
    """
    if not _connection_pools_lock.acquire(timeout=1.0):
        return  # a pool is being built; the drain reports what stays open
    try:
        pools = list(_connection_pools.values())
        _connection_pools.clear()
    finally:
        _connection_pools_lock.release()
    for db in pools:
        thread = _pool_threads.get(db)
        if thread is None:
            continue
        try:
            thread.submit(thread.retire, db)
            thread.shutdown(wait=False)
        except Exception as e:  # noqa: BLE001 - a pause listener must not raise
            logger.debug(
                "Pooled media connection not retired for pause: {}", type(e).__name__
            )


def close_all_pools():
    """Close each pool's connection on its own thread, then that thread."""
    with _connection_pools_lock:
        for db_path, db in _connection_pools.items():
            _retire_pool(db_path, db)
        _connection_pools.clear()
        _pool_users.clear()
        logger.debug("Closed and cleared all connection pool references")
