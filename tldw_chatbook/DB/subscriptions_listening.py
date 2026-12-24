"""Listening custody and source removal for the Subscriptions database owner."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from sqlite3 import Connection
from threading import local
from typing import TYPE_CHECKING
from uuid import uuid4
from weakref import ref


class ListeningTransactionMixin:
    """Transactions that keep saved listening consistent with its sources."""

    # Supplied by the database class that mixes this in.
    _local: local
    db_path_str: str
    is_memory_db: bool
    if TYPE_CHECKING:

        @property
        def conn(self) -> Connection: ...

    def _bind_memory_listening(self, db_path, directory: Path | None) -> None:
        """Give an in-memory store its own lock name when a caller supplies a directory."""
        self._memory_listening_binding = None
        if directory is not None:
            if str(db_path) != ":memory:" or not directory.is_absolute():
                raise ValueError("memory_binding_requires_private_memory_db")
            self._memory_listening_binding = directory / ("memory-" + uuid4().hex)

    def _remember_listening_image(self, connection) -> None:
        """Record which physical file this thread's new connection opened.

        Core admission prevents cooperative replacement while the handle opens.
        Prepared snapshots compare this receipt later.
        """
        try:
            self._local.listening_image = (
                uuid4().hex if self.is_memory_db else self._listening_file_image()
            )
        except BaseException:
            connection.close()
            raise

    @property
    def listening_binding(self) -> Path:
        """Return the physical lock selection, including an explicit private test binding."""
        if self.is_memory_db:
            if self._memory_listening_binding is None:
                raise ValueError("memory_listening_binding_required")
            return self._memory_listening_binding.resolve()
        return Path(self.db_path_str).resolve()

    def _listening_file_image(self) -> tuple[int, int, int | None]:
        info = self.listening_binding.stat()
        return info.st_dev, info.st_ino, getattr(info, "st_birthtime_ns", None)

    @property
    def listening_image(self) -> tuple[int, int, int | None] | str:
        """Identify the active thread's actual open image under its DB admission."""
        image = self._local.listening_image
        if not self.is_memory_db and image != self._listening_file_image():
            raise ValueError("listening_database_changed")
        return image

    def _pin_listening(self, stack, lease, profile):
        return stack.enter_context(self._listening_context(self, lease, profile))

    def _install_delete_guard(self, connection) -> None:
        # Weak: SQLite's function table is invisible to the cycle collector.
        owner = ref(self)

        def guard():
            live = owner()
            if live is None:
                raise ValueError("listening_destructive_transaction_required")
            return live._guard_listening_delete()

        connection.create_function("listening_delete_guard", 0, guard)

    def _guard_listening_delete(self):
        """SQLite invokes this for each affected row, even with cached statements."""
        if not getattr(self._local, "listening_destructive", False) or (
            getattr(self._local, "listening_write", None) is None
        ):
            raise ValueError("listening_destructive_transaction_required")
        return 1

    @contextmanager
    def listening_transaction(self, *, lease=None, profile=None):
        """Pin custody through the outermost commit or rollback."""
        if getattr(self._local, "transaction_depth", 0):
            holder = getattr(self._local, "listening_write", None)
            if holder is None and lease is None:
                raise ValueError("listening_outer_lease_required")
            if holder is not None and lease is not None and lease is not holder:
                raise ValueError("invalid_listening_lease")
            # An existing native borrower pins the lease through the outermost
            # SQLite commit. A nested mutation cannot expand this custody.
            self._local.listening_write = self._pin_listening(
                self._local.transaction_resources,
                holder if holder is not None else lease,
                profile,
            )
            with self.transaction(immediate=True) as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                else:
                    # Promote a caller's deferred transaction before performing
                    # CAS reads. SQLite refuses a stale read snapshot here.
                    conn.execute(
                        "UPDATE listening_session SET revision=revision WHERE 0"
                    )
                conn.execute("SAVEPOINT listening_mutation")
                try:
                    yield conn
                except BaseException:
                    conn.execute("ROLLBACK TO listening_mutation")
                    raise
                finally:
                    conn.execute("RELEASE listening_mutation")
            return
        with ExitStack() as stack:
            holder = self._pin_listening(stack, lease, profile)
            with self.transaction(immediate=True) as conn:
                self._local.listening_write = holder
                yield conn

    def has_saved_listening(self) -> bool:
        """Whether any profile has a listening session or article audio here.

        Clear leaves an ``empty`` row behind, which protects nothing.
        """
        return bool(
            self.conn.execute(
                "SELECT EXISTS(SELECT 1 FROM listening_session WHERE transport<>'empty') "
                "OR EXISTS(SELECT 1 FROM article_audio)"
            ).fetchone()[0]
        )

    @contextmanager
    def destructive_transaction(self, *, lease=None):
        """Remove sources, taking listening custody only when saved listening exists."""
        if lease is None:
            # Holding SQLite's writer keeps another process from saving listening
            # state before this removal commits, so no lock file is needed here.
            with self.transaction(immediate=True) as conn:
                if not self.has_saved_listening():
                    yield conn
                    return
        with self.listening_transaction(lease=lease) as conn:
            previous = getattr(self._local, "listening_destructive", False)
            self._local.listening_destructive = True
            try:
                yield conn
            finally:
                self._local.listening_destructive = previous

    def delete_article(self, item_id: int, *, lease=None) -> bool:
        with self.destructive_transaction(lease=lease) as conn:
            return (
                conn.execute(
                    "DELETE FROM subscription_items WHERE id=?", (item_id,)
                ).rowcount
                == 1
            )

    def delete_brief(self, brief_id: int, *, lease=None) -> bool:
        with self.destructive_transaction(lease=lease) as conn:
            return (
                conn.execute("DELETE FROM briefings WHERE id=?", (brief_id,)).rowcount
                == 1
            )
