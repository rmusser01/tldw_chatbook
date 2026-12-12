"""Qualify native Chat intents through the authenticated writer of this physical file."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

if TYPE_CHECKING:
    from .ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Sync_Interop.chat_replica import ChatReplicaOwner


_writers: WeakValueDictionary[tuple[int, int, int], ChatReplicaOwner] = (
    WeakValueDictionary()
)
_lock = RLock()


def physical_identity(path: str) -> tuple[int, int]:
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino


def remember_writer(owner: ChatReplicaOwner) -> None:
    with _lock:
        _writers[(os.getpid(), *owner.identity)] = owner


def install_chat_capture(db: CharactersRAGDB, conn: sqlite3.Connection) -> None:
    """Qualify writes from product connections; other writers keep an unverified marker."""
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chat_sync_intents'"
    ).fetchone():
        return

    def qualify(intent_id: int) -> None:
        with closing(conn.cursor()) as cursor:
            try:
                with _lock:
                    writer = _writers.get(
                        (os.getpid(), *physical_identity(db.db_path_str))
                    )
                if writer is None:
                    return
                writer.check_authority(cursor)
            except (OSError, ValueError, RuntimeError):
                # Login, recovery and source admission can be unavailable offline.
                # Keep the content-free marker and the native writer's transaction.
                return
            writer.capture_intent(cursor, intent_id)

    conn.create_function("chat_sync_qualify_intent", 1, qualify)
    conn.execute(
        """CREATE TEMP TRIGGER IF NOT EXISTS chat_sync_qualify AFTER INSERT ON main.chat_sync_intents
           BEGIN SELECT chat_sync_qualify_intent(NEW.intent_id); END"""
    )
