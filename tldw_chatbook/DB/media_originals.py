"""Originals explicitly selected for import, owned by the same SQLite database as Media."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import mimetypes
import os
from pathlib import Path
import sqlite3
import stat
from tempfile import TemporaryFile
from typing import BinaryIO, Iterator, NamedTuple

from tldw_chatbook.Utils.path_validation import validate_path_simple

CHUNK = 256 * 1024


class Original(NamedTuple):
    filename: str
    content_type: str
    size_bytes: int
    payload_hash: str


def _digest_copy(
    source: BinaryIO, destination: BinaryIO | None = None
) -> tuple[int, str]:
    size = 0
    digest = hashlib.sha256()
    while chunk := source.read(CHUNK):
        size += len(chunk)
        digest.update(chunk)
        if destination is not None:
            destination.write(chunk)
    return size, "sha256:" + digest.hexdigest()


def _stored_row(conn, digest):
    return conn.execute(
        "SELECT rowid,size_bytes,bytes IS NULL FROM media_original_blobs WHERE digest=?",
        (digest,),
    ).fetchone()


def _copy_stored(conn, row, size: int, digest: str, destination: BinaryIO | None):
    if row is None or row[1] != size:
        raise ValueError("Media original integrity failure")
    if row[2]:
        running, total = hashlib.sha256(), 0
        parts = conn.execute(
            "SELECT part,bytes FROM media_original_blob_parts WHERE digest=? ORDER BY part",
            (digest,),
        )
        for pos, (part, chunk) in enumerate(parts):
            total += len(chunk)
            if part != pos or total > size:
                raise ValueError("Media original integrity failure")
            running.update(chunk)
            if destination is not None:
                destination.write(chunk)
        actual = total, "sha256:" + running.hexdigest()
    else:
        with conn.blobopen(
            "media_original_blobs", "bytes", row[0], readonly=True
        ) as blob:
            actual = _digest_copy(blob, destination)
    if actual != (size, digest):
        raise ValueError("Media original integrity failure")


def store_blob(
    conn: sqlite3.Connection, source: BinaryIO, size: int, digest: str
) -> None:
    """Verify the source and install bytes atomically, including files larger than SQLite values."""
    source.seek(0)
    row = _stored_row(conn, digest)
    limit = conn.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) // 2
    if row is not None:
        _copy_stored(conn, row, size, digest, None)
        actual = _digest_copy(source)
    elif size <= min(8 * 1024 * 1024, limit):
        inserted = conn.execute(
            "INSERT INTO media_original_blobs(digest,size_bytes,bytes) VALUES(?,?,zeroblob(?))",
            (digest, size, size),
        )
        with conn.blobopen("media_original_blobs", "bytes", inserted.lastrowid) as blob:
            try:
                actual = _digest_copy(source, blob)
            except ValueError as error:
                raise ValueError("Media original integrity failure") from error
    else:
        conn.execute(
            "INSERT INTO media_original_blobs(digest,size_bytes) VALUES(?,?)",
            (digest, size),
        )
        running, total, part = hashlib.sha256(), 0, 0
        while chunk := source.read(min(CHUNK, limit)):
            total += len(chunk)
            if total > size:
                raise ValueError("Media original integrity failure")
            running.update(chunk)
            conn.execute(
                "INSERT INTO media_original_blob_parts VALUES(?,?,?)",
                (digest, part, chunk),
            )
            part += 1
        actual = total, "sha256:" + running.hexdigest()
    if actual != (size, digest):
        raise ValueError("Media original integrity failure")


def copy_verified_original(db, original: Original, destination: BinaryIO) -> None:
    """Copy one original into a bounded staging stream in the calling DB worker."""
    conn = db.get_connection()
    _copy_stored(
        conn,
        _stored_row(conn, original.payload_hash),
        original.size_bytes,
        original.payload_hash,
        destination,
    )
    destination.seek(0)


def link_original(conn, media_uuid: str, original: Original) -> None:
    conn.execute(
        """INSERT INTO media_original_files VALUES(?,?,?,?,?) ON CONFLICT(media_uuid) DO UPDATE SET
           filename=excluded.filename,content_type=excluded.content_type,size_bytes=excluded.size_bytes,payload_hash=excluded.payload_hash""",
        (media_uuid, *original),
    )


def original_for(db, media_uuid: str) -> Original | None:
    row = db.execute_query(
        "SELECT filename, content_type, size_bytes, payload_hash FROM media_original_files WHERE media_uuid=?",
        (media_uuid,),
    ).fetchone()
    return Original(*row) if row else None


@contextmanager
def open_original(db, original: Original) -> Iterator[BinaryIO]:
    """Open the owned bytes and verify them before handing them to a reader or transport."""
    conn = db.get_connection()
    row = _stored_row(conn, original.payload_hash)
    if row is None or row[1] != original.size_bytes:
        raise ValueError("Media original integrity failure")
    if row[2]:
        with TemporaryFile() as staged:
            _copy_stored(conn, row, original.size_bytes, original.payload_hash, staged)
            staged.seek(0)
            yield staged
        return
    with conn.blobopen(
        "media_original_blobs", "bytes", row[0], readonly=True
    ) as source:
        if _digest_copy(source) != (original.size_bytes, original.payload_hash):
            raise ValueError("Media original integrity failure")
        source.seek(0)
        yield source


def persist_selected_file(db, path: Path | str, record: dict):
    """Acquire only the explicit import argument. Stored URLs and extracted metadata have no file authority."""
    selected = validate_path_simple(path, reject_shell_metacharacters=False)
    with selected.open("rb") as source, TemporaryFile() as staged:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Media original requires a regular file")
        size, digest = _digest_copy(source, staged)
        after = os.fstat(source.fileno())
        if (before.st_size, before.st_mtime_ns) != (
            size,
            after.st_mtime_ns,
        ) or after.st_size != size:
            raise ValueError("Selected media original changed during import")
        original = Original(
            selected.name,
            mimetypes.guess_type(selected.name)[0] or "application/octet-stream",
            size,
            digest,
        )
        with db.transaction(immediate=True) as conn:
            result = db._add_media_with_keywords_impl(**record, independent_file=True)
            media_uuid = result[1]
            if media_uuid is None:
                # Re-importing the same legacy row is explicit acquisition; preserve ordinary duplicate-skip semantics.
                prior = conn.execute(
                    """SELECT uuid FROM Media WHERE url=? AND deleted=0 AND is_trash=0
                       AND NOT EXISTS (SELECT 1 FROM media_original_files f WHERE f.media_uuid=Media.uuid)""",
                    (record["url"],),
                ).fetchone()
                media_uuid = prior[0] if prior else None
            if media_uuid is not None:
                store_blob(conn, staged, size, digest)
                link_original(conn, media_uuid, original)
            return result


def catalog_identity(cursor, url, content_hash, independent_file):
    """Preserve legacy anonymous canonicalization and separately chosen file identities."""
    select = """SELECT id,uuid,version,url,content_hash,title,type,author,transcription_model,
                       transcription_provenance_json,is_trash FROM Media WHERE deleted=0 AND """
    row = cursor.execute(select + "url=? LIMIT 1", (url,)).fetchone()
    if row is None:
        row = cursor.execute(
            select + "content_hash=? LIMIT 1", (content_hash,)
        ).fetchone()
    if not independent_file:
        return row, content_hash
    if row and row["url"] != url:
        if (
            str(row["url"]).startswith("local://")
            and not cursor.execute(
                "SELECT 1 FROM media_original_files WHERE media_uuid=?", (row["uuid"],)
            ).fetchone()
        ):
            return row, content_hash
        row = None
    # The legacy unique index also covers soft-deleted rows and empty transcripts.
    used = cursor.execute(
        "SELECT uuid FROM Media WHERE content_hash=?", (content_hash,)
    ).fetchone()
    if used and (row is None or used[0] != row["uuid"]):
        content_hash = hashlib.sha256((url + "\0" + content_hash).encode()).hexdigest()
    return row, content_hash
