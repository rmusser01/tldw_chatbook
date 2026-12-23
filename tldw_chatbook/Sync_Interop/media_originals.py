"""Exchange managed Library originals using the native Media journal and verified M2 transfers."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import stat
from tempfile import TemporaryFile
from uuid import UUID, uuid5

import portalocker

from tldw_chatbook.DB.media_originals import (
    Original,
    link_original,
    copy_verified_original,
    store_blob,
)
from tldw_chatbook.tldw_api.exceptions import APIResponseError
from .media_original_contract import attachment_identity, validate_head, validate_record
from .native_review import Decision, NativeReview
from .product_blobs import download_blob, upload_blob

FEATURE = "media_managed_originals_v1"


def _scope(body, dataset, device):
    if (
        not isinstance(body, dict)
        or body.get("dataset_id") != dataset
        or body.get("device_id") != device
        or body.get("feature") != FEATURE
    ):
        raise ValueError("Library original response identity mismatch")


async def probe_media_originals(
    client, *, dataset_id: str, device_id: str, enabling: bool = False
) -> bool:
    """Negotiate ownership without sending content. Only the explicit enable operation records consent."""
    ids = dict(dataset_id=dataset_id, device_id=device_id)
    if enabling:
        body = await client.enable_sync_media_originals(ids)
    else:
        body = await client.get_sync_media_readiness(ids)
    _scope(body, dataset_id, device_id)
    return body.get("selected") is True


@contextmanager
def _write(db, check):
    from .sync_state_repository import automatic_profile_worker

    with automatic_profile_worker(), db.transaction(immediate=True) as conn:
        check()
        yield conn
        check()


def _bind(db, scope: str, check) -> int:
    with _write(db, check) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO media_original_home(singleton, scope) VALUES(1,?)",
            (scope,),
        )
        row = conn.execute(
            "SELECT scope,cursor FROM media_original_home WHERE singleton=1"
        ).fetchone()
        if row["scope"] != scope:
            raise ValueError("Library Media belongs to another enrollment")
        return row["cursor"]


def _assert_bound(conn, scope):
    row = conn.execute(
        "SELECT scope FROM media_original_home WHERE singleton=1"
    ).fetchone()
    if row is None or row[0] != scope:
        raise ValueError("Library Media enrollment changed")


def _changes(db, after, limit=50):
    return db.execute_query(
        """SELECT c.*,r.local_seq,r.remote_head FROM media_original_changes c
        LEFT JOIN media_original_receipts r USING(media_uuid)
        WHERE c.seq>? AND c.seq>COALESCE(r.local_seq,0)
        AND NOT EXISTS (SELECT 1 FROM media_original_changes newer WHERE newer.media_uuid=c.media_uuid AND newer.seq>c.seq)
        ORDER BY c.seq LIMIT ?""",
        (after, limit),
    ).fetchall()


def _record(row):
    uid = row["media_uuid"]
    if row["state"] == "purged":
        return validate_record({"media_uuid": uid, "state": "purged"})
    original = {
        key: row[key]
        for key in ("filename", "content_type", "size_bytes", "payload_hash")
    }
    original["attachment_id"] = attachment_identity(
        uid, original["payload_hash"], original["content_type"]
    )
    return validate_record(
        {
            key: row[key]
            for key in ("media_uuid", "title", "media_type", "author", "state")
        }
        | {"original": original}
    )


def _original(record):
    return Original(*(record["original"][k] for k in Original._fields))


def _receipt(conn, uid, seq, head):
    conn.execute(
        """INSERT INTO media_original_receipts VALUES(?,?,?)
        ON CONFLICT(media_uuid) DO UPDATE SET local_seq=excluded.local_seq,remote_head=excluded.remote_head""",
        (uid, seq, head),
    )


def _latest_seq(conn, uid):
    return conn.execute(
        "SELECT COALESCE(MAX(seq),0) FROM media_original_changes WHERE media_uuid=?",
        (uid,),
    ).fetchone()[0]


def _admit(conn, scope, entry):
    _assert_bound(conn, scope)
    uid = entry["record"]["media_uuid"]
    receipt = conn.execute(
        "SELECT * FROM media_original_receipts WHERE media_uuid=?", (uid,)
    ).fetchone()
    if receipt and receipt["remote_head"] == entry["head"]:
        return "done"
    if (
        entry["record"]["state"] != "purged"
        and conn.execute(
            "SELECT 1 FROM media_original_changes WHERE media_uuid=? AND state='purged' LIMIT 1",
            (uid,),
        ).fetchone()
    ):
        return "held"
    exists = conn.execute("SELECT id FROM Media WHERE uuid=?", (uid,)).fetchone()
    if (receipt is None and (exists or _latest_seq(conn, uid))) or (
        receipt and receipt["local_seq"] != _latest_seq(conn, uid)
    ):
        return "held"
    return "ready"


def _install(db, scope, entry, source, check, decision=None):
    record = entry["record"]
    uid, state = record["media_uuid"], record["state"]
    with _write(db, check) as conn:
        admission = _admit(conn, scope, entry)
        if decision is not None:
            if decision[1] != "home":
                raise ValueError("Invalid Media decision")
            review_edit(conn, scope, entry, decision)
        elif admission != "ready":
            return admission
        row = conn.execute("SELECT * FROM Media WHERE uuid=?", (uid,)).fetchone()
        now = db._get_current_utc_timestamp_str()
        if state == "purged":
            if row is not None and not row["deleted"]:
                db.soft_delete_media(row["id"])
            if not conn.execute(
                "SELECT 1 FROM media_original_changes WHERE media_uuid=? AND state='purged' LIMIT 1",
                (uid,),
            ).fetchone():
                conn.execute(
                    "INSERT INTO media_original_changes(media_uuid,state) VALUES(?, 'purged')",
                    (uid,),
                )
        else:
            if row is not None and row["deleted"]:
                return "held"
            original = _original(record)
            store_blob(conn, source, original.size_bytes, original.payload_hash)
            if row is None:
                # The local schema requires a unique extracted-content key. A freshly restored
                # raw file has no extracted text until processing, and owns its own catalog ID.
                content_key = hashlib.sha256(
                    ("managed-original/" + uid).encode()
                ).hexdigest()
                cursor = conn.execute(
                    """INSERT INTO Media(uuid,url,title,type,author,content,content_hash,
                    ingestion_date,last_modified,client_id,is_trash,trash_date)
                    VALUES(?,?,?,?,?,'',?,?,?,?,?,?)""",
                    (
                        uid,
                        "local://managed-original/" + uid,
                        record["title"],
                        record["media_type"],
                        record["author"],
                        content_key,
                        now,
                        now,
                        db.client_id,
                        state == "trash",
                        now if state == "trash" else None,
                    ),
                )
                db._update_fts_media(conn, cursor.lastrowid, record["title"], "")
            else:
                conn.execute(
                    """UPDATE Media SET title=?,type=?,author=?,is_trash=?,trash_date=?,last_modified=?,
                    version=version+1 WHERE id=?""",
                    (
                        record["title"],
                        record["media_type"],
                        record["author"],
                        state == "trash",
                        now if state == "trash" else None,
                        now,
                        row["id"],
                    ),
                )
                if row["title"] != record["title"]:
                    db._update_fts_media(
                        conn,
                        row["id"],
                        record["title"],
                        row["content"],
                        old_title=row["title"],
                        old_content=row["content"],
                    )
            link_original(conn, uid, original)
        _receipt(conn, uid, _latest_seq(conn, uid), entry["head"])
        return "applied"


@contextmanager
def _stage(db, scope, record):
    if db.is_memory_db:
        with TemporaryFile() as handle:
            yield handle
        return
    from tldw_chatbook.Utils.private_paths import secure_private_directory

    root = Path(str(db.db_path) + ".original-downloads")
    secure_private_directory(root, create=True, application_owned=True)
    key = hashlib.sha256(
        (
            scope
            + "\x00"
            + record["media_uuid"]
            + "\x00"
            + record["original"]["payload_hash"]
        ).encode()
    ).hexdigest()
    path = root / key
    fd = os.open(
        path,
        os.O_RDWR
        | os.O_CREAT
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0),
        0o600,
    )
    with os.fdopen(fd, "r+b") as handle:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise ValueError("Invalid Library file staging area")
        portalocker.lock(handle, portalocker.LOCK_EX | portalocker.LOCK_NB)
        try:
            yield handle
        finally:
            portalocker.unlock(handle)
    # An exceptional exit keeps the verified prefix for the next run.
    path.unlink(missing_ok=True)


async def _send(client, db, scope, ids, row, check, chunk_size):
    record = _record(row)
    uid = record["media_uuid"]
    upload = None
    if "original" in record:
        original = _original(record)
        # Copy the immutable SQLite blob in its owning worker. The transfer can
        # then seek freely without retaining a product read transaction across HTTP.
        from ..Backup_Recovery.participants import run_finite_local_worker

        with TemporaryFile() as source:
            await asyncio.to_thread(
                run_finite_local_worker, copy_verified_original, db, original, source
            )
            upload = await upload_blob(
                client,
                **ids,
                domain="media.item",
                object_id=uid,
                attachment_id=record["original"]["attachment_id"],
                content_type=original.content_type,
                size_bytes=original.size_bytes,
                payload_hash=original.payload_hash,
                source=source,
                check=check,
                chunk_size=chunk_size,
            )
    check()
    mutation = str(uuid5(UUID(uid), f"{scope}/{ids['device_id']}/{row['seq']}"))
    answer = await client.put_sync_media_original(
        uid,
        {
            **ids,
            "mutation_id": mutation,
            "expected_head": row["remote_head"],
            "record": record,
            "upload_id": upload,
        },
    )
    check()
    validate_head(answer)
    if answer["record"] != record:
        raise ValueError("The native Library receipt does not match the sent original")
    from ..Backup_Recovery.participants import run_finite_local_worker

    await asyncio.to_thread(
        run_finite_local_worker, _acknowledge, db, scope, row, answer, check
    )


def _acknowledge(db, scope, row, answer, check):
    uid = row["media_uuid"]
    with _write(db, check) as conn:
        _assert_bound(conn, scope)
        previous = conn.execute(
            "SELECT remote_head FROM media_original_receipts WHERE media_uuid=?", (uid,)
        ).fetchone()
        if previous is not None and previous[0] == answer["head"]:
            return
        if (previous[0] if previous else None) != row["remote_head"]:
            raise ValueError("The local Library receipt changed")
        _receipt(conn, uid, row["seq"], answer["head"])


def _admission(db, scope, entry):
    with db.transaction() as conn:
        return _admit(conn, scope, entry)


async def _capture(client, ids, entry, check):
    record = entry["record"]
    captured = await client.capture_sync_media_original(
        {**ids, "media_uuid": record["media_uuid"], "head": entry["head"]},
    )
    check()
    if captured != entry:
        raise ValueError("Native Library capture changed")


async def _receive(client, db, scope, ids, entry, check, chunk_size, decision=None):
    from ..Backup_Recovery.participants import run_finite_local_worker

    record = entry["record"]
    result = await asyncio.to_thread(
        run_finite_local_worker, _admission, db, scope, entry
    )
    if result != "ready" and decision is None:
        return result
    if record["state"] == "purged":
        return await asyncio.to_thread(
            run_finite_local_worker, _install, db, scope, entry, None, check, decision
        )
    await _capture(client, ids, entry, check)
    original = record["original"]
    with _stage(db, scope, record) as destination:
        await download_blob(
            client,
            dataset_id=ids["dataset_id"],
            destination=destination,
            check=check,
            chunk_size=chunk_size,
            **{
                k: original[k]
                for k in ("attachment_id", "content_type", "size_bytes", "payload_hash")
            },
        )
        check()
        return await asyncio.to_thread(
            run_finite_local_worker,
            _install,
            db,
            scope,
            entry,
            destination,
            check,
            decision,
        )


async def _chunk_limit(client, ids, check):
    check()
    readiness = await client.get_sync_media_readiness(ids)
    _scope(readiness, ids["dataset_id"], ids["device_id"])
    chunk_size = readiness.get("max_chunk_bytes")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Library original transfer limit is unavailable")
    chunk_size = min(1024 * 1024, chunk_size)
    if readiness.get("selected") is not True:
        raise ValueError("Library originals are not enrolled")
    check()
    return chunk_size


async def _inventory_page(client, ids, cursor, check):
    check()
    page = await client.list_sync_media_originals(ids, after=cursor, limit=50)
    check()
    _scope(page, ids["dataset_id"], ids["device_id"])
    next_cursor, more, items, frontier = (
        page.get(k) for k in ("next_cursor", "has_more", "items", "frontier")
    )
    if (
        type(next_cursor) is not int
        or type(frontier) is not int
        or not cursor <= next_cursor <= frontier
        or type(more) is not bool
        or more != (next_cursor < frontier)
        or (more and next_cursor == cursor)
        or not isinstance(items, list)
        or len(items) > 50
        or type(page.get("incomplete")) is not int
        or page["incomplete"] < 0
    ):
        raise ValueError("Invalid Library original inventory")
    previous = cursor
    missing = page.get("incomplete_ids")
    if (
        not isinstance(missing, list)
        or len(missing) != page["incomplete"]
        or len(missing) + len(items) > 50
        or any(not isinstance(uid, str) or str(UUID(uid)) != uid for uid in missing)
    ):
        raise ValueError("Invalid incomplete Library original inventory")
    for item in items:
        validate_head(item)
        if not previous < item["seq"] <= next_cursor:
            raise ValueError("Invalid Library original cursor")
        previous = item["seq"]
    return next_cursor, more, items, missing


def review_edit(
    conn, scope: str, entry: dict, decision: Decision | None = None
) -> NativeReview:
    """Match a pending native original to a different enrolled home revision."""
    validate_head(entry)
    uid = entry["record"]["media_uuid"]
    if _admit(conn, scope, entry) != "held":
        raise ValueError("The Media comparison changed")
    row = conn.execute(
        """SELECT c.*, r.remote_head FROM media_original_changes c
           JOIN media_original_receipts r USING(media_uuid)
           WHERE media_uuid=? AND c.seq>r.local_seq ORDER BY c.seq DESC LIMIT 1""",
        (uid,),
    ).fetchone()
    current = conn.execute(
        "SELECT * FROM media_original_snapshot WHERE media_uuid=?", (uid,)
    ).fetchone()
    if (
        not row
        or not current
        or _record(row) != _record(current)
        or entry["record"]["state"] == "purged"
        or conn.execute(
            "SELECT 1 FROM media_original_changes WHERE media_uuid=? AND state='purged'",
            (uid,),
        ).fetchone()
    ):
        raise ValueError("Media identity or lifecycle needs recovery")
    review = NativeReview(
        _record(row),
        entry["record"],
        (scope, uid, row["seq"], row["remote_head"], entry["head"]),
    )
    if decision is not None and review.confirm(decision) == "local":
        # A fresh sequence avoids reusing a mutation ID after a lost response.
        conn.execute(
            """INSERT INTO media_original_changes(media_uuid,title,media_type,author,state,
               filename,content_type,size_bytes,payload_hash)
               SELECT * FROM media_original_snapshot WHERE media_uuid=?""",
            (uid,),
        )
        conn.execute(
            "UPDATE media_original_receipts SET remote_head=? WHERE media_uuid=?",
            (entry["head"], uid),
        )
    return review


def _review_local(db, scope, entry, check, decision):
    with _write(db, check) as conn:
        return review_edit(conn, scope, entry, decision)


async def review_originals(client, db, scope, ids, check, decision=None):
    """Find a competing original without advancing the inventory or sending pending files."""
    from ..Backup_Recovery.participants import run_finite_local_worker

    cursor = await asyncio.to_thread(run_finite_local_worker, _bind, db, scope, check)
    while True:
        cursor, more, items, _ = await _inventory_page(client, ids, cursor, check)
        for entry in items:
            if (
                await asyncio.to_thread(
                    run_finite_local_worker, _admission, db, scope, entry
                )
                != "held"
            ):
                continue
            review = await asyncio.to_thread(
                run_finite_local_worker, _review_local, db, scope, entry, check, None
            )
            if decision is None:
                return review
            choice = review.confirm(decision)
            if choice == "local":
                await _capture(client, ids, entry, check)
                return await asyncio.to_thread(
                    run_finite_local_worker,
                    _review_local,
                    db,
                    scope,
                    entry,
                    check,
                    decision,
                )
            chunk_size = await _chunk_limit(client, ids, check)
            if (
                await _receive(
                    client, db, scope, ids, entry, check, chunk_size, decision
                )
                != "applied"
            ):
                raise ValueError("The Media review changed")
            return review
        if not more:
            return None


async def sync_media_originals(
    client,
    *,
    db,
    scope: str,
    dataset_id: str,
    device_id: str,
    check: Callable[[], None],
) -> dict[str, int]:
    """Run one manual exchange. A failed record keeps its local receipt and applied cursor."""
    from ..Backup_Recovery.participants import run_finite_local_worker

    ids = dict(dataset_id=dataset_id, device_id=device_id)
    chunk_size = await _chunk_limit(client, ids, check)
    cursor = await asyncio.to_thread(run_finite_local_worker, _bind, db, scope, check)
    held = set()
    counts = dict(pushed=0, pulled=0, held=0, incomplete=0)
    position = 0
    while rows := await asyncio.to_thread(
        run_finite_local_worker, _changes, db, position
    ):
        for row in rows:
            check()
            position = row["seq"]
            try:
                await _send(client, db, scope, ids, row, check, chunk_size)
                counts["pushed"] += 1
            except APIResponseError as exc:
                if exc.status_code not in (400, 404, 409, 413, 422, 429, 507):
                    raise
                held.add(row["media_uuid"])
            except ValueError:
                held.add(row["media_uuid"])
    blocked = False
    while True:
        next_cursor, more, items, missing = await _inventory_page(
            client, ids, cursor, check
        )
        for item in items:
            uid = item["record"]["media_uuid"]
            try:
                result = await _receive(client, db, scope, ids, item, check, chunk_size)
            except APIResponseError as exc:
                if exc.status_code not in (400, 404, 409, 413, 422, 429, 507):
                    raise
                result = "held"
            except (ValueError, portalocker.exceptions.LockException):
                result = "held"
            if result == "held":
                held.add(uid)
                blocked = True
            elif result == "applied":
                counts["pulled"] += 1
        await asyncio.to_thread(
            run_finite_local_worker,
            _checkpoint,
            db,
            scope,
            check,
            missing,
            [item["record"]["media_uuid"] for item in items],
            None if blocked else next_cursor,
        )
        if not more:
            break
        cursor = next_cursor
    counts["incomplete"] = await asyncio.to_thread(
        run_finite_local_worker, _incomplete_count, db
    )
    counts["held"] = len(held)
    return counts


def _checkpoint(db, scope, check, missing, present, cursor):
    with _write(db, check) as conn:
        _assert_bound(conn, scope)
        conn.executemany(
            "INSERT OR IGNORE INTO media_original_incomplete VALUES(?)",
            ((uid,) for uid in missing),
        )
        conn.executemany(
            "DELETE FROM media_original_incomplete WHERE media_uuid=?",
            ((uid,) for uid in present),
        )
        if cursor is not None:
            conn.execute(
                "UPDATE media_original_home SET cursor=max(cursor,?) WHERE singleton=1",
                (cursor,),
            )


def _incomplete_count(db):
    return db.execute_query("""SELECT count(*) FROM (
        SELECT m.uuid FROM Media m WHERE NOT m.deleted AND NOT EXISTS
            (SELECT 1 FROM media_original_files f WHERE f.media_uuid=m.uuid)
        UNION SELECT media_uuid FROM media_original_incomplete)""").fetchone()[0]
