"""Preview and copy v1 Library rows without modifying the original collection."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from tldw_chatbook.Sync_Interop.personal_collection_contract import (
    fingerprint,
    validate_record,
)

from .personal_collections import PersonalCollectionChanged, encode


def _observe(hasher, value):
    # JSON escapes newlines inside strings, so observation boundaries are unambiguous.
    hasher.update(encode(value).encode("utf-8"))
    hasher.update(b"\n")


def _plan_parent(library, conn, targets, hasher, parent):
    legacy_id = parent["collection_id"]
    _observe(
        hasher,
        [
            legacy_id,
            parent["name"],
            parent["description"],
            parent["created_at"],
            parent["updated_at"],
            parent["deleted_at"],
        ],
    )
    imported_id = parent["imported_id"]
    native = json.loads(parent["native_json"]) if imported_id else None
    current_members = {m["id"]: m for m in native["members"]} if native else {}
    record = dict(
        v=1,
        name=parent["name"],
        description=parent["description"],
        created_at=parent["created_at"],
        archived=parent["deleted_at"] is not None,
        members=[],
    )
    local_members, visible, links = [], [], {}
    rows = conn.execute(
        "SELECT m.membership_id,m.source_type,m.source_id,m.title,m.created_at, "
        "a.member_id,a.source_fingerprint,a.may_link FROM library_collection_items m "
        "LEFT JOIN personal_collection_import_members a ON a.authority_key=? AND a.legacy_id=m.collection_id "
        "AND a.membership_id=m.membership_id WHERE m.collection_id=? ORDER BY m.created_at,m.membership_id",
        (library.authority, legacy_id),
    )
    for row in rows:
        target = (
            targets.resolve(conn, row["source_type"], row["source_id"])
            if targets
            else None
        )
        source = fingerprint(
            [
                legacy_id,
                row["membership_id"],
                row["source_type"],
                row["source_id"],
                row["title"],
                row["created_at"],
            ]
        )
        _observe(hasher, [source, target])
        member_id = row["member_id"] or str(uuid4())
        member = dict(
            id=member_id,
            source_type=row["source_type"],
            title=row["title"],
            created_at=row["created_at"],
            target=target,
        )
        will_link = bool(
            row["may_link"]
            and target
            and row["source_fingerprint"] == source
            and current_members.get(member_id) == {**member, "target": None}
        )
        if will_link:
            links[member_id] = target
        visible.append(
            dict(
                source_type=member["source_type"],
                title=member["title"],
                target=target,
                will_link=will_link,
            )
        )
        if not imported_id:
            record["members"].append(member)
            local_members.append(
                (row["membership_id"], member_id, source, int(target is None))
            )
    if imported_id:
        status = "imported"
    else:
        try:
            validate_record(record)
        except (ValueError, TypeError):
            status = "unsupported"
        else:
            status = "available"
    view = dict(
        legacy_id=legacy_id,
        name=record["name"],
        description=record["description"],
        archived=record["archived"],
        status=status,
        members=visible,
        linkable=len(links),
        unresolved=sum(member["target"] is None for member in visible),
    )
    if links:
        _observe(hasher, ["link", imported_id, parent["revision"], links])
        native["members"] = [
            {**member, "target": links[member["id"]]}
            if member["id"] in links
            else member
            for member in native["members"]
        ]
        # Adding an identifier can put a previously valid document over the byte ceiling.
        try:
            validate_record(native)
        except ValueError:
            view["linkable"] = 0
            for member in visible:
                member["will_link"] = False
            return view, None, None
        return view, None, (imported_id, parent["revision"], native)
    create = (legacy_id, record, local_members) if status == "available" else None
    return view, create, None


def _snapshot(library, conn, targets, *, confirming):
    hasher = hashlib.sha256()
    if library.db.is_memory_db:
        identity = id(library.db)
    else:
        info = Path(library.db.db_path).stat()
        identity = [info.st_dev, info.st_ino]
    _observe(
        hasher,
        [
            "personal-collections-import-v1",
            library.authority,
            identity,
            targets.scope if targets else None,
        ],
    )
    preview, creates, replacements = [], [], []
    parents = conn.execute(
        "SELECT c.*, i.collection_id AS imported_id, n.revision, n.record_json AS native_json FROM library_collections c "
        "LEFT JOIN personal_collection_imports i ON i.legacy_id=c.collection_id AND i.authority_key=? "
        "LEFT JOIN personal_collection_items n ON n.collection_id=i.collection_id AND n.authority_key=i.authority_key "
        "ORDER BY c.collection_id",
        (library.authority,),
    )
    for parent in parents:
        view, create, replace = _plan_parent(library, conn, targets, hasher, parent)
        preview.append(view)
        if confirming and create:
            creates.append(create)
        if confirming and replace:
            replacements.append(replace)
    return (
        dict(witness="sha256:" + hasher.hexdigest(), collections=preview),
        creates,
        replacements,
    )


def legacy_import(library, witness: str | None = None) -> dict:
    """Recheck legacy fields, member order and scoped target associations under the write lock."""
    confirming = witness is not None
    with (
        library.targets.retain() if library.targets else nullcontext(None) as targets,
        library.transaction(write=confirming) as conn,
    ):
        if confirming:
            receipt = conn.execute(
                "SELECT collections,unsupported FROM personal_collection_import_receipts WHERE authority_key=? AND witness=?",
                (library.authority, witness),
            ).fetchone()
            if receipt:
                return dict(
                    imported=0,
                    already_imported=receipt["collections"],
                    unsupported=receipt["unsupported"],
                    linked=0,
                )
        preview, creates, replacements = _snapshot(
            library, conn, targets, confirming=confirming
        )
        if targets:
            targets.check()
        if not confirming:
            return preview
        if preview["witness"] != witness:
            raise PersonalCollectionChanged(
                "The original collections or their references changed. Review the import again."
            )
        for legacy_id, record, members in creates:
            uid = str(uuid4())
            library._insert(conn, uid, record)
            conn.execute(
                "INSERT INTO personal_collection_imports VALUES (?,?,?,?)",
                (library.authority, legacy_id, uid, witness),
            )
            conn.executemany(
                "INSERT INTO personal_collection_import_members VALUES (?,?,?,?,?,?)",
                ((library.authority, legacy_id, *member) for member in members),
            )
        for uid, revision, record in replacements:
            library._replace(conn, uid, revision, record)
        rows = preview["collections"]
        already = sum(c["status"] == "imported" for c in rows)
        unsupported = sum(c["status"] == "unsupported" for c in rows)
        if creates or replacements:
            conn.execute(
                "INSERT INTO personal_collection_import_receipts VALUES(?,?,?,?)",
                (library.authority, witness, already + len(creates), unsupported),
            )
        if targets:
            targets.check()
        return dict(
            imported=len(creates),
            already_imported=already,
            unsupported=unsupported,
            linked=sum(c["linkable"] for c in rows),
        )
