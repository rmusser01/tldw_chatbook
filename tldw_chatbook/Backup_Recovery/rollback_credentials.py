"""Finite credential-aware candidates for an authenticated local reverse operation."""

import json
import stat
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from uuid import uuid4

from tldw_chatbook.Utils.platform_files import os

from . import credentials
from .archive_models import SealedArchive
from .journal import (
    _absent,
    _evidence_digest,
    _matches,
    _RollbackCredentialPlan,
    _states,
    observe_artifact,
)
from .limits import ArchiveLimits
from .native_files import create_private_directory


def latest_plan(records):
    return next(
        (
            row
            for row in reversed(records)
            if row.event == "rollback_credentials_planned"
        ),
        None,
    )


def current_phase(records):
    plan = latest_plan(records)
    return records[records.index(plan) + 1 :] if plan is not None else records


def _applied_scopes(records):
    """Applied ownership survives amendments only for the exact record/purpose."""
    return {
        (row.evidence["record_id"], row.evidence["purpose"])
        for row in records
        if row.event == "rollback_credential_applied"
    }


@dataclass(frozen=True)
class RollbackMaterial:
    archive: SealedArchive
    root: Path
    session: object
    prepared: object
    config_scopes: tuple[tuple[Path, Path], ...] = ()

    def records(self):
        from .publication import _finalization_session

        _finalization_session(
            self.session,
            self.prepared.publication,
            self.prepared,
            config_scopes=dict(self.config_scopes),
        )
        limits = ArchiveLimits()
        with self.session._capture_bound_sources(
            (), self.root, limits, limits.expanded_bytes
        ):
            return credentials._material(self.root)

    def check(self, plan_record=None):
        scopes = plan_record.evidence["scopes"] if plan_record else {}
        checked = {}
        for record in self.records():
            if record["status"] != "captured" or record["kind"] == "encrypted_config":
                continue
            if record["id"] in scopes:
                checked[record["id"]] = credentials.verify_rollback_credential(
                    record, scopes[record["id"]]
                )
            else:
                try:
                    value = credentials._read_scope(
                        record, credentials._credential_store()
                    )
                except Exception:  # noqa: BLE001 - backend errors may contain secret values
                    raise ValueError("rollback_credential_scope_changed") from None
                if value != record["value"]:
                    raise ValueError("rollback_credential_scope_changed")
                checked[record["id"]] = credentials._fingerprint(value)
        return _evidence_digest(checked)


def _original_location(item):
    for path in (item.retained, item.target):
        if path and _matches(item.previous_metadata, path, metadata=True):
            return Path(path)
    raise ValueError("rollback_originals_unverified")


def _copy_original(source, destination, cancel):
    """Copy an already proven finite raw artifact; do not migrate its stores."""
    from .publication import _installed_metadata
    from .staging import _copy

    before = os.stat(source, follow_symlinks=False)
    if stat.S_ISDIR(before.st_mode):
        create_private_directory(destination)
        for name in sorted(os.listdir(source)):
            _copy_original(source / name, destination / name, cancel)
    elif stat.S_ISREG(before.st_mode) and before.st_nlink == 1:
        _copy(source, destination, cancel)
    else:
        raise ValueError("rollback_originals_unverified")
    info = os.stat(destination, follow_symlinks=False)
    _installed_metadata(
        destination,
        (info.st_dev, info.st_ino),
        {"mode": stat.S_IMODE(before.st_mode), "mtime_ns": before.st_mtime_ns},
    )


def _verify_caldav_archive_identity(
    archive_db: Path, leaf: Path, secret_ref: str
) -> None:
    """Confirm active account identity fields for secret_ref match the sealed archive."""
    from tldw_chatbook.DB.private_sqlite import open_recovery_validation

    query = (
        "SELECT id, provider, server_url, username, secret_ref "
        "FROM external_calendar_accounts "
        "WHERE secret_ref = ? AND deleted_at IS NULL AND revoked_at IS NULL "
        "ORDER BY id"
    )
    try:
        with open_recovery_validation(
            "calendar.local", archive_db, writable=False
        ) as archive_conn:
            archive_rows = archive_conn.execute(query, (secret_ref,)).fetchall()
        with open_recovery_validation(
            "calendar.local", leaf, writable=False
        ) as leaf_conn:
            leaf_rows = leaf_conn.execute(query, (secret_ref,)).fetchall()
    except Exception:  # noqa: BLE001 - DB errors fail closed without leaking content
        raise ValueError("rollback_credential_scope_changed") from None
    if not archive_rows or leaf_rows != archive_rows:
        raise ValueError("rollback_credential_scope_changed")


def _has_replayable_wal(target: Path, artifacts) -> bool:
    """Whether SQLite could replay a WAL over the original put back at target.

    SQLite replays any valid WAL it finds beside a database, even one written
    for another file or already checkpointed, so only an empty WAL is harmless.

    Args:
        target: The live path of the original database.
        artifacts: The prepared artifacts. A file replacement retains the WAL
            as its own artifact, under a name unrelated to the database's.

    Returns:
        True when a non-empty WAL is retained for ``target`` or lies beside it.
    """
    live = Path(str(target) + "-wal")
    try:
        size = os.stat(live, follow_symlinks=False).st_size
    except FileNotFoundError:
        size = 0
    return size > 0 or any(
        Path(item.target) == live and item.previous is not None and item.previous.size
        for item in artifacts
    )


def _reference_mapping(material, prepared, plan, records):
    from .archive_reader import verify_sealed

    document = verify_sealed(material.archive)
    originals = {item.logical_id: item for item in plan.target.items}
    references = []
    for record in records:
        expected_owner = (
            "calendar.local" if record["kind"] == "caldav" else "mcp.targets"
        )
        matches = [
            row
            for row in document.files
            if row.payload == record["file"]
            and row.owner_id == expected_owner
            and row.logical_id in originals
        ]
        paths = {originals[row.logical_id].path for row in matches}
        if len(paths) != 1:
            raise ValueError("rollback_credential_mapping_invalid")
        payload = matches[0]
        original = originals[payload.logical_id]
        candidates = [
            item
            for item in prepared.artifacts
            if item.previous is not None
            and (
                Path(item.target) == original.path
                or item.previous.kind == "directory"
                and Path(item.target) in original.path.parents
            )
        ]
        if (
            original.owner != expected_owner
            or len(candidates) != 1
            or original.logical_id in plan.safety_scope
        ):
            raise ValueError("rollback_credential_mapping_invalid")
        item = candidates[0]
        source = _original_location(item)
        leaf = (
            source
            if item.previous.kind == "file"
            else source / original.path.relative_to(item.target)
        )
        if expected_owner == "mcp.targets":
            from .archive_reader import _hash

            if _hash(leaf, Event()) != payload.sha256:
                raise ValueError("rollback_credential_original_changed")
        elif expected_owner == "calendar.local":
            # Raw file SHA-256 comparison is skipped for SQLite calendar.local
            # because live SQLite bytes can legitimately differ after a WAL
            # checkpoint or backup copy. Verify that the active account row's
            # identity fields match the sealed archive copy instead. That read,
            # and the remapped copy made from this file, ignore the WAL, which
            # SQLite would then replay over the remapped rows (TASK-48342).
            if _has_replayable_wal(original.path, prepared.artifacts):
                raise ValueError("credential_sidecar_unprocessed")
            _verify_caldav_archive_identity(
                Path(material.root) / payload.payload, leaf, record["username"]
            )
        references.append(
            {
                "record_id": record["id"],
                "logical_id": original.logical_id,
                "target": str(original.path),
                "artifact_id": item.logical_id,
                "owner": original.owner,
            }
        )
    return references


def prepare_credentials(material, journal, parent, prepared, plan, cancel):
    """Persist a candidate/credential amendment before any reverse value or file effect."""
    from .owner_registry import install_adapters
    from .publication import _installed_metadata
    from .space import require_capacity

    rows = journal._records(parent)
    prior = latest_plan(rows)
    values = material.records()
    scopes = dict(prior.evidence["scopes"]) if prior else {}
    if prior:
        selected = [record for record in values if record["id"] in scopes]
        if (
            credentials._fingerprint(values) != prior.evidence["material_digest"]
            or _reference_mapping(material, prepared, plan, selected)
            != prior.evidence["references"]
        ):
            raise ValueError("rollback_credential_material_changed")
        items = {item.logical_id: item for item in prepared.artifacts}
        for artifact in alternate_artifacts(prior).values():
            if not any(
                _matches(artifact.metadata, path, metadata=True)
                for path in (artifact.candidate.path, items[artifact.logical_id].target)
            ):
                raise ValueError("rollback_originals_unverified")
    changed = False
    historically_applied = _applied_scopes(rows)
    for record in values:
        if record["status"] != "captured" or record["kind"] == "encrypted_config":
            continue
        if record["id"] in scopes:
            # An amendment cannot turn a previously applied scope into a new one.
            if (record["id"], scopes[record["id"]]["purpose"]) in historically_applied:
                credentials.verify_rollback_credential(record, scopes[record["id"]])
            continue
        try:
            matches = (
                credentials._read_scope(record, credentials._credential_store())
                == record["value"]
            )
        except Exception:  # noqa: BLE001 - unavailable old scope needs no shared mutation
            matches = False
        if not matches:
            scopes[record["id"]] = credentials.plan_rollback_credential(record)
            changed = True
    if not scopes:
        return prior
    selected = [record for record in values if record["id"] in scopes]
    references = (
        _reference_mapping(material, prepared, plan, selected)
        if changed
        else prior.evidence["references"]
    )
    artifact_ids = {row["artifact_id"] for row in references}
    # Everything below, and apply_credentials after it, leaves durable traces.
    # Refuse a rollback that cannot complete before that.
    _verify_reversible(
        prepared, rows, artifact_ids, {} if changed else alternate_artifacts(prior)
    )
    if not changed:
        return prior
    artifacts = []
    owners = {owner.owner_id: owner for owner in install_adapters()}
    for item in prepared.artifacts:
        if item.logical_id not in artifact_ids:
            continue
        source = _original_location(item)
        container = Path(item.retained).parent / ("credential-candidate-" + uuid4().hex)
        require_capacity({container.parent: item.previous.size * 2})
        create_private_directory(container)
        candidate = container / "artifact"
        _copy_original(source, candidate, cancel)
        copied = observe_artifact(candidate, metadata=True)
        if not _matches(item.previous_metadata, str(source), metadata=True) or (
            copied["size"],
            copied["sha256"],
        ) != (item.previous_metadata.size, item.previous_metadata.sha256):
            raise ValueError("rollback_credential_original_changed")
        for reference in references:
            if reference["artifact_id"] != item.logical_id:
                continue
            record = next(
                row for row in selected if row["id"] == reference["record_id"]
            )
            leaf = (
                candidate
                if item.previous.kind == "file"
                else candidate / Path(reference["target"]).relative_to(item.target)
            )
            before = os.stat(leaf, follow_symlinks=False)
            _installed_metadata(
                leaf,
                (before.st_dev, before.st_ino),
                {"mode": 0o600, "mtime_ns": before.st_mtime_ns},
            )
            with material.session._capture_bound_sources(
                (), container, ArchiveLimits(), ArchiveLimits().expanded_bytes
            ):
                if record["kind"] == "caldav":
                    # _rewrite_caldav_db_refs already runs validate_candidate() on
                    # the temp copy before replacing leaf; calling owner.validate()
                    # here would materialize WAL sidecars next to the candidate.
                    credentials._rewrite_caldav_db_refs(
                        container, leaf, record, scopes[record["id"]]["purpose"]
                    )
                else:
                    expected = json.loads(credentials._read(leaf))
                    matches = [
                        row
                        for row in credentials._targets(expected)
                        if row["server_id"] == record["server_id"]
                    ]
                    if not matches or any(
                        row.get("auth_reference") != "keyring:" + record["purpose"]
                        for row in matches
                    ):
                        raise ValueError("rollback_credential_reference_changed")
                    for row in matches:
                        row["auth_reference"] = (
                            "keyring:" + scopes[record["id"]]["purpose"]
                        )
                    credentials._remap_server_reference(
                        leaf, record, scopes[record["id"]]["purpose"]
                    )
                    if json.loads(credentials._read(leaf)) != expected:
                        raise ValueError("rollback_credential_reference_changed")
                    issues = owners[reference["owner"]].validate(leaf)
                    if issues:
                        raise ValueError(issues[0])
            current = os.stat(leaf, follow_symlinks=False)
            _installed_metadata(
                leaf,
                (current.st_dev, current.st_ino),
                {"mode": stat.S_IMODE(before.st_mode), "mtime_ns": before.st_mtime_ns},
            )
        # Rewrites change containing directory timestamps; reset only the copied
        # declared artifact's supported metadata from the unchanged original tree.
        _restore_copy_directory_metadata(source, candidate)
        if not _matches(item.previous_metadata, str(source), metadata=True):
            raise ValueError("rollback_credential_original_changed")
        artifacts.append(
            {
                "logical_id": item.logical_id,
                "candidate": observe_artifact(candidate),
                "metadata": observe_artifact(candidate, metadata=True),
            }
        )
    rollback = next(row for row in rows if row.event == "rollback_verified")
    proof = {
        "rollback_digest": _evidence_digest(rollback.evidence),
        "previous_digest": _evidence_digest(rows[-1].evidence),
        "material_digest": credentials._fingerprint(values),
        "scopes": scopes,
        "references": references,
        "artifacts": artifacts,
    }
    # Before any keyring write, so a crash cannot leave an entry that no row names.
    # It does not select the rollback: the write may keep failing (ADR-435).
    journal._append(parent, "rollback_credentials_planned", proof)
    journal._flush_records(parent)
    return journal._records(parent)[-1]


def _restore_copy_directory_metadata(source, target):
    from .publication import _installed_metadata

    if not stat.S_ISDIR(os.stat(source, follow_symlinks=False).st_mode):
        return
    for name in sorted(os.listdir(source)):
        if stat.S_ISDIR(os.stat(source / name, follow_symlinks=False).st_mode):
            _restore_copy_directory_metadata(source / name, target / name)
    info, current = (
        os.stat(source, follow_symlinks=False),
        os.stat(target, follow_symlinks=False),
    )
    _installed_metadata(
        target,
        (current.st_dev, current.st_ino),
        {"mode": stat.S_IMODE(info.st_mode), "mtime_ns": info.st_mtime_ns},
    )


def apply_credentials(material, journal, parent, plan_record):
    if plan_record is None:
        material.check()
        return
    values = material.records()
    plan = plan_record.evidence
    if credentials._fingerprint(values) != plan["material_digest"]:
        raise ValueError("rollback_credential_material_changed")
    records = journal._records(parent)
    historically_applied = _applied_scopes(records)
    rows = current_phase(records)
    applied = {
        row.evidence["record_id"]
        for row in rows
        if row.event == "rollback_credential_applied"
    }
    for record in values:
        key = record["id"]
        if key not in plan["scopes"]:
            continue
        result = credentials.verify_rollback_credential(
            record,
            plan["scopes"][key],
            apply=(key, plan["scopes"][key]["purpose"]) not in historically_applied,
        )
        if key not in applied:
            journal._append(
                parent,
                "rollback_credential_applied",
                {"plan_digest": _evidence_digest(plan), "record_id": key, **result},
            )
            journal._flush_records(parent)
    material.check(plan_record)


def alternate_artifacts(plan_record):
    return (
        {
            row.logical_id: row
            for row in _RollbackCredentialPlan.model_validate(
                plan_record.evidence
            ).artifacts
        }
        if plan_record
        else {}
    )


def _move(journal, parent, prepared, item, step, source, destination):
    from .journal import _MoveIntent
    from .publication import (
        _complete_move,
        _move_position,
        _move_topology,
        _refuse_stray_sqlite_logs,
        _reverse_native_move,
    )
    from .space import require_capacity

    require_capacity({source.parent: 0, destination.parent: 0})
    proof = {
        "logical_id": item.logical_id,
        "step": step,
        "source": observe_artifact(source),
        "destination": str(destination),
        "parents": _move_topology(source, destination),
    }
    intent = _MoveIntent.model_validate(proof)
    if _move_position(intent) != "before":
        raise ValueError("move_state_uncertain")
    if step in {"credential_publish", "credential_retire"}:
        _refuse_stray_sqlite_logs(
            prepared,
            logical_id=item.logical_id,
            retiring=step == "credential_retire",
        )
    journal._append(parent, "move_intended", proof)
    journal._flush_records(parent)
    _reverse_native_move(intent)
    _complete_move(journal, parent, prepared, intent, moved=True)


def _clearing_move(item, records):
    """Name the move that clears the live target for a remapped original.

    Read-only, so it can also run before anything is journalled or written.

    Args:
        item: The prepared artifact whose original is remapped.
        records: The journal rows, with every credential plan so far.

    Returns:
        The step and its destination, or None when the target is already absent.

    Raises:
        ValueError: The target or the kept original is in no provable state.
    """
    older = next(
        (
            entry
            for row in records
            if row.event == "rollback_credentials_planned"
            for entry in _RollbackCredentialPlan.model_validate(row.evidence).artifacts
            if entry.logical_id == item.logical_id
            and _matches(entry.metadata, item.target, metadata=True)
        ),
        None,
    )
    if older:
        move = "credential_unpublish", Path(older.candidate.path)
    elif item.candidate and _matches(item.candidate, item.target):
        move = "unpublish", Path(item.candidate.path)
    elif _matches(item.previous_metadata, item.target, metadata=True):
        move = "credential_retire", Path(item.retained)
    elif not _absent(item.target):
        raise ValueError("rollback_originals_unverified")
    else:
        move = None
    if move and not _absent(str(move[1])):
        raise ValueError("rollback_originals_unverified")
    if (move is None or move[0] != "credential_retire") and not _matches(
        item.previous_metadata, item.retained, metadata=True
    ):
        raise ValueError("rollback_originals_unverified")
    return move


def _verify_reversible(prepared, records, remapped, current):
    """Refuse a rollback that cannot finish while it has still written nothing."""
    from .publication import _refuse_stray_sqlite_logs

    for item in prepared.artifacts:
        key = item.logical_id
        if key in remapped:
            # restore_alternate moves nothing once the current copy is in place,
            # and _reference_mapping has already proved the kept original then.
            if key not in current or not _matches(
                current[key].metadata, item.target, metadata=True
            ):
                move = _clearing_move(item, records)
                if move and move[0] == "credential_retire":
                    _refuse_stray_sqlite_logs(prepared, logical_id=key, retiring=True)
        elif _states(prepared, logical_id=key)[key] == "uncertain":
            raise ValueError("rollback_originals_unverified")


def restore_alternate(journal, parent, prepared, item, alternate):
    """Publish the exact local remapped original, retaining its immutable raw source."""
    from .publication import _begin_move, _complete_move, _reverse_native_move

    _original_location(item)
    if not any(
        _matches(alternate.metadata, path, metadata=True)
        for path in (alternate.candidate.path, item.target)
    ):
        raise ValueError("rollback_originals_unverified")
    if _matches(alternate.metadata, item.target, metadata=True):
        if not _matches(item.previous_metadata, item.retained, metadata=True):
            raise ValueError("rollback_originals_unverified")
        return
    move = _clearing_move(item, journal._records(parent))
    if move and move[0] == "unpublish":
        intent = _begin_move(journal, parent, item, "unpublish")
        _reverse_native_move(intent)
        _complete_move(journal, parent, prepared, intent, moved=True)
    elif move:
        _move(journal, parent, prepared, item, move[0], Path(item.target), move[1])
    if not _matches(
        item.previous_metadata, item.retained, metadata=True
    ) or not _matches(alternate.metadata, alternate.candidate.path, metadata=True):
        raise ValueError("rollback_originals_unverified")
    _move(
        journal,
        parent,
        prepared,
        item,
        "credential_publish",
        Path(alternate.candidate.path),
        Path(item.target),
    )


def originals_proof(prepared, plan_record):
    alternatives = alternate_artifacts(plan_record)
    result = []
    for item in prepared.artifacts:
        if item.previous is None:
            continue
        alternative = alternatives.get(item.logical_id)
        expected = alternative.metadata if alternative else item.previous_metadata
        if not _matches(expected, item.target, metadata=True):
            raise ValueError("rollback_originals_unverified")
        if alternative and not _matches(
            item.previous_metadata, item.retained, metadata=True
        ):
            raise ValueError("rollback_originals_unverified")
        result.append(observe_artifact(Path(item.target), metadata=True))
    return result
