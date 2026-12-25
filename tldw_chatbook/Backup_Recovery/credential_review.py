"""Tell Review restore which credentials a Replace safety copy cannot keep.

TASK-34100.16.1.3. A Replace restore first writes an encrypted safety copy of
the data it replaces, including the Chatbook-owned keychain values that data
refers to. Before this module, the credential half of that copy ran only after
the replacement's journal existed (``replacement.capture_verify_rollback``), so
an omission the user had not acknowledged stopped the run in
``recovery_required`` and the profile opened only in recovery mode. ADR-126
decision 8 asks for the omissions to be disclosed *before* replacement.

``review_rollback_credentials`` runs the same pass Review-time: it copies the
credential-bearing originals the replacement will retire into a private stage,
through the owners' own capture under a native maintenance session (as Create
backup does), and runs ``credentials.process_credentials(mode="rollback")`` on
the same staged names and metadata the safety copy uses. Its issue codes are
therefore the codes the safety copy will report, and acknowledging them at
Review lets the replacement run through. No journal, operation record or
pending fence is written; the stage is removed before returning. The safety
copy's own check is unchanged and still refuses any omission the user did not
acknowledge.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit
from uuid import uuid4

from tldw_chatbook.Utils.platform_files import os

# Owners whose staged bytes the rollback credential pass reads. Everything else
# is passed through by path and never opened.
_PLAIN_OWNERS = frozenset({"rag.definitions"})


@dataclass(frozen=True)
class CredentialReviewRow:
    """One credential for the user to review. Never carries a value."""

    code: str
    label: str
    cause: str

    @property
    def kept(self) -> bool:
        """The safety copy keeps it; only a rollback cannot write it back."""
        return self.code.startswith("credential_manual_recovery_required:")


@dataclass(frozen=True)
class CredentialReview:
    """Review's findings; ``unavailable`` names why the pass could not run.

    ``rows`` are listed for the user to acknowledge. ``settled`` holds the
    codes of credentials a working keychain answered "nothing stored" for
    (``credential_missing``): the safety copy still reports them, but they
    provably hold no value, so Review acknowledges them itself instead of
    listing them (review r2, vr2-N1).
    """

    rows: tuple[CredentialReviewRow, ...]
    unavailable: str | None = None
    settled: tuple[str, ...] = ()

    @property
    def codes(self) -> tuple[str, ...]:
        """The codes listed for the user to acknowledge."""
        return tuple(row.code for row in self.rows)

    @property
    def found(self) -> tuple[str, ...]:
        """Every code the safety copy will report: listed and settled."""
        return (*self.codes, *self.settled)


_PURPOSES = {
    "api_key": "API key",
    "bearer_token": "bearer token",
    "access_token": "access token",
    "refresh_token": "refresh token",
}
_GENERATION = {
    "tldw_chatbook_imagegen": "Image generation",
    "tldw_chatbook_videogen": "Video generation",
}


def safety_copy_acknowledgements(acknowledged) -> tuple[str, ...]:
    """The acknowledgements the safety copy's credential check compares.

    A plan also acknowledges two things that are not safety-copy omissions:
    encrypted retention of incoming credentials, and Personal Context
    restored locked (TASK-40136). ``replacement`` drops them before the safety
    copy's credential check, and Review's check uses the same rule.
    """
    return tuple(
        issue
        for issue in acknowledged
        if issue != "credential_isolated_retention_required"
        and not issue.startswith("credential_personal_context_restore_locked:")
    )


def acknowledgement_issue(reviewed, acknowledged) -> str | None:
    """Why Review's findings and a plan's acknowledgements disagree, or None.

    The safety copy refuses an omission that was not acknowledged, but only
    after its journal, so that is refused before any journal instead. It
    ignores an acknowledgement it does not need (since TASK-48348); one Review
    no longer lists (ticks kept from an earlier Review whose list changed,
    review r1 F2) is refused here, so the user confirms the current list.

    Args:
        reviewed: The issue codes Review's credential pass found.
        acknowledged: The plan's ``acknowledged_credential_issues``.

    Returns:
        ``rollback_credential_review_required``,
        ``rollback_credential_review_changed``, or None when they agree.
    """
    reviewed = set(reviewed)
    acknowledged = set(safety_copy_acknowledgements(acknowledged))
    if reviewed - acknowledged:
        return "rollback_credential_review_required"
    if acknowledged - reviewed:
        return "rollback_credential_review_changed"
    return None


def _purpose(value: str) -> str:
    if value in _PURPOSES:
        return _PURPOSES[value]
    base = value.rsplit("_", 2)[-2:] if value.startswith("recovery_") else [value]
    return _PURPOSES.get("_".join(base), "credential")


def _label(record: dict, owners: dict[str, str]) -> str:
    """Name a credential by kind, purpose and server or service, never value."""
    from .recovery_service import owner_label

    source = owner_label(owners.get(record.get("file", ""), ""))
    kind = record.get("kind")
    if kind == "server":
        return (
            f"Server {_purpose(record.get('purpose', ''))} for "
            f"{record.get('server_id', 'a server')} ({source})"
        )
    if kind == "generation":
        group = _GENERATION.get(record.get("service", ""), "Generation")
        return f"{group} key: {record.get('username', '')} ({source})"
    if kind == "citation":
        return f"Citation provenance key ({source})"
    if kind == "personal_context":
        return "Personal Context profile key"
    if kind == "caldav":
        account = record.get("account", "an account")
        return f"Calendar password for {account} ({source})"
    if kind == "encrypted_config":
        location = ".".join(str(part) for part in record.get("location", ()))
        return f"Encrypted setting {location} ({source})"
    return f"Credential ({source})"


def _name_calendar_accounts(stage: Path, records) -> None:
    """Add each calendar record's account name, which only its database holds."""
    from tldw_chatbook.DB.private_sqlite import open_recovery_validation

    from .credential_policies import CALENDAR_CALDAV_OWNER

    calendars = [row for row in records if row["kind"] == "caldav"]
    for file in {row["file"] for row in calendars}:
        try:
            with open_recovery_validation(
                CALENDAR_CALDAV_OWNER, stage / file, writable=False
            ) as source:
                accounts = source.execute(
                    "SELECT secret_ref, display_name, username, server_url "
                    "FROM external_calendar_accounts "
                    "WHERE deleted_at IS NULL AND revoked_at IS NULL"
                ).fetchall()
        except Exception:  # noqa: BLE001 - a name must not cost Review its rows
            continue  # These rows say "an account".
        for row in calendars:
            names = []
            for reference, name, username, url in accounts:
                if row["file"] == file and row["username"] == reference:
                    # The host only: a URL can carry a password itself.
                    try:
                        server = urlsplit(url).hostname or "an unnamed server"
                    except ValueError:
                        server = "an unnamed server"
                    names.append(
                        f"{name}, " + (f"{username} at " if username else "") + server
                    )
            if names:
                # On one line: a line break would cut the row's label off.
                text = "; ".join(names)
                text = "".join(ch if ch.isprintable() else " " for ch in text)
                row["account"] = " ".join(text.split()).replace(" ,", ",")


def _cause(code: str) -> str:
    from .recovery_service import credential_row_cause

    return credential_row_cause(code.split(":", 1)[0])


# Codes that carry no record id, named by where they come from (code review
# item 2): "Saved settings" read as if settings were dropped.
_BARE_LABELS = {
    "credential_connection_format_unsupported": (
        "Credentials named in MCP connections ({mcp_local})"
    ),
    "credential_scope_unsupported": "An MCP server's credential reference ({mcp_targets})",
    "credential_processing_unavailable": "All credentials in this safety copy",
    "credential_format_unreadable": (
        "Credentials in a settings file that could not be read"
    ),
}


def _rows(issues, records, files, target_items):
    """Review rows for the safety copy's issue codes, and the settled codes.

    Args:
        issues: The rollback pass's issue codes, in order.
        records: Material records (values removed) by record id.
        files: Staged relative paths mapped to owner ids.
        target_items: The plan's target inventory items.

    Returns:
        The listed ``CredentialReviewRow`` tuple, and the codes of credentials
        a working keychain answered "nothing stored" for.
    """
    from .recovery_service import owner_label

    rows = []
    settled = []
    for code in dict.fromkeys(issues):
        if code.startswith("credential_missing:"):
            # A working keychain answered "nothing stored": there is no value
            # to keep and nothing for the user to decide (review r2).
            settled.append(code)
            continue
        prefix, _, identity = code.partition(":")
        record = records.get(identity)
        if record is not None:
            label = _label(record, files)
        elif not identity and prefix in _BARE_LABELS:
            label = _BARE_LABELS[prefix].format_map(
                {
                    "mcp_local": owner_label("mcp.local"),
                    "mcp_targets": owner_label("mcp.targets"),
                }
            )
        else:
            item = next(
                (row for row in target_items if row.logical_id == identity), None
            )
            label = owner_label(item.owner) if item is not None else "Saved settings"
        rows.append(CredentialReviewRow(code, label, _cause(code)))
    return tuple(rows), tuple(settled)


def _affected(plan):
    """The originals ``_checked_originals`` will hand the safety copy.

    Publication records a ``previous`` original for every retired object and
    for every restored file that already exists, and keeps each existing
    restored folder in place as directory metadata. Both go through the
    safety copy's own selection rule, so a file beneath a kept folder gets the
    same folder-relative metadata here as there (review r1: without the kept
    folders, a legacy retrieval definition read as unsupported and a skills
    ``trust/`` file lost its disclosure, and the codes differed).
    """
    from .models import Inventory
    from .projection_publication import normalized_originals
    from .replacement import _rollback_original_items, _rollback_original_selection

    existing = [path for _, path in plan.restore if os.path.lexists(path)]
    kept = [
        path for path in existing if os.path.isdir(path) and not os.path.islink(path)
    ]
    replaced = [path for _, path in plan.retire]
    replaced.extend(path for path in existing if not os.path.isdir(path))
    entries = _rollback_original_selection(
        plan.target.items, plan.safety_scope, replaced, kept
    )
    entries = normalized_originals(
        Inventory(tuple(entries), True, plan.target_fingerprint, ())
    ).items
    return _rollback_original_items(entries)


def _stage_bytes(items) -> int:
    """Bytes the stage takes: one copy per item, a SQLite WAL included."""
    total = 0
    for item in items:
        total += os.stat(item.path).st_size
        try:
            total += os.stat(str(item.path) + "-wal").st_size
        except FileNotFoundError:
            pass
    return total


def review_rollback_credentials(
    plan, *, staging_parent: Path, cancel: Event | None = None
) -> CredentialReview:
    """Run the safety copy's credential pass on private copies, before Replace.

    Args:
        plan: A reviewed Replace ``RestorePlan`` with its target inventory.
        staging_parent: An existing private directory outside profile storage.
        cancel: Optional cancellation event.

    Returns:
        One row per credential the user has to review, in issue order.

    Raises:
        ValueError: The plan is not a Replace plan with a verified target.
    """
    from . import bootstrap
    from .capture import _capture_options
    from .capture_service import _capture_names
    from .control_records import admission_authority
    from .credential_policies import (
        CONFIG_OWNERS,
        JSON_CONNECTION_OWNERS,
        SQLITE_CREDENTIAL_COLUMNS,
    )
    from .credentials import process_credentials, profile_credential_scopes
    from .inventory import discover
    from .models import Inventory
    from .native_files import create_private_directory
    from .owner_registry import install_adapters
    from .restore_plan import RestorePlan
    from .space import require_capacity
    from .staging import _copy
    from .storage_admission import (
        _config_capture_bindings,
        _preview_reads,
        copy_capture_file,
    )

    if (
        type(plan) is not RestorePlan
        or plan.mode != "replace"
        or type(plan.target) is not Inventory
    ):
        raise ValueError("rollback_plan_required")
    cancel = cancel or Event()
    owners = {adapter.owner_id: adapter for adapter in install_adapters()}
    read = (
        CONFIG_OWNERS
        | JSON_CONNECTION_OWNERS
        | _PLAIN_OWNERS
        | {rule.owner for rule in SQLITE_CREDENTIAL_COLUMNS}
    )
    included = [item for item in _affected(plan) if item.status == "included"]
    selectors = tuple(
        item.path
        for item in plan.target.items
        if item.owner == "config" and item.path is not None
    )
    stage = Path(staging_parent) / ("credential-review-" + uuid4().hex)
    staged_paths = {
        item.logical_id: stage
        / "payload"
        / hashlib.sha256(item.logical_id.encode()).hexdigest()
        for item in included
    }
    selected = [item for item in included if item.owner in read]
    # With nothing to copy, the pass still reports from metadata alone (a
    # skills trust file), under the same session.
    def files(items):
        # Not "is a file": one that is missing now must raise below, never read
        # as nothing found.
        return tuple(
            dict.fromkeys(row.path for row in items if not os.path.isdir(row.path))
        )

    sources = files(selected) or files(included)
    if not sources:
        return CredentialReview(())
    # Review r2 (cr2-N3): the stage receives a copy of every selected
    # original, aliases included (the citation owner's whole chat
    # database among them), so the space is checked first, as the safety
    # copy's capture does, and nothing is copied when it is short.
    require_capacity({stage: _stage_bytes(selected)})
    rebound = Inventory(
        tuple(replace(item, path=staged_paths[item.logical_id]) for item in included),
        True,
        plan.target_fingerprint,
        (),
    )
    records = {}
    try:
        create_private_directory(stage)
        create_private_directory(stage / "payload")
        _, selections, limits, budget = _capture_options({})
        with _preview_reads(limits=limits, byte_budget=budget):
            inventory = discover(selectors, selections=selections)
        authority = admission_authority(bootstrap.default_bootstrap_root())
        bindings = _config_capture_bindings(authority.control_root.parent, selectors)
        names = _capture_names(authority, inventory)
        with authority.maintenance(names, 60, cancel=cancel) as session:
            # private_sqlite: a live read would touch -shm/-wal files, and
            # the reviewed plan's fingerprint is rechecked after this.
            session._discover_capture_inventory(
                selectors,
                selections,
                inventory.scope_digest,
                config_bindings=bindings,
                private_sqlite=True,
            )
            physical = {}
            with session.capture_scope(
                sources, stage, limits=limits, byte_budget=budget
            ):
                for item in selected:
                    if cancel.is_set():
                        raise InterruptedError("cancelled")
                    path = staged_paths[item.logical_id]
                    info = os.stat(item.path)
                    key = (info.st_dev, info.st_ino)
                    if key in physical:
                        _copy(physical[key], path, cancel)
                    elif item.owner == "config":
                        copy_capture_file(
                            "config",
                            item.path,
                            path,
                            cancel,
                            max_bytes=16 * 1024**2,
                        )
                    else:
                        owners[item.owner].capture(item, path, cancel)
                    physical[key] = path
                # Code review item 5: a Review the screen voided stops between
                # copies and again here, before the pass reads the stage.
                if cancel.is_set():
                    raise InterruptedError("cancelled")
                # In the capture scope, as the safety copy's pass is. Once a
                # Replace has enrolled the profile, the stage is outside its
                # scope, so a pass after the session was refused every time
                # (storage_scope_not_enrolled) and Review found nothing.
                issues = process_credentials(
                    stage,
                    rebound,
                    mode="rollback",
                    encrypted=True,
                    profile_scopes=profile_credential_scopes(plan.target),
                )
                material = stage / "credential-recovery.json"
                if material.is_file():
                    for record in json.loads(material.read_text())["records"]:
                        record.pop("value", None)
                        records[record["id"]] = record
                    _name_calendar_accounts(stage, records.values())
        staged_owners = {
            staged_paths[item.logical_id].relative_to(stage).as_posix(): item.owner
            for item in included
        }
    finally:
        # The stage can hold captured values in plaintext (with a working
        # keychain backend) and staged credential-bearing files. A removal
        # that fails is raised, never ignored: the service then reports the
        # pass as unavailable (review r1, F7).
        if os.path.lexists(stage):
            shutil.rmtree(stage)
    rows, settled = _rows(issues, records, staged_owners, plan.target.items)
    return CredentialReview(rows, settled=settled)
