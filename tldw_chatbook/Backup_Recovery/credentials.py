"""Managed credentials in disposable staged copies only (ADR-126).

The caller rebinds Inventory paths to captured files below staging. Source paths
are not resolved or inferred here. Arbitrary prose/logs/external files are not
claimed sanitized by these semantic policies.
"""

import base64
import binascii
import hashlib
import json
import re
import sqlite3
import stat
import tomllib
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from threading import Event
from types import MappingProxyType
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import toml

from tldw_chatbook.runtime_policy.server_credentials import (
    RECOVERY_SETUP_REQUIRED,
    CredentialStoreUnavailable,
)
from tldw_chatbook.Utils.platform_files import os
from tldw_chatbook.Utils.sensitive_config_keys import is_sensitive_config_key

from .credential_policies import (
    AUTH_FIELDS,
    CALENDAR_CALDAV_OWNER,
    CALENDAR_CALDAV_SERVICE,
    CITATION_OWNER,
    CITATION_SERVICE,
    CONFIG_OWNERS,
    GENERATION_KEYRINGS,
    HEADER_FIELDS,
    JSON_CONNECTION_OWNERS,
    PERSONAL_CONTEXT_OWNER,
    PERSONAL_CONTEXT_SERVICE,
    REFERENCE_FIELDS,
    SQLITE_CREDENTIAL_COLUMNS,
    URL_FIELDS,
    URL_SECRET_PARAMETERS,
)
from .models import Inventory

_MAX_BYTES = 16 * 1024**2
_MATERIAL = "credential-recovery.json"
# Omission issue code when no secure keychain store can be built, as
# plan_rollback_credential's refusal has its own (TASK-34100.16.1.3): "no
# secure keychain" is not "the keychain refused". It is a code nothing else
# raises: plan_credential_scopes's bare ``credential_store_unavailable`` is an
# install failure, not an omission. The record itself keeps version 1's
# ``unreadable`` status (review r2, cr2-N1): older builds refuse any other
# status, so only this issue code carries the cause.
_KEYCHAIN_UNAVAILABLE = "credential_keychain_unavailable"


def _credential_store():
    from tldw_chatbook.runtime_policy.server_credentials import (
        build_default_server_credential_store,
    )

    return build_default_server_credential_store()


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def _server_scope(record, purpose=None):
    from tldw_chatbook.runtime_policy.server_credentials import ServerCredentialScope

    return ServerCredentialScope(
        server_profile_id=record.get("profile_id") or record["server_id"],
        normalized_origin=record["server_id"],
        credential_type=purpose or record["purpose"],
    )


def _planned_record(record, plan):
    return {**record, "profile_id": plan.get("profile_id", record.get("profile_id"))}


def profile_credential_scopes(inventory: Inventory) -> dict[str, str | None]:
    """Derive credential namespaces from locally verified config selectors.

    Args:
        inventory: Inventory containing locally verified config declarations.

    Returns:
        Profile IDs mapped to credential selectors. None selects the implicit
        default profile; strings select the config path for explicit profiles.
    """
    from .profile_paths import default_config_path, effective_config_path, lexical_path

    return {
        item.logical_id.split(":")[1]: (
            None
            if lexical_path(item.path) == default_config_path()
            and (
                not os.environ.get("TLDW_CONFIG_PATH")
                or effective_config_path() != default_config_path()
            )
            else str(lexical_path(item.path))
        )
        for item in inventory.items
        if item.owner == "config" and item.path is not None
    }


def _read_scope(record, store):
    if record["kind"] == "server":
        return store.get_scoped_secret(_server_scope(record))
    return store._keyring.get_password(record["service"], record["username"])


def _capture_record(record, material, issues, *, optional=False, check=None):
    if len(material) >= 10000:
        raise ValueError("credential_resource_limit")
    record["id"] = _fingerprint(record)
    cause = None
    try:
        store = _credential_store()
    except CredentialStoreUnavailable:
        # TASK-34100.16.1.3: no secure keychain backend (a null or plaintext
        # keyring), so nothing can be read and the value cannot be kept. A
        # keychain this process cannot use may still hold one, so the record
        # is reported under its own cause, never dropped as absent.
        record["status"] = "unreadable"
        cause = _KEYCHAIN_UNAVAILABLE
    except Exception:  # noqa: BLE001 - backend errors can contain secret values
        record["status"] = "unreadable"
    else:
        try:
            value = _read_scope(record, store)
            if value is None:
                if optional:
                    return
                record["status"] = "missing"
            elif not isinstance(value, str):
                record["status"] = "unreadable"
            else:
                if (
                    record["kind"] == "citation"
                    and len(base64.b64decode(value, validate=True)) != 32
                ):
                    raise ValueError("invalid_citation_key")
                if check is not None and not check(value):
                    raise ValueError("credential_reference_changed")
                record.update(status="captured", value=value)
        except Exception:  # noqa: BLE001 - backend errors can contain secret values
            # Backends can include secret values in exception text. Only an
            # opaque coverage code leaves this boundary; no interpolation.
            record["status"] = "unreadable"
    if record["status"] != "captured":
        issues.append(
            (cause or "credential_" + record["status"]) + ":" + record["id"]
        )
    elif not record["remappable"]:
        issues.append("credential_manual_recovery_required:" + record["id"])
    material.append(record)


def _config_server_id(data):
    # Match the installed legacy binding without importing/bootstraping config.
    from tldw_chatbook.MCP.unified_control_models import _normalize_server_identity

    api = data.get("tldw_api", {})
    if not isinstance(api, dict) or not api:
        raw = data.get("COMPREHENSIVE_CONFIG_RAW", {})
        api = raw.get("tldw_api", {}) if isinstance(raw, dict) else {}
    if (
        not isinstance(api, dict)
        or api.get("auth_reference") == RECOVERY_SETUP_REQUIRED
    ):
        return None
    value = str(
        api.get("base_url") or api.get("api_url") or api.get("url") or ""
    ).strip()
    return _normalize_server_identity(value)[0] if value else None


def _capture_owned(owner, path, data, staging, material, issues, profile_id=None):
    """Record the passwords one staged file names or may have.

    A server or service without a named entry only says where a password would be,
    so those slots are optional: an empty one is not an omission.
    """
    relative = path.relative_to(staging).as_posix()
    scope = {"profile_id": profile_id} if profile_id is not None else {}
    if owner == "mcp.targets":
        for target in _targets(data):
            reference = target.get("auth_reference", "") or ""
            if not isinstance(reference, str):
                raise TypeError("unsupported_credential_format")
            if reference == RECOVERY_SETUP_REQUIRED:
                continue
            purpose = (
                reference.removeprefix("keyring:")
                if reference.startswith("keyring:")
                else None
            )
            purposes = (
                (purpose,)
                if purpose
                else ("api_key", "bearer_token", "access_token", "refresh_token")
            )
            for selected in purposes:
                if selected not in {
                    "api_key",
                    "bearer_token",
                    "access_token",
                    "refresh_token",
                } and not re.fullmatch(
                    r"recovery_[0-9a-f]{32}_[A-Za-z0-9_.-]+", selected
                ):
                    issues.append("credential_scope_unsupported")
                    continue
                _capture_record(
                    {
                        "kind": "server",
                        "file": relative,
                        "server_id": target["server_id"],
                        "purpose": selected,
                        "remappable": purpose is not None,
                        **scope,
                    },
                    material,
                    issues,
                    optional=purpose is None,
                )
    if owner in CONFIG_OWNERS:
        server_id = _config_server_id(data)
        if server_id:
            for purpose in ("api_key", "bearer_token", "access_token", "refresh_token"):
                _capture_record(
                    {
                        "kind": "server",
                        "file": relative,
                        "binding": "config",
                        "server_id": server_id,
                        "purpose": purpose,
                        "remappable": False,
                        **scope,
                    },
                    material,
                    issues,
                    optional=True,
                )
        for section, service, names in GENERATION_KEYRINGS:
            values = data.get(section, {})
            if not isinstance(values, dict):
                raise TypeError("unsupported_credential_format")
            for name in names:
                _capture_record(
                    {
                        "kind": "generation",
                        "file": relative,
                        "service": service,
                        "username": name,
                        "remappable": False,
                    },
                    material,
                    issues,
                    optional=True,
                )
        _capture_encrypted(data, relative, material, issues)


def _capture_encrypted(data, relative, material, issues, *, prefix=()):
    def walk(value, location=()):
        if len(location) > 64 or len(material) >= 10000:
            raise ValueError("credential_resource_limit")
        if isinstance(value, dict):
            for key, item in value.items():
                if key != "encryption":
                    walk(item, location + (key,))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, location + (index,))
        elif isinstance(value, str) and value.startswith("enc:"):
            from tldw_chatbook.Utils.config_encryption import unlock_recovery_value

            record = {
                "kind": "encrypted_config",
                "file": relative,
                "location": location,
                "remappable": False,
            }
            record["id"] = _fingerprint(record)
            try:
                record.update(status="captured", value=unlock_recovery_value(value))
            except (ValueError, TypeError):
                record["status"] = "locked"
                issues.append("credential_unlock_required:" + record["id"])
            material.append(record)

    walk(data, prefix)


def _material(staging):
    path = _staged_path(staging, Path(staging) / _MATERIAL)
    data = json.loads(_read(path))
    if (
        not isinstance(data, dict)
        or data.get("version") != 1
        or data.get("mode") not in {"include", "rollback"}
        or not isinstance(data.get("records"), list)
    ):
        raise ValueError("unsupported_credential_material")
    records = data["records"]
    if len(records) > 10000:
        raise ValueError("credential_resource_limit")
    seen = set()
    for record in records:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("id"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", record["id"])
            or record["id"] in seen
        ):
            raise ValueError("unsupported_credential_material")
        if (
            not isinstance(record.get("file"), str)
            or type(record.get("remappable")) is not bool
            or record.get("status")
            not in {"captured", "missing", "unreadable", "locked"}
        ):
            raise ValueError("unsupported_credential_material")
        if record.get("kind") not in {
            "server",
            "generation",
            "encrypted_config",
            "citation",
            "personal_context",
            "caldav",
        }:
            raise ValueError("unsupported_credential_material")
        seen.add(record["id"])
        _staged_path(staging, Path(staging) / record["file"])
        if record["kind"] == "server":
            if "profile_id" in record and (
                type(record["profile_id"]) is not str
                or not record["profile_id"]
                or len(record["profile_id"]) > 8192
                or "\x00" in record["profile_id"]
            ):
                raise ValueError("unsupported_credential_material")
            if (
                not isinstance(record.get("server_id"), str)
                or not record["server_id"]
                or not isinstance(record.get("purpose"), str)
                or not re.fullmatch(
                    r"(?:api_key|bearer_token|access_token|refresh_token|recovery_[0-9a-f]{32}_[A-Za-z0-9_.-]+)",
                    record["purpose"],
                )
            ):
                raise ValueError("unsupported_credential_material")
            if record.get("binding") == "config":
                if (
                    record["remappable"]
                    or _config_server_id(
                        tomllib.loads(_read(Path(staging) / record["file"]).decode())
                    )
                    != record["server_id"]
                ):
                    raise ValueError("credential_reference_changed")
            else:
                targets = _targets(json.loads(_read(Path(staging) / record["file"])))
                match = next(
                    (
                        row
                        for row in targets
                        if row.get("server_id") == record["server_id"]
                    ),
                    None,
                )
                if match is None or (
                    record["remappable"]
                    and match.get("auth_reference") != "keyring:" + record["purpose"]
                ):
                    raise ValueError("credential_reference_changed")
        elif record["kind"] == "generation":
            if not any(
                record["service"] == service and record["username"] in names
                for _, service, names in GENERATION_KEYRINGS
            ):
                raise ValueError("unsupported_credential_material")
        elif record["kind"] == "citation":
            if record.get("service") != CITATION_SERVICE or record["remappable"]:
                raise ValueError("unsupported_credential_material")
            from tldw_chatbook.DB.private_sqlite import open_recovery_validation

            from .sqlite_validation import _check, _installed_owner

            installed = _installed_owner(CITATION_OWNER)
            with open_recovery_validation(
                installed.owner_id,
                Path(staging) / record["file"],
                writable=False,
                with_restrictions=True,
            ) as (source, restrictions):
                if (
                    _check(source, installed, installed.schema_policy(), restrictions)[
                        0
                    ]
                    or not source.execute(
                        "SELECT 1 FROM rag_identity_context WHERE fingerprint_key_id=?",
                        (record.get("username"),),
                    ).fetchone()
                ):
                    raise ValueError("credential_reference_changed")
            if record["status"] == "captured":
                try:
                    valid = (
                        len(base64.b64decode(record.get("value", ""), validate=True))
                        == 32
                    )
                except (ValueError, binascii.Error, TypeError):
                    valid = False
                if not valid:
                    raise ValueError("unsupported_credential_material")
        elif record["kind"] == "personal_context":
            # A retained profile key must name the account its archived database
            # names, and authenticate that copy (TASK-40134).
            from tldw_chatbook.DB.private_sqlite import open_recovery_validation
            from tldw_chatbook.Personal_Context.repository_keys import KEY_ACCOUNT

            from .sqlite_validation import _check, _installed_owner

            if (
                record.get("service") != PERSONAL_CONTEXT_SERVICE
                or record["remappable"]
                or not isinstance(record.get("username"), str)
                or not KEY_ACCOUNT.fullmatch(record["username"])
            ):
                raise ValueError("unsupported_credential_material")
            installed = _installed_owner(PERSONAL_CONTEXT_OWNER)
            with open_recovery_validation(
                installed.owner_id,
                Path(staging) / record["file"],
                writable=False,
                with_restrictions=True,
            ) as (source, restrictions):
                if _check(source, installed, installed.schema_policy(), restrictions)[
                    0
                ] or not source.execute(
                    "SELECT 1 FROM profile_meta WHERE key_account=? AND destroyed=0",
                    (record["username"],),
                ).fetchone():
                    raise ValueError("credential_reference_changed")
                if record["status"] == "captured" and not _profile_key_opens(
                    source, record["username"], record.get("value")
                ):
                    raise ValueError("unsupported_credential_material")
        elif record["kind"] == "caldav":
            from tldw_chatbook.Calendar_Interop.caldav_credentials import (
                CALDAV_SECRET_REF_PATTERN,
            )
            from tldw_chatbook.DB.private_sqlite import open_recovery_validation

            from .sqlite_validation import _check, _installed_owner

            if (
                record.get("service") != CALENDAR_CALDAV_SERVICE
                or not record["remappable"]
                or not isinstance(record.get("username"), str)
                or not CALDAV_SECRET_REF_PATTERN.fullmatch(record["username"])
            ):
                raise ValueError("unsupported_credential_material")
            installed = _installed_owner(CALENDAR_CALDAV_OWNER)
            with open_recovery_validation(
                installed.owner_id,
                Path(staging) / record["file"],
                writable=False,
                with_restrictions=True,
            ) as (source, restrictions):
                has_table = source.execute(
                    "SELECT 1 FROM sqlite_schema "
                    "WHERE type='table' AND name='external_calendar_accounts'"
                ).fetchone()
                if (
                    _check(source, installed, installed.schema_policy(), restrictions)[
                        0
                    ]
                    or not has_table
                    or not source.execute(
                        "SELECT 1 FROM external_calendar_accounts "
                        "WHERE secret_ref=? AND deleted_at IS NULL AND revoked_at IS NULL",
                        (record["username"],),
                    ).fetchone()
                ):
                    raise ValueError("credential_reference_changed")
        elif record["kind"] != "encrypted_config":
            raise ValueError("unsupported_credential_material")
        if record["status"] == "captured" and not isinstance(record.get("value"), str):
            raise ValueError("unsupported_credential_material")
    return records


def _profile_key_opens(connection, account, value) -> bool:
    """Whether a keyring value is a profile key that authenticates this copy."""
    from tldw_chatbook.Personal_Context.repository_keys import profile_key_opens

    return profile_key_opens(connection, account, value)


def plan_credential_scopes(
    staging: Path,
    *,
    isolated: bool = False,
    fresh: bool = False,
    profile_scopes: Mapping[str, str | None] | None = None,
) -> Mapping[str, str]:
    """Plan only: caller journals this mapping before applying any credential."""
    plans = {}
    for record in _material(staging):
        if record["status"] != "captured":
            continue
        if (
            isolated
            or record["kind"] not in {"server", "caldav"}
            or not record["remappable"]
        ):
            plans[record["id"]] = json.dumps(
                {"action": "retain", "material": _fingerprint(record)}
            )
            continue
        if record["kind"] == "caldav":
            try:
                current = _read_scope(record, _credential_store())
            except Exception:  # noqa: BLE001 - backend errors can contain secret values
                raise ValueError("credential_store_unavailable") from None
            if not fresh and current == record["value"]:
                action = "reuse"
                target_ref = record["username"]
            else:
                action = "create"
                target_ref = f"caldav:recovery_{uuid4().hex}"
                try:
                    occupied = (
                        _read_scope(
                            {**record, "username": target_ref}, _credential_store()
                        )
                        is not None
                    )
                except Exception:  # noqa: BLE001 - backend errors can contain secret values
                    raise ValueError("credential_store_unavailable") from None
                if occupied:
                    raise ValueError("credential_scope_collision")
            plans[record["id"]] = json.dumps(
                {
                    "action": action,
                    "target_ref": target_ref,
                    "expected": _fingerprint(current),
                    "material": _fingerprint(record),
                },
                sort_keys=True,
            )
            continue
        destination = (
            {"profile_id": profile_scopes[record["file"]]}
            if profile_scopes is not None
            else {}
        )
        local_record = {**record, **destination}
        try:
            current = _read_scope(local_record, _credential_store())
        except Exception:  # noqa: BLE001 - backend errors can contain secret values
            raise ValueError("credential_store_unavailable") from None
        purpose = (
            record["purpose"]
            if not fresh and current == record["value"]
            else "recovery_" + uuid4().hex + "_" + record["purpose"]
        )
        target = {**local_record, "purpose": purpose}
        try:
            occupied = (
                purpose != record["purpose"]
                and _read_scope(target, _credential_store()) is not None
            )
        except Exception:  # noqa: BLE001 - backend errors can contain secret values
            raise ValueError("credential_store_unavailable") from None
        if occupied:
            raise ValueError("credential_scope_collision")
        plans[record["id"]] = json.dumps(
            {
                "action": "reuse" if purpose == record["purpose"] else "create",
                "purpose": purpose,
                "expected": _fingerprint(current),
                "material": _fingerprint(record),
                **destination,
            },
            sort_keys=True,
        )
    return MappingProxyType(plans)


def restore_credential_values(
    staging: Path, scope_map: Mapping[str, str]
) -> tuple[str, ...]:
    """Recheck the journaled plan; isolate supported refs, retain other material."""

    try:
        records = _material(staging)
        captured = {
            record["id"]: record for record in records if record["status"] == "captured"
        }
        if set(scope_map) != set(captured):
            raise ValueError("credential_scope_changed")
        plans = {key: json.loads(value) for key, value in scope_map.items()}

        def check(record, plan, store=None):
            if not isinstance(plan, dict) or plan.get("material") != _fingerprint(
                record
            ):
                raise ValueError("credential_scope_changed")
            if plan.get("action") == "retain":
                return
            if record["kind"] == "caldav":
                _validate_caldav_target_ref(record, plan)
                store = _credential_store() if store is None else store
                target_ref = plan["target_ref"]
                current = _read_scope(record, store)
                if _fingerprint(current) != plan.get("expected") or (
                    plan["action"] == "reuse" and current != record["value"]
                ):
                    raise ValueError("credential_scope_changed")
                if (
                    plan["action"] == "create"
                    and _read_scope({**record, "username": target_ref}, store)
                    is not None
                ):
                    raise ValueError("credential_scope_changed")
                return
            if record["kind"] != "server" or not record["remappable"]:
                raise ValueError("credential_scope_changed")
            if plan.get("action") == "reuse":
                if plan.get("purpose") != record["purpose"]:
                    raise ValueError("credential_scope_changed")
            elif plan.get("action") == "create":
                if not re.fullmatch(
                    "recovery_[0-9a-f]{32}_" + re.escape(record["purpose"]),
                    plan.get("purpose", ""),
                ):
                    raise ValueError("credential_scope_changed")
            else:
                raise ValueError("credential_scope_changed")
            local_record = _planned_record(record, plan)
            current = _read_scope(local_record, _credential_store())
            if _fingerprint(current) != plan.get("expected") or (
                plan["action"] == "reuse" and current != record["value"]
            ):
                raise ValueError("credential_scope_changed")
            if (
                plan["action"] == "create"
                and _read_scope(
                    {**local_record, "purpose": plan["purpose"]}, _credential_store()
                )
                is not None
            ):
                raise ValueError("credential_scope_changed")

        for key, record in captured.items():
            check(record, plans[key])
        issues = [
            "credential_" + record["status"] + ":" + record["id"]
            for record in records
            if record["status"] != "captured"
        ]
        for key, record in captured.items():
            plan = plans[key]
            if plan["action"] == "retain":
                issues.append("credential_manual_recovery_required:" + key)
                continue
            store = _credential_store() if record["kind"] == "caldav" else None
            check(record, plan, store=store)
            if plan["action"] == "create":
                if record["kind"] == "caldav":
                    _apply_caldav_remap(
                        staging, record, plan["target_ref"], store=store
                    )
                    continue
                _credential_store().set_recovery_secret_if_absent(
                    _server_scope(_planned_record(record, plan), plan["purpose"]),
                    record["value"],
                )
                path = Path(staging) / record["file"]
                data = json.loads(_read(path))
                for target in _targets(data):
                    if target["server_id"] == record["server_id"]:
                        target["auth_reference"] = "keyring:" + plan["purpose"]
                _write(path, json.dumps(data))
        return tuple(issues)
    except Exception:  # noqa: BLE001 - backend errors can contain secret values
        return ("credential_scope_apply_unavailable",)


def _staged_path(staging, path):
    staging, path = Path(staging), Path(path)
    if not staging.is_absolute() or staging.resolve() != staging:
        raise ValueError("credential_staging_required")
    root_info = os.stat(staging)
    if (
        not stat.S_ISDIR(root_info.st_mode)
        or root_info.st_uid != os.geteuid()
        or stat.S_IMODE(root_info.st_mode) & 0o077
    ):
        raise ValueError("credential_staging_required")
    path.relative_to(staging)
    if path.resolve() != path or path == staging:
        raise ValueError("credential_staging_required")
    for parent in (staging, *path.relative_to(staging).parents):
        selected = parent if parent.is_absolute() else staging / parent
        if selected.is_symlink():
            raise ValueError("credential_staging_required")
    info = os.stat(path, follow_symlinks=False)
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_uid != os.geteuid()
    ):
        raise ValueError("credential_staging_required")
    if stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError("credential_staging_required")
    return path


def _read(path):
    from tldw_chatbook.Utils.private_paths import open_private_binary

    from .storage_admission import _read_staged_credential_file

    captured = _read_staged_credential_file(path, max_bytes=_MAX_BYTES)
    if captured is not None:
        return captured
    with open_private_binary(path) as opened:
        if not opened.result.verified_private:
            raise ValueError("credential_staging_required")
        data = opened.stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("credential_resource_limit")
    return data


def _write(path, data):
    from tldw_chatbook.Utils.private_paths import atomic_private_write_text

    from .storage_admission import _write_staged_credential_file

    if _write_staged_credential_file(path, data):
        return
    result = atomic_private_write_text(path, data)
    if not result.verified_private:
        raise ValueError("credential_staging_required")


def _sanitize_url(value):
    if value is None:
        return None  # Installed optional RAG endpoint fields serialize as null.
    if not isinstance(value, str):
        raise TypeError("unsupported_credential_format")
    parsed = urlsplit(value)
    if not parsed.netloc:
        return value
    host = parsed.netloc.rsplit("@", 1)[-1]
    query = [
        (key, item)
        for key, item in parse_qsl(parsed.query, keep_blank_values=True)
        if not is_sensitive_config_key(key) and key.lower() not in URL_SECRET_PARAMETERS
    ]
    return urlunsplit(
        (parsed.scheme, host, parsed.path, urlencode(query), parsed.fragment)
    )


def sanitize_config(config: Mapping[str, object]) -> dict[str, object]:
    """Copy known managed config, removing values/blobs/refs and keeping hints."""

    def walk(value, depth=0):
        if depth > 64:
            raise ValueError("credential_depth_limit")
        if isinstance(value, list):
            return [walk(item, depth + 1) for item in value]
        if not isinstance(value, Mapping):
            return "" if isinstance(value, str) and value.startswith("enc:") else value
        result = {}
        for key, child in value.items():
            if type(key) is not str:
                raise ValueError("unsupported_credential_format")
            lower = key.lower()
            if lower == "encryption":
                result[key] = {"enabled": False}
            elif is_sensitive_config_key(key) or lower in REFERENCE_FIELDS:
                continue
            elif lower in HEADER_FIELDS or lower == "cookies":
                if not isinstance(child, Mapping):
                    raise ValueError("unsupported_credential_format")
                result[key] = {}
            elif lower in AUTH_FIELDS:
                if not isinstance(child, Mapping):
                    raise ValueError("unsupported_credential_format")
                result[key] = {
                    name: item
                    for name, item in child.items()
                    if name in {"type", "header", "api_key_env_var"}
                    and isinstance(item, str)
                }
            elif lower in URL_FIELDS:
                result[key] = _sanitize_url(child)
            else:
                result[key] = walk(child, depth + 1)
                if lower == "tldw_api" and isinstance(result[key], dict):
                    result[key]["auth_reference"] = RECOVERY_SETUP_REQUIRED
                for section, _service, backends in GENERATION_KEYRINGS:
                    if lower == section:
                        if not isinstance(result[key], dict):
                            raise TypeError("unsupported_credential_format")
                        for backend in backends:
                            configured = result[key].setdefault(backend, {})
                            if not isinstance(configured, dict):
                                raise TypeError("unsupported_credential_format")
                            configured["auth_reference"] = RECOVERY_SETUP_REQUIRED
        return result

    if not isinstance(config, Mapping):
        raise TypeError("unsupported_credential_format")
    return walk(config)


def _targets(data):
    targets = (
        data
        if isinstance(data, list)
        else data.get("targets")
        if isinstance(data, dict)
        else None
    )
    if not isinstance(targets, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("server_id"), str)
        for row in targets
    ):
        raise ValueError("unsupported_credential_format")
    return targets


def _sanitize_connections(owner, data):
    if owner == "mcp.local":
        profiles = data.get("profiles", []) if isinstance(data, dict) else None
        if not isinstance(profiles, list) or any(
            not isinstance(row, dict) or row.get("args") for row in profiles
        ):
            # Arbitrary external command argument grammars have no installed
            # credential policy. Explicit owner omission is required here.
            raise ValueError("unsupported_credential_format")
        result = sanitize_config(data)
        for row in result.get("profiles", []):
            for field in ("env", "env_literals", "legacy_env_literals"):
                if field in row:
                    row[field] = {}
        return result
    if owner == "mcp.targets":
        # Do not remove this marker: a missing reference invokes the resolver's
        # shared server-id fallback. This marker denotes setup, not a live scope.
        result = [sanitize_config(row) for row in _targets(data)]
        for row in result:
            row["auth_reference"] = RECOVERY_SETUP_REQUIRED
        if isinstance(data, list):
            return result
        return {**sanitize_config(data), "targets": result}
    return sanitize_config(data)


def _sanitize_column(value, kind):
    if kind == "citation":
        return RECOVERY_SETUP_REQUIRED
    if value is None or value == "":
        return value
    if kind == "caldav":
        return RECOVERY_SETUP_REQUIRED
    if kind == "url":
        return _sanitize_url(value)
    decoded = json.loads(value)
    if not isinstance(decoded, dict):
        raise TypeError("unsupported_credential_format")
    if kind == "headers":
        return "{}"
    if kind == "auth":
        decoded = sanitize_config({"auth": decoded})["auth"]
    else:
        decoded = sanitize_config(decoded)
    return json.dumps(decoded, ensure_ascii=False, separators=(",", ":"))


def _capture_profile_key(source, account, file, material, issues):
    """Record the profile key only after it authenticates the captured copy.

    An empty reference, a removed profile or a recovery marker names no live key,
    so it carries no record (TASK-40134).
    """
    from tldw_chatbook.Personal_Context.repository_keys import KEY_ACCOUNT

    live = source.execute(
        "SELECT 1 FROM profile_meta WHERE singleton=1 AND destroyed=0"
    ).fetchone()
    if live is None or not isinstance(account, str) or not KEY_ACCOUNT.fullmatch(
        account
    ):
        return
    _capture_record(
        {
            "kind": "personal_context",
            "file": file,
            "service": PERSONAL_CONTEXT_SERVICE,
            "username": account,
            "remappable": False,
        },
        material,
        issues,
        check=lambda value: _profile_key_opens(source, account, value),
    )


def _capture_caldav_records(source, file, material, issues, accounts=None):
    """Capture active local CalDAV keyring references without touching revoked rows.

    ``accounts`` receives ``(file, reference, name, username, URL)`` for Review's
    labels only: none of it goes into the credential material.
    """
    from tldw_chatbook.Calendar_Interop.caldav_credentials import (
        CALDAV_SECRET_REF_PATTERN,
    )

    if accounts is not None:
        try:
            accounts.extend(
                (file, *row)
                for row in source.execute(
                    "SELECT secret_ref, display_name, username, server_url "
                    "FROM external_calendar_accounts "
                    "WHERE deleted_at IS NULL AND revoked_at IS NULL"
                )
            )
        except sqlite3.Error:
            pass  # Such as undecodable text: it and later rows say "an account".
    for (secret_ref,) in source.execute(
        "SELECT DISTINCT secret_ref FROM external_calendar_accounts "
        "WHERE deleted_at IS NULL AND revoked_at IS NULL "
        "ORDER BY secret_ref"
    ):
        if (
            secret_ref is None
            or secret_ref == ""
            or secret_ref == RECOVERY_SETUP_REQUIRED
        ):
            continue
        if not isinstance(secret_ref, str) or not CALDAV_SECRET_REF_PATTERN.fullmatch(
            secret_ref
        ):
            raise TypeError("unsupported_credential_format")
        _capture_record(
            {
                "kind": "caldav",
                "file": file,
                "service": CALENDAR_CALDAV_SERVICE,
                "username": secret_ref,
                "remappable": True,
            },
            material,
            issues,
        )


def _has_sqlite_sidecars(path):
    return any(
        Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")
    )


def _unlink_sqlite_with_sidecars(path: Path) -> None:
    path.unlink(missing_ok=True)
    for suffix in ("-wal", "-shm", "-journal"):
        Path(str(path) + suffix).unlink(missing_ok=True)


def _rewrite_caldav_db_refs(
    staging,
    db_path,
    record,
    target_ref,
    *,
    source_path=None,
    before_replace=None,
):
    """Atomically rewrite active CalDAV secret_ref rows in a staged SQLite DB copy."""
    from tldw_chatbook.DB.private_sqlite import (
        connect_private_sqlite,
        open_recovery_validation,
    )
    from tldw_chatbook.Utils.private_paths import open_private_binary

    from .sqlite_validation import _installed_owner, validate_candidate
    from .storage_sqlite_copies import _copy_staged_credential_file

    staging = Path(staging)
    db_path = _staged_path(staging, db_path)
    if _has_sqlite_sidecars(db_path):
        raise ValueError("credential_sidecar_unprocessed")
    installed = _installed_owner(CALENDAR_CALDAV_OWNER)
    row_ids: list[int] | None = None
    if source_path is not None:
        source_path = _staged_path(staging, source_path)
        if _has_sqlite_sidecars(source_path):
            raise ValueError("credential_sidecar_unprocessed")
        with open_recovery_validation(
            installed.owner_id, source_path, writable=False, with_restrictions=True
        ) as (source, _restrictions):
            row_ids = [
                row[0]
                for row in source.execute(
                    "SELECT id FROM external_calendar_accounts "
                    "WHERE secret_ref=? AND deleted_at IS NULL AND revoked_at IS NULL "
                    "ORDER BY id",
                    (record["username"],),
                )
            ]
        if not row_ids:
            raise ValueError("credential_reference_changed")
    destination = staging / (".credential-" + uuid4().hex + ".sqlite")
    try:
        if not _copy_staged_credential_file(db_path, destination):
            with open_private_binary(db_path) as opened:
                if not opened.result.verified_private:
                    raise ValueError("credential_staging_required")
                fd = os.open(
                    destination,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o600,
                )
                with os.fdopen(fd, "wb") as out_stream:
                    while chunk := opened.stream.read(1024 * 1024):
                        out_stream.write(chunk)
        with closing(
            connect_private_sqlite("recovery.credentials", destination, must_exist=True)
        ) as output:
            output.execute("PRAGMA trusted_schema=OFF")
            if row_ids is not None:
                for row_id in row_ids:
                    cursor = output.execute(
                        "UPDATE external_calendar_accounts SET secret_ref=? "
                        "WHERE id=? AND deleted_at IS NULL AND revoked_at IS NULL "
                        "AND secret_ref IN (?, ?)",
                        (
                            target_ref,
                            row_id,
                            record["username"],
                            RECOVERY_SETUP_REQUIRED,
                        ),
                    )
                    if cursor.rowcount != 1:
                        raise ValueError("credential_reference_changed")
            else:
                cursor = output.execute(
                    "UPDATE external_calendar_accounts SET secret_ref=? "
                    "WHERE secret_ref=? AND deleted_at IS NULL AND revoked_at IS NULL",
                    (target_ref, record["username"]),
                )
                if cursor.rowcount < 1:
                    raise ValueError("credential_reference_changed")
            output.commit()
            checkpoint = output.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if checkpoint is None or int(checkpoint[0]) != 0:
                raise ValueError("credential_reconstruction_failed")
            mode_row = output.execute("PRAGMA journal_mode=DELETE").fetchone()
            if mode_row is None or str(mode_row[0]).lower() != "delete":
                raise ValueError("credential_reconstruction_failed")
        if validate_candidate(installed, destination, Event(), migrate=False):
            raise ValueError("credential_reconstruction_failed")
        _staged_path(staging, db_path)
        if _has_sqlite_sidecars(db_path):
            raise ValueError("credential_sidecar_unprocessed")
        if _has_sqlite_sidecars(destination):
            raise ValueError("credential_reconstruction_failed")
        if before_replace is not None:
            before_replace()
        os.replace(destination, db_path)
    finally:
        _unlink_sqlite_with_sidecars(destination)


def _apply_caldav_remap(staging, record, target_ref, *, store=None):
    """Update a staged calendar.local DB copy and write its new keyring slot."""
    active_store = _credential_store() if store is None else store
    wrote_slot = False

    def _write_slot() -> None:
        nonlocal wrote_slot
        if _read_scope({**record, "username": target_ref}, active_store) is not None:
            raise ValueError("credential_scope_changed")
        active_store._keyring.set_password(
            CALENDAR_CALDAV_SERVICE, target_ref, record["value"]
        )
        wrote_slot = True

    try:
        _rewrite_caldav_db_refs(
            staging,
            Path(staging) / record["file"],
            record,
            target_ref,
            before_replace=_write_slot,
        )
    except Exception:
        if wrote_slot:
            try:
                active_store._keyring.delete_password(
                    CALENDAR_CALDAV_SERVICE, target_ref
                )
            except Exception:  # noqa: BLE001 - best-effort cleanup; preserve original error
                pass
        raise


def _citation_context_values(connection):
    rows = connection.execute(
        "SELECT context_name,fingerprint_key_id FROM rag_identity_context"
    ).fetchall()
    if (
        len(rows) != 1
        or rows[0][0] != "default"
        or not isinstance(rows[0][1], str)
        or not rows[0][1]
    ):
        raise ValueError("credential_context_unverified")
    return (rows[0][1],)


def _unused_citation_reference(connection, key_id):
    """Prove the exact default reference has no native fingerprint history."""
    from tldw_chatbook.DB.citation_fingerprint_policy import (
        fingerprint_bearing_rows_exist,
    )

    return key_id in _citation_context_values(
        connection
    ) and not fingerprint_bearing_rows_exist(connection)


def validate_citation_coverage(staging, payloads, records, *, _mobile_partition=None):
    """Reject omitted required citation material in qualified captured payloads.

    Payload paths come from installed inventory or verified archive declarations.
    Neither an archive record nor a caller flag can declare a key unused.
    The captured rows alone decide: this computer's keyring says nothing about
    the archive, and recovery mode may have none. Capture already read it.
    """
    from .sqlite_validation import _check, _open_installed_candidate

    if _mobile_partition is not None:
        from .mobile_consolidation_apply import _MobileCapturePartition

        if type(_mobile_partition) is not _MobileCapturePartition:
            raise ValueError("mobile_native_partition_required")
        _mobile_partition.check()
    owners = {
        rule.owner for rule in SQLITE_CREDENTIAL_COLUMNS if rule.kind == "citation"
    }
    known = {
        (row["file"], row.get("username"))
        for row in records
        if row["kind"] == "citation"
    }
    seen = set()
    for owner_id, path in payloads:
        if owner_id not in owners or path in seen:
            continue
        seen.add(path)
        path = _staged_path(staging, path)
        with _open_installed_candidate(owner_id, path) as (
            source,
            restrictions,
            installed,
        ):
            if _check(source, installed, installed.schema_policy(), restrictions)[0]:
                raise ValueError("unsupported_credential_schema")
            for key_id in _citation_context_values(source):
                if key_id == RECOVERY_SETUP_REQUIRED and _mobile_partition is not None:
                    raise ValueError("credential_material_excluded")
                if (
                    key_id == RECOVERY_SETUP_REQUIRED
                    or (path.relative_to(staging).as_posix(), key_id) in known
                ):
                    continue
                if not _unused_citation_reference(source, key_id):
                    raise ValueError("credential_material_missing")


def _rewrite_database(staging, path, owner_id, *, export=None, accounts=None):
    from tldw_chatbook.DB.private_sqlite import (
        connect_private_sqlite,
        open_recovery_validation,
    )

    from .sqlite_validation import (
        _canvas_schema_access,
        _check,
        _installed_owner,
        validate_candidate,
    )

    installed = _installed_owner(owner_id)
    policy = installed.schema_policy()
    rules = {
        (rule.table, rule.column): rule.kind
        for rule in SQLITE_CREDENTIAL_COLUMNS
        if rule.owner == owner_id
    }
    destination = staging / (".credential-" + uuid4().hex + ".sqlite")
    try:
        with open_recovery_validation(
            installed.owner_id, path, writable=False, with_restrictions=True
        ) as (source, restrictions):
            issues, version = _check(source, installed, policy, restrictions)
            if issues:
                raise ValueError("unsupported_credential_schema")
            if export is not None:
                material, coverage = export
                existing_tables = (
                    {
                        row[0]
                        for row in source.execute(
                            "SELECT name FROM sqlite_schema WHERE type='table'"
                        )
                    }
                    if owner_id == CALENDAR_CALDAV_OWNER
                    else set()
                )
                for (table, column), kind in rules.items():
                    if (
                        owner_id == CALENDAR_CALDAV_OWNER
                        and table not in existing_tables
                    ):
                        continue
                    if kind == "caldav":
                        _capture_caldav_records(
                            source,
                            path.relative_to(staging).as_posix(),
                            material,
                            coverage,
                            accounts,
                        )
                        continue
                    if kind == "citation":
                        _citation_context_values(source)
                    # Identifiers come only from the frozen installed policy.
                    for rowid, value in source.execute(
                        f'SELECT rowid,"{column}" FROM "{table}"'  # nosec B608 - installed policy identifiers only
                    ):
                        if kind == "personal_context":
                            _capture_profile_key(
                                source,
                                value,
                                path.relative_to(staging).as_posix(),
                                material,
                                coverage,
                            )
                        elif kind == "citation":
                            if not isinstance(value, str) or not value:
                                raise TypeError("unsupported_credential_format")
                            if value != RECOVERY_SETUP_REQUIRED:
                                _capture_record(
                                    {
                                        "kind": "citation",
                                        "file": path.relative_to(staging).as_posix(),
                                        "service": CITATION_SERVICE,
                                        "username": value,
                                        "remappable": False,
                                    },
                                    material,
                                    coverage,
                                    optional=_unused_citation_reference(source, value),
                                )
                        elif value and kind != "url":
                            decoded = json.loads(value)
                            if not isinstance(decoded, dict):
                                raise TypeError("unsupported_credential_format")
                            _capture_encrypted(
                                {table: {str(rowid): {column: decoded}}},
                                path.relative_to(staging).as_posix(),
                                material,
                                coverage,
                            )
                return
            actual_sql = tuple(
                row[0]
                for row in source.execute(
                    "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY type,name"
                )
            )
            schema = next(
                sql
                for known, sql in policy.schema_sql
                if known == version and sql == actual_sql
            )
            with closing(
                connect_private_sqlite("recovery.credentials", destination)
            ) as output:
                output.execute("PRAGMA trusted_schema=OFF")
                with _canvas_schema_access(output, schema):
                    output.execute("BEGIN")
                    tables = [
                        sql
                        for sql in schema
                        if sql.upper().startswith(
                            ("CREATE TABLE", "CREATE VIRTUAL TABLE")
                        )
                    ]
                    for sql in tables:
                        if (
                            output.execute(
                                "SELECT 1 FROM sqlite_schema WHERE sql=?", (sql,)
                            ).fetchone()
                            is None
                        ):
                            output.execute(sql)
                    layouts = {
                        row[1]: (row[2], row[4])
                        for row in source.execute("PRAGMA table_list")
                    }
                    names = [
                        row[0]
                        for row in source.execute(
                            "SELECT name FROM sqlite_schema WHERE type='table' ORDER BY name='sqlite_sequence',name"
                        )
                    ]

                    def quote(name):
                        return '"' + name.replace('"', '""') + '"'

                    for name in names:
                        kind, without_rowid = layouts[name]
                        if kind == "virtual":
                            continue
                        columns = [
                            row[1]
                            for row in source.execute(
                                f"PRAGMA table_xinfo({quote(name)})"
                            )
                            if row[6] == 0
                        ]
                        # Explicit rowid copy preserves external-content FTS and any
                        # semantic hidden row identities. Do not blindly VACUUM.
                        copied = columns if without_rowid else ["rowid", *columns]
                        selectors = ",".join(quote(column) for column in copied)
                        output.execute(f"DELETE FROM {quote(name)}")  # nosec B608 - exact validated installed catalog
                        for row in source.execute(
                            f"SELECT {selectors} FROM {quote(name)}"  # nosec B608 - exact validated installed catalog
                        ):
                            values = tuple(
                                _sanitize_column(value, rules[(name, column)])
                                if (name, column) in rules
                                else value
                                for column, value in zip(copied, row)
                            )
                            output.execute(
                                f"INSERT INTO {quote(name)} ({selectors}) VALUES ({','.join('?' for _ in values)})",  # nosec B608 - validated identifiers, bound row values
                                values,
                            )
                    for sql in schema:
                        if sql not in tables:
                            output.execute(sql)
                    output.execute(
                        f"PRAGMA user_version={source.execute('PRAGMA user_version').fetchone()[0]}"
                    )
                    output.commit()
        if validate_candidate(installed, destination, Event(), migrate=False):
            raise ValueError("credential_reconstruction_failed")
        _staged_path(staging, path)
        os.replace(destination, path)
    finally:
        destination.unlink(missing_ok=True)


def _rag_definition_kind(relative):
    """Match retained paths emitted by config_profiles and pipeline_loader."""
    if relative is None:
        return None
    path = Path(relative)
    if len(path.parts) == 1:
        if path.name == "rag_pipelines.toml":
            return "pipeline"
        if path.name in {"custom_profiles.json", "custom_profiles.json.migrated"}:
            return "legacy"
        if path.suffix == ".json":
            return "profile"
    if (
        len(path.parts) == 3
        and path.parts[0] == "experiments"
        and path.name in {"config.json", "results.json"}
    ):
        return "experiment_" + path.stem
    return None


def _rag_definition_valid(kind, data):
    """Recognize installed serialization shapes without importing RAG runtime.

    Experiment query/metric fields are historical content, not configuration.
    Their shape is checked here so they can be retained without a secret walk.
    """
    if not isinstance(data, dict):
        return False
    if kind == "profile":
        return isinstance(data.get("rag_config"), dict) and all(
            data.get(key) is None or isinstance(data[key], dict)
            for key in ("reranking_config", "processing_config")
        )
    if kind == "legacy":
        return isinstance(data.get("profiles"), list) and all(
            _rag_definition_valid("profile", profile) for profile in data["profiles"]
        )
    if kind == "pipeline":
        return (
            set(data)
            <= {
                "global",
                "middleware",
                "pipelines",
                "ab_tests",
                "templates",
                "validation",
            }
            and isinstance(data.get("pipelines"), dict)
            and isinstance(data.get("global", {}), dict)
            and all(
                isinstance(data.get(key, {}), dict)
                for key in ("ab_tests", "templates", "validation")
            )
            and all(isinstance(row, dict) for row in data["pipelines"].values())
            and isinstance(data.get("middleware", {}), dict)
            and all(
                isinstance(row, dict) and isinstance(row.get("config", {}), dict)
                for row in data.get("middleware", {}).values()
            )
        )
    if kind == "experiment_config":
        strings = ("experiment_id", "name", "description", "control_profile")
        flags = ("enable_ab_testing", "track_metrics", "save_results")
        lists = ("test_profiles", "metrics_to_track")
        return (
            set(data) == {*strings, *flags, *lists, "traffic_split", "results_dir"}
            and all(isinstance(data[key], str) for key in strings)
            and all(type(data[key]) is bool for key in flags)
            and all(
                isinstance(data[key], list)
                and all(isinstance(value, str) for value in data[key])
                for key in lists
            )
            and isinstance(data["traffic_split"], dict)
            and all(
                type(value) in (int, float) for value in data["traffic_split"].values()
            )
            and (data["results_dir"] is None or isinstance(data["results_dir"], str))
        )
    if kind == "experiment_results":
        summary = data.get("summary")
        results = data.get("detailed_results")
        return (
            set(data) == {"summary", "detailed_results", "completed_at"}
            and isinstance(data["completed_at"], str)
            and isinstance(summary, dict)
            and set(summary) == {"experiment_id", "name", "total_queries", "profiles"}
            and isinstance(summary["experiment_id"], str)
            and isinstance(summary["name"], str)
            and type(summary["total_queries"]) is int
            and isinstance(summary["profiles"], dict)
            and all(
                isinstance(row, dict)
                and set(row) == {"query_count", "metrics"}
                and type(row["query_count"]) is int
                and isinstance(row["metrics"], dict)
                for row in summary["profiles"].values()
            )
            and isinstance(results, list)
            and all(
                isinstance(row, dict)
                and set(row) == {"timestamp", "profile", "query", "metrics"}
                and type(row["timestamp"]) in (int, float)
                and isinstance(row["profile"], str)
                and isinstance(row["query"], str)
                and isinstance(row["metrics"], dict)
                for row in results
            )
        )
    return False


def _rag_config_sections(kind, data):
    """Yield only component configuration, with its real document location.

    Profile/pipeline names, descriptions, tags and function identifiers remain
    inert metadata even when their literal text resembles encrypted values.
    """

    def fields(row, prefix, names):
        if not isinstance(row, dict):
            raise TypeError("unsupported_credential_format")
        for name in names:
            if row.get(name) is not None:
                if not isinstance(row[name], dict):
                    raise ValueError("unsupported_credential_format")
                yield row, name, prefix + (name,)

    def steps(rows, prefix):
        if len(prefix) > 64 or not isinstance(rows, list):
            raise ValueError("unsupported_credential_format")
        for index, row in enumerate(rows):
            location = prefix + (index,)
            yield from fields(row, location, ("config",))
            for name in ("functions", "if_true", "if_false"):
                if name in row:
                    yield from steps(row[name], location + (name,))

    components = ("rag_config", "reranking_config", "processing_config")
    if kind == "profile":
        yield from fields(data, (), components)
    elif kind == "legacy":
        for index, profile in enumerate(data["profiles"]):
            yield from fields(profile, ("profiles", index), components)
    elif kind == "pipeline":
        yield from fields(data, (), ("global",))
        for collection in ("pipelines", "templates"):
            for name, row in data.get(collection, {}).items():
                prefix = (collection, name)
                yield from fields(row, prefix, ("parameters",))
                if "steps" in row:
                    yield from steps(row["steps"], prefix + ("steps",))
        for name, row in data.get("middleware", {}).items():
            yield from fields(row, ("middleware", name), ("config",))


def process_credentials(
    staging: Path,
    inventory: Inventory,
    *,
    mode: Literal["exclude", "include", "rollback"],
    encrypted: bool,
    profile_scopes: Mapping[str, str | None] | None = None,
    calendar_accounts: list[tuple] | None = None,
) -> tuple[str, ...]:
    """Process a rebound staging inventory; report unsupported coverage honestly.

    ``calendar_accounts`` collects the calendar account rows for Review's labels.
    """
    if mode in {"include", "rollback"} and not encrypted:
        raise ValueError("credentials_require_encryption")
    if mode not in {"include", "rollback", "exclude"}:
        raise ValueError("invalid_credential_mode")
    try:
        staging = Path(staging)
        if (staging / _MATERIAL).exists():
            raise ValueError("credential_material_already_present")
        candidates = []
        issues = []
        for item in inventory.items:
            if (
                mode != "exclude"
                and item.status == "included"
                and item.owner == "skills"
                and item.metadata
                and item.metadata.kind == "file"
                and Path(item.metadata.relative_path).parts[:1] == ("trust",)
            ):
                # These disk files contain historical trust metadata/skill content,
                # not the derived keys held only in the optional keyring cache.
                # Including credentials must disclose that cache's omission.
                issues.append(
                    "credential_skill_trust_manual_unlock_required:" + item.logical_id
                )
            if (
                mode != "exclude"
                and item.status == "included"
                and item.owner == PERSONAL_CONTEXT_OWNER
            ):
                # Device-bound link keys stay in this device's keyring (decision 5).
                issues.append(
                    "credential_personal_context_link_keys_excluded:" + item.logical_id
                )

        sqlite_owners = {rule.owner for rule in SQLITE_CREDENTIAL_COLUMNS}
        for item in inventory.items:
            if (
                item.status != "included"
                or item.owner
                not in CONFIG_OWNERS
                | JSON_CONNECTION_OWNERS
                | sqlite_owners
                | {"rag.definitions"}
            ):
                continue
            if item.owner == "rag.definitions":
                relative = item.metadata.relative_path if item.metadata else None
                if _rag_definition_kind(relative) is None:
                    issues.append(
                        "credential_rag_definition_format_unsupported:"
                        + item.logical_id
                    )
                    continue
            path = _staged_path(staging, item.path)
            if any(
                Path(str(path) + suffix).exists()
                for suffix in ("-wal", "-shm", "-journal")
            ):
                raise ValueError("credential_sidecar_unprocessed")
            candidates.append((item, path))
        seen = set()
        material = []
        for item, path in candidates:
            if path in seen:
                continue
            seen.add(path)
            if item.owner in sqlite_owners:
                if mode == "exclude" and item.owner == PERSONAL_CONTEXT_OWNER:
                    continue  # Its reference names an account, not a secret: kept.
                if mode == "exclude":
                    _rewrite_database(staging, path, item.owner)
                else:
                    _rewrite_database(
                        staging,
                        path,
                        item.owner,
                        export=(material, issues),
                        accounts=calendar_accounts,
                    )
                continue
            try:
                rag_kind = (
                    _rag_definition_kind(item.metadata.relative_path)
                    if item.owner == "rag.definitions"
                    else None
                )
                is_toml = item.owner in CONFIG_OWNERS or rag_kind == "pipeline"
                data = (
                    tomllib.loads(_read(path).decode())
                    if is_toml
                    else json.loads(_read(path))
                )
            except (ValueError, UnicodeError):
                if mode != "rollback":
                    raise
                issues.append("credential_format_unreadable")
                continue
            if rag_kind and not _rag_definition_valid(rag_kind, data):
                issues.append(
                    "credential_rag_definition_format_unsupported:" + item.logical_id
                )
                continue
            if rag_kind in {"experiment_config", "experiment_results"}:
                continue  # Historical content has no installed managed-secret fields.
            if rag_kind:
                try:
                    sections = tuple(_rag_config_sections(rag_kind, data))
                except (ValueError, TypeError):
                    issues.append(
                        "credential_rag_definition_format_unsupported:"
                        + item.logical_id
                    )
                    continue
                for row, key, prefix in sections:
                    if mode == "exclude":
                        row[key] = sanitize_config(row[key])
                    else:
                        _capture_encrypted(
                            row[key],
                            path.relative_to(staging).as_posix(),
                            material,
                            issues,
                            prefix=prefix,
                        )
                if mode == "exclude":
                    _write(path, toml.dumps(data) if is_toml else json.dumps(data))
                continue
            if mode == "exclude":
                if item.owner in CONFIG_OWNERS:
                    # These resolvers consult their fixed slots even when a
                    # backend subsection is absent from the source config.
                    if not isinstance(data, dict):
                        raise TypeError("unsupported_credential_format")
                    for section, _service, _backends in GENERATION_KEYRINGS:
                        data.setdefault(section, {})
                sanitized = (
                    sanitize_config(data)
                    if item.owner in CONFIG_OWNERS
                    else _sanitize_connections(item.owner, data)
                )
                _write(
                    path,
                    toml.dumps(sanitized) if is_toml else json.dumps(sanitized),
                )
            else:
                if item.owner == "mcp.local":
                    try:
                        _sanitize_connections(item.owner, data)
                    except (ValueError, TypeError):
                        issues.append("credential_connection_format_unsupported")
                profile_id = (
                    profile_scopes[item.logical_id.split(":")[1]]
                    if profile_scopes is not None
                    else None
                )
                _capture_owned(
                    item.owner, path, data, staging, material, issues, profile_id
                )
        if mode != "exclude":
            encoded = json.dumps(
                {"version": 1, "mode": mode, "records": material}, ensure_ascii=False
            )
            if len(encoded.encode()) > _MAX_BYTES:
                raise ValueError("credential_resource_limit")
            _write(staging / _MATERIAL, encoded)
        return tuple(issues)
    except (OSError, ValueError, TypeError, sqlite3.Error):
        return ("credential_processing_unavailable",)


def _validate_caldav_target_ref(record, plan) -> None:
    if (
        not record["remappable"]
        or not isinstance(plan, dict)
        or set(plan) != {"action", "target_ref", "expected", "material"}
    ):
        raise ValueError("credential_scope_changed")
    target_ref = plan.get("target_ref")
    if plan.get("action") == "reuse":
        if target_ref != record["username"]:
            raise ValueError("credential_scope_changed")
    elif plan.get("action") == "create":
        if not isinstance(target_ref, str) or not re.fullmatch(
            r"caldav:recovery_[0-9a-f]{32}", target_ref
        ):
            raise ValueError("credential_scope_changed")
    else:
        raise ValueError("credential_scope_changed")


def replacement_credential_records(staging: Path, scope_map: Mapping[str, str]):
    """Validate private immutable material against a fresh local scope plan."""
    records = {
        record["id"]: record
        for record in _material(staging)
        if record["status"] == "captured"
    }
    if set(records) != set(scope_map):
        raise ValueError("credential_scope_changed")
    for key, record in records.items():
        plan = json.loads(scope_map[key])
        if plan.get("material") != _fingerprint(record):
            raise ValueError("credential_scope_changed")
        if plan.get("action") == "retain":
            if set(plan) != {"action", "material"}:
                raise ValueError("credential_scope_changed")
        elif record["kind"] == "caldav":
            _validate_caldav_target_ref(record, plan)
        elif (
            set(plan)
            not in (
                {"action", "purpose", "expected", "material"},
                {"action", "purpose", "expected", "material", "profile_id"},
            )
            or plan.get("action") != "create"
            or record["kind"] != "server"
            or not record["remappable"]
            or not re.fullmatch(
                "recovery_[0-9a-f]{32}_" + re.escape(record["purpose"]),
                plan.get("purpose", ""),
            )
        ):
            raise ValueError("credential_scope_changed")
    return records


def remap_credential_copies(
    staging: Path, scope_map: Mapping[str, str], copies: Mapping[str, Path]
) -> None:
    """Rewrite private publication copies only; do not touch values or originals."""
    for key, record in replacement_credential_records(staging, scope_map).items():
        plan = json.loads(scope_map[key])
        if plan["action"] in {"retain", "reuse"}:
            continue
        path = _staged_path(staging, copies[record["file"]])
        if path == Path(staging) / record["file"]:
            raise ValueError("credential_original_mutation")
        if record["kind"] == "caldav":
            _rewrite_caldav_db_refs(
                staging,
                path,
                record,
                plan["target_ref"],
                source_path=Path(staging) / record["file"],
            )
            continue
        _remap_server_reference(path, record, plan["purpose"])


def _remap_server_reference(path, record, purpose):
    """Rewrite only a supported server reference in an owned private copy."""
    data = json.loads(_read(path))
    matches = [
        target
        for target in _targets(data)
        if target["server_id"] == record["server_id"]
    ]
    if not matches:
        raise ValueError("credential_reference_changed")
    for target in matches:
        target["auth_reference"] = "keyring:" + purpose
    _write(path, json.dumps(data))


def check_replacement_credential(record, plan, *, allow_existing=False) -> None:
    """Recheck current shared and new scopes, redacting backend failures.

    Once a journaled intent (``allow_existing``) has put its value in the new scope,
    the restored data uses only that one, so a later change to the shared scope must
    not stop the restore or its Finish (TASK-48347).
    """
    if plan["action"] == "retain":
        return
    try:
        store = _credential_store()
        if record["kind"] == "caldav":
            _validate_caldav_target_ref(record, plan)
            shared = record
            target = {**record, "username": plan["target_ref"]}
        else:
            shared = _planned_record(record, plan)
            target = {**shared, "purpose": plan["purpose"]}
        if plan["action"] == "create":
            occupied = _read_scope(target, store)
            if occupied is not None:
                if allow_existing and occupied == record["value"]:
                    return
                raise ValueError("credential_scope_changed")
        current = _read_scope(shared, store)
        if _fingerprint(current) != plan["expected"] or (
            plan["action"] == "reuse" and current != record["value"]
        ):
            raise ValueError("credential_scope_changed")
    except Exception:  # noqa: BLE001 - backend errors can include secret values
        raise ValueError("credential_scope_changed") from None


def apply_replacement_credential(record, plan) -> dict[str, str]:
    """Apply/recheck one durably intended fresh scope, never a shared value."""

    check_replacement_credential(record, plan, allow_existing=True)
    if plan["action"] == "retain":
        return {
            "record_id": record["id"],
            "action": "retain",
            "purpose": "",
            "value_digest": "",
        }
    if record["kind"] == "caldav":
        target_ref = plan["target_ref"]
        try:
            store = _credential_store()
            if plan["action"] == "create":
                actual = _read_scope({**record, "username": target_ref}, store)
                if actual is None:
                    store._keyring.set_password(
                        CALENDAR_CALDAV_SERVICE, target_ref, record["value"]
                    )
                    actual = _read_scope({**record, "username": target_ref}, store)
            else:
                actual = _read_scope(record, store)
            if actual != record["value"]:
                raise ValueError("credential_scope_changed")
        except Exception:  # noqa: BLE001 - backend errors can include secret values
            raise ValueError("credential_scope_apply_unavailable") from None
        return {
            "record_id": record["id"],
            "action": plan["action"],
            "purpose": target_ref,
            "value_digest": _fingerprint(actual),
        }
    try:
        store = _credential_store()
        scope = _server_scope(_planned_record(record, plan), plan["purpose"])
        if store.get_scoped_secret(scope) is None:
            store.set_recovery_secret_if_absent(scope, record["value"])
        actual = store.get_scoped_secret(scope)
        if actual != record["value"]:
            raise ValueError("credential_scope_changed")
    except Exception:  # noqa: BLE001 - backend errors can include secret values
        raise ValueError("credential_scope_apply_unavailable") from None
    return {
        "record_id": record["id"],
        "action": "create",
        "purpose": plan["purpose"],
        "value_digest": _fingerprint(actual),
    }


def verify_replacement_credential(record, plan) -> dict[str, str]:
    """Read back a previously applied scope without recreating a missing value."""
    check_replacement_credential(record, plan, allow_existing=True)
    if plan["action"] == "retain":
        return {
            "record_id": record["id"],
            "action": "retain",
            "purpose": "",
            "value_digest": "",
        }
    if record["kind"] == "caldav":
        target_ref = plan["target_ref"]
        try:
            value = _read_scope(
                {**record, "username": target_ref}, _credential_store()
            )
        except Exception:  # noqa: BLE001 - backend errors can include secret values
            raise ValueError("credential_scope_apply_unavailable") from None
        if value != record["value"]:
            raise ValueError("credential_scope_changed")
        return {
            "record_id": record["id"],
            "action": plan["action"],
            "purpose": target_ref,
            "value_digest": _fingerprint(value),
        }
    try:
        value = _read_scope(
            {**_planned_record(record, plan), "purpose": plan["purpose"]},
            _credential_store(),
        )
    except Exception:  # noqa: BLE001 - backend errors can include secret values
        raise ValueError("credential_scope_apply_unavailable") from None
    if value != record["value"]:
        raise ValueError("credential_scope_changed")
    return {
        "record_id": record["id"],
        "action": "create",
        "purpose": plan["purpose"],
        "value_digest": _fingerprint(value),
    }


def plan_rollback_credential(record):
    """Plan an absent fresh destination from an authenticated remappable value."""
    if (
        record["kind"] not in {"server", "caldav"}
        or not record["remappable"]
        or record["status"] != "captured"
    ):
        raise ValueError("rollback_credential_scope_changed")
    if record["kind"] == "caldav":
        purpose = f"caldav:recovery_{uuid4().hex}"
        try:
            if (
                _read_scope({**record, "username": purpose}, _credential_store())
                is not None
            ):
                raise ValueError("credential_scope_collision")
        except Exception:  # noqa: BLE001 - backend errors may contain secret values
            raise ValueError("rollback_credential_store_unavailable") from None
        return {
            "purpose": purpose,
            "material_digest": _fingerprint(record),
            "value_digest": _fingerprint(record["value"]),
        }
    purpose = "recovery_" + uuid4().hex + "_" + record["purpose"]
    try:
        if _read_scope({**record, "purpose": purpose}, _credential_store()) is not None:
            raise ValueError("credential_scope_collision")
    except Exception:  # noqa: BLE001 - backend errors may contain secret values
        raise ValueError("rollback_credential_store_unavailable") from None
    return {
        "purpose": purpose,
        "material_digest": _fingerprint(record),
        "value_digest": _fingerprint(record["value"]),
    }


def verify_rollback_credential(record, plan, *, apply=False):
    """Check/create only the intended fresh scope; never read or mutate the old scope."""

    if (
        record["kind"] not in {"server", "caldav"}
        or not record["remappable"]
        or record["status"] != "captured"
        or plan["material_digest"] != _fingerprint(record)
        or plan["value_digest"] != _fingerprint(record["value"])
    ):
        raise ValueError("rollback_credential_plan_invalid")
    if record["kind"] == "caldav":
        if not re.fullmatch(r"caldav:recovery_[0-9a-f]{32}", plan["purpose"]):
            raise ValueError("rollback_credential_plan_invalid")
        try:
            store = _credential_store()
            value = _read_scope({**record, "username": plan["purpose"]}, store)
            if value is None and apply:
                store._keyring.set_password(
                    CALENDAR_CALDAV_SERVICE, plan["purpose"], record["value"]
                )
                value = _read_scope({**record, "username": plan["purpose"]}, store)
            if value != record["value"]:
                raise ValueError("rollback_credential_value_changed")
        except Exception:  # noqa: BLE001 - backend errors may contain secret values
            raise ValueError("rollback_credential_value_changed") from None
        return {"purpose": plan["purpose"], "value_digest": _fingerprint(value)}
    if not re.fullmatch(
        "recovery_[0-9a-f]{32}_" + re.escape(record["purpose"]), plan["purpose"]
    ):
        raise ValueError("rollback_credential_plan_invalid")
    try:
        store = _credential_store()
        scope = _server_scope(record, plan["purpose"])
        value = store.get_scoped_secret(scope)
        if value is None and apply:
            store.set_recovery_secret_if_absent(scope, record["value"])
            value = store.get_scoped_secret(scope)
        if value != record["value"]:
            raise ValueError("rollback_credential_value_changed")
    except Exception:  # noqa: BLE001 - backend errors may contain secret values
        raise ValueError("rollback_credential_value_changed") from None
    return {"purpose": plan["purpose"], "value_digest": _fingerprint(value)}
