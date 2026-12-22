"""Layered org-managed configuration overlay and signed tldw_server policy bootstrap (TASK-48313, ADR-428)."""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import os
from pathlib import Path, PureWindowsPath
import stat
import sys
import tempfile
import time
import tomllib
from typing import Any


class ManagedPolicyError(RuntimeError):
    """Base error for org-managed configuration policy failures."""


class ManagedPolicySecurityError(ManagedPolicyError):
    """Raised when a managed policy file fails permission, symlink, or signature checks."""


class ManagedPolicyLockedError(PermissionError):
    """Raised when a user edit attempts to modify an organization-locked key."""


@dataclass(frozen=True, slots=True)
class ManagedPolicyOverlay:
    """Parsed org-managed defaults and locked security floors."""

    defaults: dict[str, Any] = field(default_factory=dict)
    locked: dict[str, Any] = field(default_factory=dict)
    organization_name: str = ""
    policy_version: str = ""
    source_path: str = ""

    @property
    def attribution(self) -> str:
        if self.organization_name.strip():
            return f"Managed by {self.organization_name.strip()}"
        return "Managed by organization"


@dataclass(frozen=True, slots=True)
class LayeredConfigResolution:
    """Resolved 6-layer configuration plus locked-key metadata for Settings UI."""

    effective: dict[str, Any]
    locked_paths: frozenset[str]
    attribution_by_path: dict[str, str]

    def is_locked(self, dotted_key: str) -> bool:
        key = str(dotted_key or "").strip()
        if not key:
            return False
        if key in self.locked_paths:
            return True
        prefix = f"{key}."
        for locked in self.locked_paths:
            if locked.startswith(prefix) or key.startswith(f"{locked}."):
                return True
        return False

    def attribution_for(self, dotted_key: str) -> str | None:
        key = str(dotted_key or "").strip()
        if not key:
            return None
        if key in self.attribution_by_path:
            return self.attribution_by_path[key]
        prefix = f"{key}."
        for locked, label in self.attribution_by_path.items():
            if locked.startswith(prefix) or key.startswith(f"{locked}."):
                return label
        return None

    def reject_locked_user_edit(self, dotted_key: str) -> None:
        if self.is_locked(dotted_key):
            label = self.attribution_for(dotted_key) or "Managed by organization"
            raise ManagedPolicyLockedError(
                f"Setting {dotted_key!r} is locked ({label}) and cannot be modified."
            )


def default_managed_policy_path(
    *,
    platform_name: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path | PureWindowsPath:
    """Return the OS-standard read-only managed policy file path."""
    plat = sys.platform if platform_name is None else platform_name
    env = os.environ if environ is None else environ
    if plat == "win32":
        program_data = str(env.get("ProgramData") or env.get("PROGRAMDATA") or r"C:\ProgramData").strip()
        if sys.platform == "win32":
            return Path(program_data) / "tldw_cli" / "managed.toml"
        return PureWindowsPath(program_data) / "tldw_cli" / "managed.toml"
    return Path("/etc/tldw_cli/managed.toml")


def _read_verified_policy_text(path: Path, *, max_bytes: int = 512 * 1024) -> str:
    """Open via ``O_NOFOLLOW`` and validate ``fstat`` permissions to avoid TOCTOU."""
    if path.is_symlink():
        raise ManagedPolicySecurityError(
            f"Refusing symlinked managed policy file: {path}"
        )
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise ManagedPolicySecurityError(
            f"Cannot safely open managed policy file {path}: {exc}"
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ManagedPolicySecurityError(
                f"Managed policy path is not a regular file: {path}"
            )
        if os.name == "posix" and (st.st_mode & (stat.S_IWOTH | stat.S_IWGRP)):
            raise ManagedPolicySecurityError(
                f"Refusing group/world-writable managed policy file ({oct(st.st_mode & 0o777)}): {path}"
            )
        if st.st_size > max_bytes:
            raise ManagedPolicySecurityError(
                f"Managed policy file exceeds {max_bytes} bytes: {path}"
            )
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            piece = os.read(fd, min(8192, remaining))
            if not piece:
                break
            chunks.append(piece)
            remaining -= len(piece)
        raw = b"".join(chunks)
    finally:
        os.close(fd)
    if len(raw) > max_bytes:
        raise ManagedPolicySecurityError(
            f"Managed policy file exceeds {max_bytes} bytes: {path}"
        )
    return raw.decode("utf-8")


def _parse_policy_mapping(
    raw: Mapping[str, Any], *, source_path: str = ""
) -> ManagedPolicyOverlay:
    defaults = raw.get("defaults")
    locked = raw.get("locked")
    org = raw.get("organization")
    org_name = ""
    policy_ver = ""
    if isinstance(org, Mapping):
        org_name = str(org.get("name") or "").strip()
        policy_ver = str(org.get("policy_version") or "").strip()
    return ManagedPolicyOverlay(
        defaults=dict(defaults) if isinstance(defaults, Mapping) else {},
        locked=dict(locked) if isinstance(locked, Mapping) else {},
        organization_name=org_name,
        policy_version=policy_ver,
        source_path=source_path,
    )


def load_managed_policy_file(path: Path | str) -> ManagedPolicyOverlay | None:
    """Load and validate an org-managed TOML policy file, returning None if absent."""
    target = Path(path)
    if not target.exists() and not target.is_symlink():
        return None
    text = _read_verified_policy_text(target)
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ManagedPolicyError(f"Invalid managed policy TOML at {target}: {exc}") from exc
    return _parse_policy_mapping(raw, source_path=str(target))


def _deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(base))
    for k, v in overlay.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(dict(v)) if isinstance(v, Mapping) else copy.deepcopy(v)
    return out


def _flatten_leaf_paths(mapping: Mapping[str, Any], prefix: str = "") -> set[str]:
    paths: set[str] = set()
    for key, value in mapping.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping) and value:
            paths.update(_flatten_leaf_paths(value, dotted))
        else:
            paths.add(dotted)
    return paths


def resolve_layered_config(
    *,
    builtin_defaults: Mapping[str, Any],
    user_config: Mapping[str, Any] | None = None,
    managed_policy: ManagedPolicyOverlay | None = None,
    env_overrides: Mapping[str, Any] | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
) -> LayeredConfigResolution:
    """Evaluate ADR-428 precedence: Org Locked (immutable floor) > CLI > env > user > Org Defaults > built-in."""
    effective: dict[str, Any] = _deep_merge({}, builtin_defaults)
    locked_paths: set[str] = set()
    attribution_by_path: dict[str, str] = {}

    if managed_policy is not None and managed_policy.defaults:
        effective = _deep_merge(effective, managed_policy.defaults)
    if isinstance(user_config, Mapping) and user_config:
        effective = _deep_merge(effective, user_config)
    if env_overrides:
        effective = _deep_merge(effective, env_overrides)
    if cli_overrides:
        effective = _deep_merge(effective, cli_overrides)
    if managed_policy is not None and managed_policy.locked:
        effective = _deep_merge(effective, managed_policy.locked)
        locked_paths = _flatten_leaf_paths(managed_policy.locked)
        for path in locked_paths:
            attribution_by_path[path] = managed_policy.attribution

    return LayeredConfigResolution(
        effective=effective,
        locked_paths=frozenset(locked_paths),
        attribution_by_path=attribution_by_path,
    )


def apply_runtime_managed_policy_overlay(
    builtin_defaults: Mapping[str, Any],
    user_config: Mapping[str, Any] | None = None,
    *,
    policy_path: Path | str | None = None,
) -> dict[str, Any]:
    """Merge built-in defaults, user config, and the OS managed policy file.

    Supports both ``(builtin_defaults, user_config)`` (full ADR-428 layered
    precedence) and single-argument ``(config_data,)`` for backwards
    compatibility. Security errors (symlinks, group/world-writable managed
    policy files, malformed policy structure) fail closed and propagate.
    """
    if user_config is None:
        base: Mapping[str, Any] = {}
        usr: Mapping[str, Any] = builtin_defaults
    else:
        base = builtin_defaults
        usr = user_config
    target = (
        Path(policy_path)
        if policy_path is not None
        else Path(str(default_managed_policy_path()))
    )
    overlay = load_managed_policy_file(target)
    if overlay is None:
        return _deep_merge(_deep_merge({}, base), usr)
    resolved = resolve_layered_config(
        builtin_defaults=base,
        user_config=usr,
        managed_policy=overlay,
    )
    return resolved.effective


def sign_policy_snapshot(payload_bytes: bytes, *, hmac_key: bytes) -> str:
    """Compute hex HMAC-SHA256 signature for a ``tldw_server`` policy snapshot."""
    return hmac.new(hmac_key, payload_bytes, hashlib.sha256).hexdigest()


def verify_signed_policy_snapshot(
    payload_bytes: bytes,
    signature_hex: str,
    *,
    hmac_key: bytes,
    source_path: str = "tldw_server:signed_policy",
    now: float | None = None,
    expected_server_id: str | None = None,
) -> ManagedPolicyOverlay:
    """Verify HMAC-SHA256 signature, optional expiry/server_id, and parse policy overlay."""
    expected = sign_policy_snapshot(payload_bytes, hmac_key=hmac_key)
    if not isinstance(signature_hex, str) or not hmac.compare_digest(
        expected.lower(), signature_hex.strip().lower()
    ):
        raise ManagedPolicySecurityError(
            "Signed tldw_server policy snapshot signature verification failed"
        )
    try:
        raw = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManagedPolicyError(f"Malformed signed policy snapshot JSON: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ManagedPolicyError("Signed policy snapshot must be a JSON object")
    expires_at = raw.get("expires_at")
    if expires_at is not None:
        if (
            isinstance(expires_at, bool)
            or not isinstance(expires_at, (int, float))
            or not math.isfinite(expires_at)
        ):
            raise ManagedPolicySecurityError(
                "Signed tldw_server policy snapshot has invalid expires_at"
            )
        ts = time.time() if now is None else float(now)
        if ts >= float(expires_at):
            raise ManagedPolicySecurityError(
                "Signed tldw_server policy snapshot has expired"
            )
    if expected_server_id is not None:
        snap_server = str(raw.get("server_id") or "").strip()
        if snap_server != expected_server_id.strip():
            raise ManagedPolicySecurityError(
                f"Signed policy snapshot server_id mismatch ({snap_server!r} != {expected_server_id!r})"
            )
    return _parse_policy_mapping(raw, source_path=source_path)


def cache_verified_policy_snapshot(
    cache_path: Path,
    payload_bytes: bytes,
    signature_hex: str,
    *,
    hmac_key: bytes,
) -> ManagedPolicyOverlay:
    """Verify and atomically cache a signed ``tldw_server`` policy snapshot for offline continuity."""
    overlay = verify_signed_policy_snapshot(
        payload_bytes, signature_hex, hmac_key=hmac_key, source_path=str(cache_path)
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    envelope = json.dumps(
        {
            "signature": signature_hex.strip(),
            "payload": payload_bytes.decode("utf-8"),
        },
        sort_keys=True,
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(cache_path.parent),
        prefix=f".{cache_path.name}.",
        suffix=".tmp",
    )
    tmp = Path(tmp_name)
    try:
        if os.name == "posix":
            os.fchmod(fd, 0o600)
        view = memoryview(envelope)
        total_written = 0
        while total_written < len(view):
            written = os.write(fd, view[total_written:])
            if written <= 0:
                raise OSError("short write while caching signed policy snapshot")
            total_written += written
    except BaseException:
        os.close(fd)
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    os.close(fd)
    os.replace(tmp, cache_path)
    return overlay


def load_cached_policy_snapshot(
    cache_path: Path,
    *,
    hmac_key: bytes,
    now: float | None = None,
    expected_server_id: str | None = None,
) -> ManagedPolicyOverlay | None:
    """Load and re-verify a cached signed policy snapshot (fails closed on tampering/symlinks)."""
    if not cache_path.exists() and not cache_path.is_symlink():
        return None
    text = _read_verified_policy_text(cache_path)
    try:
        envelope = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ManagedPolicySecurityError(f"Corrupt cached policy snapshot: {exc}") from exc
    if (
        not isinstance(envelope, Mapping)
        or not isinstance(envelope.get("payload"), str)
        or not isinstance(envelope.get("signature"), str)
    ):
        raise ManagedPolicySecurityError("Invalid cached policy snapshot envelope")
    return verify_signed_policy_snapshot(
        envelope["payload"].encode("utf-8"),
        envelope["signature"],
        hmac_key=hmac_key,
        source_path=str(cache_path),
        now=now,
        expected_server_id=expected_server_id,
    )


__all__ = [
    "LayeredConfigResolution",
    "ManagedPolicyError",
    "ManagedPolicyLockedError",
    "ManagedPolicyOverlay",
    "ManagedPolicySecurityError",
    "apply_runtime_managed_policy_overlay",
    "cache_verified_policy_snapshot",
    "default_managed_policy_path",
    "load_cached_policy_snapshot",
    "load_managed_policy_file",
    "resolve_layered_config",
    "sign_policy_snapshot",
    "verify_signed_policy_snapshot",
]
