"""Private local approval stamp lifetime and best-effort remembering (ADR235/300)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator


@contextmanager
def local_stamp_scope(provider: Any, run_id: str) -> Iterator[None]:
    """Snapshot/restore ``run_id``'s stamps around a nested sub-agent run.

    Clears ``run_id``'s slice on entry -- a deliberate divergence from
    a pure snapshot, preserved from the pre-Task-5 version: a nested
    run that somehow reused this run id would start stamp-less and
    re-check permissions itself. The run's stamps are restored on exit,
    even on exception; other runs' slices are untouched in both
    directions.

    Per-run keying is the real protection now (a child stamps under
    its OWN run id and never sees this one's), and it is the only one
    that holds once children run concurrently -- snapshot/restore is
    sound only for a strictly nested inline child.

    Args:
        run_id: The run whose slice is cleared, then restored.
    """
    from .approval_observation import provider_observation_scope

    with provider_observation_scope(provider, run_id, clear=True):
        with provider._stamps_lock:
            provider._index_call_stamps = {
                key: value
                for key, value in provider._index_call_stamps.items()
                if key[0] != run_id
            }
            saved = {
                key: value
                for key, value in provider._stamps.items()
                if key[0] == run_id
            }
            provider._stamps = {
                key: value
                for key, value in provider._stamps.items()
                if key[0] != run_id
            }
        try:
            yield
        finally:
            with provider._stamps_lock:
                provider._index_call_stamps = {
                    key: value
                    for key, value in provider._index_call_stamps.items()
                    if key[0] != run_id
                }
                provider._stamps = {
                    key: value
                    for key, value in provider._stamps.items()
                    if key[0] != run_id
                }
                provider._stamps.update(saved)


def persist_local_approval(provider: Any, hub: Any, decision: str, *, log: Any) -> None:
    """Observe a real writer while preserving best-effort current-call execution."""
    from .approval_observation import (
        approval_contexts_scope,
        provider_approval_contexts,
        publish_grant_application,
    )

    with approval_contexts_scope(provider_approval_contexts(provider, hub.name)):
        if provider._persist_approval is None:
            publish_grant_application("not_applied", error_code="writer_unavailable")
            return
        try:
            provider._persist_approval(hub, decision)
        except Exception as exc:  # noqa: BLE001 - current call survives optional grant write failure
            publish_grant_application("failed", error_code="writer_failed")
            log.warning(
                f"LocalToolProvider: persist_approval ({decision}) failed for {hub.name}: {exc}"
            )


def write_disposition(args: Any, root: object) -> str:
    """Say what a pending fs_write will do to its file.

    TASK-47887: runs where the approval gate is built (the run's worker), so
    the approval card can state it without reading the disk itself.

    Args:
        args: The call's arguments (``path``, ``dry_run``, ``expected_absent``).
        root: The local root it resolves under; a remote root is not read.

    Returns:
        ``"dry_run"`` for a dry run; ``"refused"`` when ``expected_absent`` meets
        an existing file; ``"overwrite"`` or ``"create"``; ``""`` when unknown
        (remote root, refused path, or not a file).
    """
    from pathlib import Path

    from tldw_chatbook.Tools.local_tool_impls import (
        LocalToolError,
        resolve_workspace_path,
    )
    from tldw_chatbook.Tools.remote_root_types import LocalRoot

    if args.get("dry_run") is True:
        return "dry_run"
    path = args.get("path")
    if isinstance(root, LocalRoot):
        root = root.path
    if not isinstance(path, str) or not isinstance(root, (str, Path)):
        return ""
    try:
        target = resolve_workspace_path(path, Path(root).resolve(), intent="write")
    except (LocalToolError, OSError, ValueError):
        return ""
    if target.is_file():
        return "refused" if args.get("expected_absent") is True else "overwrite"
    return "" if target.exists() else "create"


#: TASK-47886 review: the same effects, said of a folder an SSH host holds.
_REMOTE_EFFECTS = {"private_read": "private_read_remote", "mutates_local": "mutates_remote"}


def locate_gate(gate: Any, root: Any, siblings: Any = ()) -> Any:
    """Name the folder a gate's call works in, and say so when it is remote.

    Args:
        gate: The ``MCPPendingCall`` to annotate.
        root: The admitted root the call resolves under.
        siblings: Every admitted root, so same-named folders read apart.

    Returns:
        The gate with its folder label, full location (hover only) and, for a
        remote root, remote effects.
    """
    from dataclasses import replace

    from tldw_chatbook.Tools.remote_root_types import (
        display_uri,
        is_remote,
        root_display_name,
    )

    owner = gate.presentation_authority
    if owner is not None:
        detail = display_uri(root) if is_remote(root) else str(getattr(root, "path", root))
        owner = replace(
            owner,
            location_label=root_display_name(root, siblings),
            location_detail=detail,
        )
    effects = gate.effects
    if is_remote(root):
        effects = tuple(_REMOTE_EFFECTS.get(str(effect), effect) for effect in effects)
    return replace(gate, presentation_authority=owner, effects=effects)


def place_local_gate(provider: Any, gate: Any, name: str, args: Any) -> Any:
    """Annotate a local gate with its folder and, for fs_write, what it does.

    Shared by batch review and invoke-time gates (TASK-47886/47887 review),
    so neither reads "Writes the file" or the root alias.
    """
    from dataclasses import replace

    try:
        authority, clean_args = provider._select_admitted_root(name, args)
    except ValueError:
        return gate
    if authority is not None:
        siblings = tuple(admitted.root for admitted in (provider._admitted_roots or {}).values())
        gate = locate_gate(gate, authority.root, siblings)
    if name == "fs_write":
        root = authority.root if authority is not None else provider._root
        gate = replace(gate, write_disposition=write_disposition(clean_args, root))
    return gate
