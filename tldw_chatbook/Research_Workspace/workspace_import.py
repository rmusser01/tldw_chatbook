"""Review and restore text entries from a Research Workspace export."""

import asyncio
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import re
import zlib
from typing import Literal
from uuid import UUID
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
from tldw_chatbook.Chatbooks.local_chatbook_service import ChatbookRevisionConflict
from tldw_chatbook.Utils.timestamps import utc_now_iso
from tldw_chatbook.Workspaces.registry_service import DuplicateWorkspace

from .contracts import QualifiedWorkspaceRef, require_capability
from .copy_adapters import CopyTextArtifact, chatbook_call
from .copy_service import CopyOwnerActionError
from .quick_notes import ResearchNoteConflictError, ResearchNoteSaveRequest
from .workspace_export import (
    MAX_BUNDLE_CONTENT_BYTES as _MAX_BYTES,
    MAX_BUNDLE_FILES as _MAX_FILES,
    MAX_BUNDLE_MANIFEST_BYTES as _MAX_MANIFEST,
)


_MEMBER = re.compile(r"items/([1-9][0-9]*)-(note|artifact)\.md")
_MANIFEST_ENTRY = re.compile(
    r"^- Export content · (note|artifact) `[^`\n]+`(?: · version \d+)?(?: · kind `([a-z_]+)`)? · `(items/[^`\n]+)`$",
    re.MULTILINE,
)


@dataclass(frozen=True, slots=True)
class WorkspaceBundleItem:
    filename: str
    kind: Literal["note", "artifact"]
    title: str
    body: str = field(repr=False)
    artifact_kind: str = "report"  # Bundles from before the kind was listed.


@dataclass(frozen=True, slots=True)
class PreparedWorkspaceImport:
    fingerprint: str
    items: tuple[WorkspaceBundleItem, ...]


@dataclass(slots=True)
class WorkspaceImportOutcome:
    """What an import did, readable even when it paused part way."""

    ref: QualifiedWorkspaceRef | None = None
    name: str = ""
    already_existed: bool = False
    left_alone: int = 0  # Entries changed or removed here since an earlier import.


def read_workspace_bundle(path: Path) -> PreparedWorkspaceImport:
    """Read only the declared text files and never extract an archive to disk."""
    try:
        if not path.is_file() or path.suffix.lower() != ".zip":
            raise ValueError("Choose a Research Workspace .zip bundle.")
        if path.stat().st_size > _MAX_BYTES + _MAX_MANIFEST:
            raise ValueError("Workspace bundle exceeds the import size limit.")
        with ZipFile(path) as archive:
            members = archive.infolist()
            # zipfile bounds decompressed output only for stored and deflated data.
            if any(
                item.compress_type not in {ZIP_STORED, ZIP_DEFLATED}
                for item in members
            ):
                raise ValueError("Workspace bundle files use unsupported compression.")
            names = {item.filename for item in members}
            if len(names) != len(members) or len(members) > _MAX_FILES:
                raise ValueError("Workspace bundle files exceed the supported layout.")
            if (
                "manifest.md" not in names
                or sum(
                    item.file_size for item in members if item.filename != "manifest.md"
                )
                > _MAX_BYTES
                or any(
                    item.file_size > _MAX_MANIFEST
                    for item in members
                    if item.filename == "manifest.md"
                )
            ):
                raise ValueError(
                    "Workspace bundle is missing its manifest or exceeds 32 MiB."
                )
            remaining = _MAX_BYTES

            def _read_bounded(member_name: str, *, limit: int | None = None) -> bytes:
                nonlocal remaining
                budget = remaining if limit is None else limit
                chunks: list[bytes] = []
                with archive.open(member_name) as stream:
                    while True:
                        chunk = stream.read(min(65536, budget + 1))
                        if not chunk:
                            break
                        budget -= len(chunk)
                        if budget < 0:
                            raise ValueError(
                                "Workspace bundle is missing its manifest or exceeds 32 MiB."
                            )
                        chunks.append(chunk)
                if limit is None:
                    remaining = budget
                return b"".join(chunks)

            manifest = _read_bounded("manifest.md", limit=_MAX_MANIFEST)
            text = manifest.decode("utf-8")
            if not text.startswith("# Research workspace bundle\n\nLocal workspace `"):
                raise ValueError(
                    "Choose a bundle exported from a Local Research Workspace."
                )
            declared = _MANIFEST_ENTRY.findall(text)
            if len({name for _, _, name in declared}) != len(declared) or {
                name for _, _, name in declared
            } != names - {"manifest.md"}:
                raise ValueError("Workspace bundle files do not match its manifest.")
            digest = sha256(manifest)
            items = []
            for kind, artifact_kind, filename in declared:
                match = _MEMBER.fullmatch(filename)
                if not match or match[2] != kind:
                    raise ValueError(
                        "Workspace bundle files contain an unsupported owner."
                    )
                body_bytes = _read_bounded(filename)
                digest.update(sha256(body_bytes).digest())
                header, separator, body = body_bytes.decode("utf-8").partition("\n\n")
                title = header.removeprefix("# ").strip()
                if (
                    not separator
                    or not header.startswith("# ")
                    or not title
                    or len(title) > 1000
                    or any(ord(char) < 32 for char in title)
                ):
                    raise ValueError("A workspace bundle entry is missing its title.")
                body = body.removesuffix("\n")
                artifact_kind = artifact_kind or "report"
                if kind == "artifact":
                    try:
                        CopyTextArtifact(title, artifact_kind, body)
                    except CopyOwnerActionError:
                        raise ValueError(
                            "An artifact in this bundle has an unsupported type, title, "
                            "or size."
                        ) from None
                items.append(
                    WorkspaceBundleItem(filename, kind, title, body, artifact_kind)
                )
    except (
        BadZipFile,
        EOFError,
        zlib.error,
        OSError,
        UnicodeError,
        RuntimeError,
        NotImplementedError,
    ) as exc:
        raise ValueError("Read a valid Research Workspace export bundle.") from exc
    return PreparedWorkspaceImport(digest.hexdigest(), tuple(items))


def _saved_artifacts(db, workspace_id: str) -> dict[str, str]:
    """Map the entries that earlier imports saved and linked to their Chatbook IDs."""
    with db.transaction() as conn:
        rows = conn.execute(
            """SELECT audit_id, summary FROM workspace_handoff_audit
               WHERE workspace_id = ? AND direction = 'import'""",
            (workspace_id,),
        ).fetchall()
    return {row["audit_id"]: row["summary"] for row in rows}


def _record_artifact(db, workspace_id: str, key: str, chatbook_id: str) -> None:
    """Remember a finished entry, since a deleted or unlinked artifact leaves no trace."""
    with db.transaction() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO workspace_handoff_audit
               (audit_id, workspace_id, direction, status, summary, created_at)
               VALUES (?, ?, 'import', 'completed', ?, ?)""",
            (key, workspace_id, chatbook_id, utc_now_iso()),
        )


async def publish_workspace_bundle(
    prepared: PreparedWorkspaceImport,
    name: str,
    port,
    registry,
    chatbooks,
    *,
    outcome: WorkspaceImportOutcome | None = None,
) -> QualifiedWorkspaceRef:
    """Import canonical Notes and Chatbooks with an ID that survives a partial retry."""
    outcome = outcome or WorkspaceImportOutcome()
    if not prepared.items:
        raise ValueError("This bundle contains no text entries to import.")
    if any(item.kind == "artifact" for item in prepared.items) and chatbooks is None:
        raise ValueError("Local Chatbook storage is required to import this bundle.")

    async def owner_call(function, *args, **kwargs):
        return await asyncio.to_thread(
            run_finite_local_worker, function, *args, **kwargs
        )

    workspace_id = "research-import-" + prepared.fingerprint[:32]
    ref = QualifiedWorkspaceRef("local", workspace_id)
    if any(item.kind == "note" for item in prepared.items):
        require_capability(await port.capabilities(ref), "save_note")
    workspace = await owner_call(registry.get_workspace, workspace_id)
    outcome.already_existed = workspace is not None
    if workspace is None:
        try:
            workspace = await owner_call(
                registry.create_workspace, workspace_id=workspace_id, name=name
            )
        except DuplicateWorkspace:
            workspace = await owner_call(registry.get_workspace, workspace_id)
            if workspace is None:
                raise ValueError(
                    "Choose a different name for this workspace import."
                ) from None
    if workspace.archived:
        raise ValueError(
            "Restore the previous import from Archived workspaces to resume it."
        )
    outcome.ref, outcome.name = ref, workspace.name

    async def removed(chatbook_id: str) -> bool:
        links = await owner_call(registry.get_item_memberships, "chatbook", chatbook_id)
        if not any(
            (link.workspace_id, link.role) == (workspace_id, "output") for link in links
        ):
            return True
        try:
            await chatbook_call(chatbooks.get_chatbook, chatbook_id)
        except KeyError:
            return True
        return False

    earlier = (
        await owner_call(_saved_artifacts, registry.db, workspace_id)
        if any(item.kind == "artifact" for item in prepared.items)
        else {}
    )
    for item in prepared.items:
        key = sha256(f"{prepared.fingerprint}/{item.filename}".encode()).hexdigest()
        try:
            if item.kind == "note":
                operation = UUID(hex=key[:32], version=4)
                result = await port.save_note(
                    ref,
                    ResearchNoteSaveRequest(
                        item.title,
                        item.body,
                        operation_id=f"research-note-{operation.hex}",
                    ),
                )
                if result.ref != ref:
                    raise ValueError(
                        "The Local Notes owner returned a different workspace"
                    )
            elif key in earlier and await removed(earlier[key]):
                outcome.left_alone += 1
            else:
                try:
                    saved = await chatbook_call(
                        chatbooks.create_chatbook,
                        name=item.title,
                        description="Imported Research Workspace artifact",
                        tags=["research", "artifact"],
                        categories=["Research", "Artifacts"],
                        metadata={
                            "artifact_source": "research_import",
                            "artifact_kind": item.artifact_kind,
                            "content": item.body,
                        },
                        copy_operation_key=key,
                    )
                    chatbook_id = saved["chatbook_id"]
                except ChatbookRevisionConflict as exc:
                    # Edited since an earlier import. Keep the edit, and link it in
                    # case that import stopped before it could.
                    if exc.chatbook_id is None:
                        raise
                    chatbook_id = exc.chatbook_id
                    outcome.left_alone += 1
                await owner_call(
                    registry.link_membership,
                    workspace_id,
                    item_type="chatbook",
                    item_id=str(chatbook_id),
                    role="output",
                    title=item.title,
                    transfer_policy="copy",
                )
                await owner_call(
                    _record_artifact, registry.db, workspace_id, key, str(chatbook_id)
                )
        except ResearchNoteConflictError:
            # An earlier import saved this note; it was edited or removed since.
            outcome.left_alone += 1
            continue
        except Exception as exc:
            raise ValueError(
                "Import paused. Open the same bundle to resume saving entries."
            ) from exc
    return ref
