"""Managed Media originals in the Library reader and quick-import surface."""

from __future__ import annotations

import mimetypes
from pathlib import Path

from tldw_chatbook.DB.media_originals import (
    CHUNK as CHUNK,
    Original as Original,
    catalog_identity as catalog_identity,
    copy_verified_original as copy_verified_original,
    link_original as link_original,
    open_original as open_original,
    original_for as original_for,
    persist_selected_file as persist_selected_file,
    store_blob as store_blob,
)


def resolve_reader_source(db, row, file_type: str):
    """Resolve the normal offline reader source, preferring an owned original."""
    from urllib.parse import unquote, urlparse

    normalized_file_type = str(file_type or "original").strip().lower()
    if normalized_file_type not in {"original", "content", "text"}:
        return None
    if normalized_file_type == "original" and row.get("uuid"):
        managed = original_for(db, row["uuid"])
        if managed is not None:
            return ("managed_original", managed)
    url = str(row.get("url") or "").strip()
    path: Path | None = None
    if url.startswith("file://"):
        try:
            parsed = urlparse(url)
            path = Path(unquote(parsed.path))
        except Exception:
            path = None
    elif url and not url.startswith(("http://", "https://", "local://")):
        path = Path(url)
    if path is not None and path.exists() and path.is_file():
        return ("file_path", path)
    content = row.get("content")
    if content not in (None, ""):
        return ("stored_content", str(content).encode("utf-8"))
    return None


def quick_import_text(path: Path, supplied: str | None) -> str:
    mime = mimetypes.guess_type(path.name)[0] or ""
    if mime.startswith("text/") or path.suffix.lower() in {
        ".md",
        ".json",
        ".yaml",
        ".yml",
        ".xml",
        ".csv",
    }:
        from tldw_chatbook.Local_Ingestion.local_file_ingestion import (
            DEFAULT_TEXT_FILE_SIZE_MB,
        )

        maximum = DEFAULT_TEXT_FILE_SIZE_MB * 1024 * 1024
        if path.stat().st_size <= maximum:
            with path.open("rb") as source:
                data = source.read(maximum + 1)
            if len(data) <= maximum:
                return data.decode("utf-8", errors="replace")
    return supplied or ""
