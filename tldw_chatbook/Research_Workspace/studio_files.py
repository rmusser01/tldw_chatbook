"""User-directed Studio imports and exclusive saves of verified originals."""

import os
import stat
from pathlib import Path

from ..Sync_Interop.research_studio_files import MAX_FILE_BYTES
from ..Utils.path_validation import validate_browsing_path, validate_filename

FILE_LABELS = {
    "audio_overview": "Audio overview",
    "video_overview": "Video overview",
    "slides": "Presentation",
    "infographic": "Generated image",
}

FORMATS = {
    "audio_overview": "MP3, WAV, AAC, FLAC, M4A, OGG or Opus",
    "video_overview": "MP4 or WebM",
    "slides": "PPTX, PDF or Studio deck JSON",
    "infographic": "PNG, JPEG or WebP",
}


def read_import(value: str) -> dict:
    """Read only a user-named local regular file. Preserve its basename."""
    path = validate_browsing_path(Path(value).expanduser())
    name = validate_filename(path.name)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Choose a regular file")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_FILE_BYTES:
            raise ValueError("Invalid Studio file size")
        data = stream.read(MAX_FILE_BYTES + 1)
        if len(data) != info.st_size:
            raise ValueError("File changed during import")
    return {"file_name": name, "file_bytes": data}


def save_copy(folder: str, name: str, data: bytes) -> None:
    """Save in the chosen directory without replacing a file or following a leaf symlink."""
    directory = validate_browsing_path(Path(folder).expanduser())
    target = directory / validate_filename(name)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(target, flags, 0o600), "wb") as stream:
        stream.write(data)
