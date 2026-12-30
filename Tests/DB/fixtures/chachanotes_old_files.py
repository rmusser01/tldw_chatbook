"""Chat databases that earlier versions of the app created and filled.

Each file was made by the code of its day, not by today's code or by hand:
2025-05-26 a10dc99754, 2025-06-19 0690cf815f, 2025-07-08 208ab0c757 (a
branch that dev took over eight days later), 2025-07-16 ff0702bd27,
2026-04-26 914059f62c, release v0.1.8.0, 2026-07-17 254f3d1e1c and
2026-08-21 418f13d9cc. A name ends in the schema version the file has.

Through that code's own functions each file got a note, a chat of two
messages, a deleted chat, a character and a deleted character. The files from
2026 also hold two dictionaries, one of them deleted, and the file from
2025-07-08 a world book with two entries, one of them edited.
"""

from pathlib import Path
from shutil import copyfileobj
from tarfile import open as open_tar

CLIENT = "old-client"
NOTE = "kept-note"
CHAT = "kept-chat"
OLD_FILES = (
    "2025-05-26-v4",
    "2025-06-19-v5",
    "2025-07-08-v9",
    "2025-07-16-v10",
    "2026-04-26-v16",
    "release-0.1.8.0-v17",
    "2026-07-17-v21",
    "2026-08-21-v43",
)


def copy_old_file(destination: Path, name: str) -> Path:
    """Write one of the old files to a disposable destination."""
    archive_path = Path(__file__).with_name("chachanotes_old_files.tar.xz")
    with open_tar(archive_path, "r:xz") as archive:
        member = archive.extractfile(f"{name}.db")
        assert member is not None
        with member, destination.open("xb") as output:
            copyfileobj(member, output)
    return destination
