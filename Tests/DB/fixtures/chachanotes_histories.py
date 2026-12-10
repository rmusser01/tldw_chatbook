"""Populated SQLite files from the two original ChaChaNotes constructors.

The dev files were created by dd2ef076d9, the checkpoint files by d94529278c.
Each constructor was capped at the requested version in an isolated profile,
then wrote a Note and a conversation. Checkpoint files also own a Notes
receipt; the dev v92 file owns a Console tool preference. The archive holds
the closed databases, including their historical FTS indexes. Three copies
also preserve the mixed catalogs actually produced when an old constructor
opened the other history.
"""

from pathlib import Path
from shutil import copyfileobj
from tarfile import open as open_tar

NOTE = "eaed2806-61b5-449f-ab63-506cc3f3d572"
CHAT = "d3f78628-9646-4b88-9e76-d80574214e79"


def copy_history(destination: Path, history: str, version: int) -> Path:
    """Write one original fixture to a disposable destination."""
    archive_path = Path(__file__).with_name("chachanotes_histories.tar.xz")
    with open_tar(archive_path, "r:xz") as archive:
        member = archive.extractfile(f"{history}-{version}.db")
        assert member is not None
        with member, destination.open("xb") as output:
            copyfileobj(member, output)
    return destination
