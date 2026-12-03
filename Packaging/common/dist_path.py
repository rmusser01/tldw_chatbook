"""Distribution output path validation and publication for release scripts."""

import shutil
import subprocess
import tempfile
from pathlib import Path

from tldw_chatbook.Utils.path_validation import validate_path


def resolve_dist_dir(dist_dir: str, repo_root: Path) -> Path:
    """Return an untracked, repository-contained distribution directory."""
    if not dist_dir:
        raise ValueError("DIST_DIR cannot be empty")

    root = repo_root.resolve()
    destination = validate_path(dist_dir, root, redact_paths=True)
    relative = destination.relative_to(root)
    if not relative.parts:
        raise ValueError("DIST_DIR must be a repository subdirectory")

    if (root / ".git").exists():
        tracked = subprocess.run(
            ["git", "--literal-pathspecs", "ls-files", "-z", "--", relative.as_posix()],
            cwd=root,
            capture_output=True,
            check=True,
        )
        if tracked.stdout:
            raise ValueError("DIST_DIR contains tracked files")

    return destination


def publish_verified_dist(source: Path, dist_dir: str, repo_root: Path) -> list[Path]:
    """Install the two verified archives without removing any other output.

    The release script calls this after the manifest and metadata checks.
    Each archive is fully copied on the destination filesystem before its
    name becomes visible, including when a release is built again.
    """
    (wheel,) = source.glob("*.whl")
    (sdist,) = source.glob("*.tar.gz")
    destination = resolve_dist_dir(dist_dir, repo_root)
    destination.mkdir(parents=True, exist_ok=True)
    outputs = [destination / archive.name for archive in (wheel, sdist)]
    if any(path.is_dir() for path in outputs):
        raise ValueError("An archive output name is already a directory")
    with tempfile.TemporaryDirectory(dir=destination) as staging:
        for archive in (wheel, sdist):
            shutil.copy2(archive, Path(staging) / archive.name)
        for output in outputs:
            (Path(staging) / output.name).replace(output)
    return outputs
