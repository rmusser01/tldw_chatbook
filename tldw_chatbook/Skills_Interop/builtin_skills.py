"""Built-in skills shipped as package assets (TASK-32954, spec §3.5).

Built-ins are read-only, never pass through the trust service, and are
integrity-checked against the SHA-256 pins below on every load. A user skill
of the same name overrides a built-in (see ``LocalSkillsService``).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

BUILTIN_SKILLS_DIR = Path(__file__).resolve().parents[1] / "assets" / "skills"
#: Re-pin after editing a shipped file:
#: python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" <file>
BUILTIN_SKILL_DIGESTS: dict[str, dict[str, str]] = {
    "character-creator": {
        "SKILL.md": "eba841ad8d551159a069d51eceaa7d0c48d0f694cdcac05e564a823b807deb76"
    },
    "reproduce-first-bugfix": {
        "SKILL.md": "eaa5a0afa79235460a88d29cd8452957642d930635d5d5f0596ef1cbbf175fd7"
    },
    "verify-before-done": {
        "SKILL.md": "db5f4afecd4e5f65ff21665d57d32784c3eeb1beeeb80652c626b56a90f2216c"
    },
    "independent-diff-audit": {
        "SKILL.md": "c3a18bfedd3bb615a4bcfd9a9377b9e47f254ac91219c1cb6d0eaf53f7c632d0"
    },
}
_SCRIPT_SUFFIXES = frozenset(
    {".py", ".sh", ".bash", ".js", ".ts", ".bat", ".ps1", ".rb", ".pl"}
)


def builtin_skill_dir(name: str) -> Path:
    """Return the package directory of a built-in skill."""
    return BUILTIN_SKILLS_DIR / name


def verify_builtin_skill(name: str) -> str | None:
    """Check a built-in against its pinned file set and digests.

    Returns:
        None when intact, else a block reason code (``builtin_missing`` or
        ``builtin_modified``). A built-in carrying any script is refused.
    """
    root = builtin_skill_dir(name)
    pinned = BUILTIN_SKILL_DIGESTS.get(name)
    if pinned is None or not root.is_dir():
        return "builtin_missing"
    try:
        shipped = {
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }
        if shipped != set(pinned) or any(
            Path(p).suffix.lower() in _SCRIPT_SUFFIXES for p in shipped
        ):
            return "builtin_modified"
        for rel, digest in pinned.items():
            if hashlib.sha256((root / rel).read_bytes()).hexdigest() != digest:
                return "builtin_modified"
    except OSError:
        return "builtin_missing"
    return None


def snapshot_builtin_skill(name: str, dest: Path) -> str | None:
    """Copy a verified built-in's pinned files into ``dest`` (Customize).

    Each file is re-hashed from the exact bytes written, so a package file
    swapped after :func:`verify_builtin_skill` can never reach the copy, and
    only pinned files are copied.

    Returns:
        None when copied, else the block reason code.
    """
    reason = verify_builtin_skill(name)
    if reason:
        return reason
    root = builtin_skill_dir(name)
    try:
        for rel, digest in BUILTIN_SKILL_DIGESTS[name].items():
            data = (root / rel).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                return "builtin_modified"
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    except OSError:
        return "builtin_missing"
    return None


def builtin_skill_records(disabled: frozenset[str]) -> dict[str, dict[str, Any]]:
    """Index-shaped stubs for enabled built-ins (front matter parsed by the service)."""
    return {
        name: {"name": name, "source": "builtin"}
        for name in BUILTIN_SKILL_DIGESTS
        if name not in disabled
    }


def disabled_builtins_from_config(config: Mapping[str, Any] | None) -> frozenset[str]:
    """Read ``[skills] disabled_builtins`` from an in-memory config dict.

    A malformed value disables nothing rather than raising.
    """
    skills = (config or {}).get("skills")
    value = skills.get("disabled_builtins") if isinstance(skills, Mapping) else None
    if not isinstance(value, (list, tuple)):
        return frozenset()
    return frozenset(item for item in value if isinstance(item, str))
