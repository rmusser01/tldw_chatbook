"""Admitted workspace-root descriptors: ``LocalRoot | RemoteRoot`` (Phase 3a).

Spec: ``Docs/superpowers/specs/2026-09-24-ssh-remote-workspace-bindings-design.md``
§ "Remote roots never touch the laptop's disk". Giving remote roots their
own TYPE is what makes "tools execute server-side" literally true at the
call site: a :class:`RemoteRoot` can never be mistaken for a laptop
``Path``, so every consumer that still does laptop-disk work fails loudly
at the boundary instead of silently reading the laptop's filesystem.

Migration shape (Phases 3b/3c tighten it):

- ``RunAdmittedWorkspaceRoot.root`` accepts the :data:`AdmittedRoot` union.
  A plain ``Path`` remains an implicit local root during the migration --
  every existing construction site (Console composition, agent worktrees,
  tests) passes one, and their behavior is pinned byte-identical. Task 18
  is the first caller that puts a :class:`RemoteRoot` in the slot.
- Consumers dispatch with :func:`is_remote` / :func:`local_root_path`:
  unwrap local roots, raise loud for remote roots that reached a
  laptop-disk site (Phase 3b/3c migrate those sites to worker-reported
  values).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

__all__ = [
    "AdmittedRoot",
    "LocalRoot",
    "RemoteRoot",
    "display_uri",
    "is_remote",
    "local_root_path",
]


@dataclass(frozen=True, slots=True)
class LocalRoot:
    """A workspace root that lives on THIS machine's filesystem."""

    path: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))


@dataclass(frozen=True, slots=True)
class RemoteRoot:
    """A workspace root pinned on a remote host over SSH.

    A pure-Python descriptor: it carries no filesystem presence on the
    laptop, cannot be opened, stated, or resolved locally, and exists so
    laptop-disk call sites reject it at the type boundary. All path
    resolution for a remote root happens transport-side (the remote
    worker), and identity comes from the binding status cache.

    Attributes:
        alias: The stable run-level binding alias (``root_alias``).
        canonical_locator: The canonical SSH locator string (the
            context-note form Task 18 renders with :func:`display_uri`).
        root: The root's absolute path ON THE REMOTE HOST. POSIX only --
            SSH targets are POSIX hosts.
        binding_id: The registry binding this root was admitted through
            (the status-cache key for identity and guard state).
    """

    alias: str
    canonical_locator: str
    root: PurePosixPath
    binding_id: str

    def __post_init__(self) -> None:
        for field_name in ("alias", "canonical_locator", "binding_id"):
            if not str(getattr(self, field_name)).strip():
                raise ValueError(f"{field_name} must be non-empty")
        root = PurePosixPath(self.root)
        if not root.is_absolute():
            raise ValueError("root must be an absolute POSIX path")
        object.__setattr__(self, "root", root)


#: The typed slot every run-admitted authority carries from Phase 3a on.
#: Plain ``Path`` values remain valid (implicit local roots) while the
#: Phase 3 tasks migrate the remaining construction sites.
AdmittedRoot = LocalRoot | RemoteRoot


def is_remote(root: Path | AdmittedRoot) -> bool:
    """Whether ``root`` is a remote (server-side) workspace root."""
    return isinstance(root, RemoteRoot)


def display_uri(root: Path | AdmittedRoot) -> str:
    """Render one admitted root as its model-facing URI.

    ``LocalRoot``/``Path`` → ``file://`` + the (absolute) local path;
    ``RemoteRoot`` → the canonical SSH locator in ``ssh://`` form -- the
    form the workspace context note shows (Task 18 consumes this). See
    :func:`_ssh_display_uri` for the locator normalization rules.
    """
    if isinstance(root, RemoteRoot):
        return _ssh_display_uri(root.canonical_locator)
    if isinstance(root, LocalRoot):
        return root.path.as_uri()
    return Path(root).as_uri()


def _ssh_display_uri(locator: str) -> str:
    """Normalize one SSH locator spelling to its display URI.

    A canonical locator (Task 5's ``locator_string``) already carries the
    ``ssh://`` scheme with the default port omitted and explicit ports
    kept -- it renders verbatim and is never double-prefixed. Hand-built
    descriptors may carry the bare ``host:/path`` or ``host/path`` form,
    or spell the default port explicitly; both normalize to the same
    display form per ``locator_string``'s rule:

    - a redundant default port (``host:22``) is stripped;
    - a redundant EMPTY port (``host:``) is stripped, so
      ``devbox:/srv/www`` renders ``ssh://devbox/srv/www`` rather than an
      empty-port authority;
    - an explicit non-default port (``host:2222``) survives verbatim,
      bracketed IPv6 authorities included.
    """
    body = (
        locator[len("ssh://") :] if locator.startswith("ssh://") else locator.lstrip("/")
    )
    authority, slash, path = body.partition("/")
    if authority.endswith(":22"):
        authority = authority[: -len(":22")]
    elif authority.endswith(":"):
        authority = authority[:-1]
    return f"ssh://{authority}{slash}{path}"


def local_root_path(root: Path | AdmittedRoot, *, site: str) -> Path:
    """Unwrap a local root to its ``Path``; refuse remote roots loudly.

    The Phase 3a boundary helper for every consumer that is about to do
    laptop-disk work with an admitted root. A ``RemoteRoot`` here is a
    composition bug (or an un-migrated Phase 3b/3c site) and must never
    degrade into a silent laptop read of a same-named local path.

    Args:
        root: The admitted-root slot value (``Path``, ``LocalRoot``, or
            ``RemoteRoot``).
        site: Short label naming the calling site -- it rides in the
            exception so the failure says WHICH laptop-disk path was
            reached and gives the migration tasks a grep anchor.

    Returns:
        The laptop ``Path`` for local roots; plain paths pass through
        unchanged (identity-preserving for the byte-identical LocalRoot
        contract).

    Raises:
        TypeError: ``root`` is a :class:`RemoteRoot`.
    """
    if isinstance(root, RemoteRoot):
        raise TypeError(f"remote root reached laptop-disk path: {site}")
    if isinstance(root, LocalRoot):
        return root.path
    if isinstance(root, Path):
        return root
    return Path(root)


def _locator(root: Path | AdmittedRoot) -> tuple[str, str, str, tuple[str, ...]]:
    """``(user, host, port, path parts)``; all but the parts are "" for a
    local root. An IPv6 host keeps its brackets (TASK-47886 review)."""
    if not isinstance(root, RemoteRoot):
        return "", "", "", (root.path if isinstance(root, LocalRoot) else Path(root)).parts
    authority = _ssh_display_uri(root.canonical_locator)[len("ssh://") :].partition("/")[0]
    user, _at, host = authority.rpartition("@")
    head, colon, port = host.rpartition(":")
    if colon and port.isdigit() and (not head.startswith("[") or head.endswith("]")):
        return user.partition(":")[0], head, port, root.root.parts
    return user.partition(":")[0], host, "", root.root.parts


def root_display_name(
    root: Path | AdmittedRoot, siblings: Iterable[Path | AdmittedRoot] = ()
) -> str:
    """The folder's own name for display; a root alias is an id (TASK-47886).

    A remote root adds its host ("src on devbox"). The user and the port
    appear only when another admitted root with the same host and path
    differs in them ("src on alice@devbox", "src on devbox:2222"). When
    another root on the same host has the same name, parent folders are
    added until the two differ ("a/src", "b/src").
    """
    user, host, port, parts = _locator(root)
    peers = [(u, pt, p) for u, h, pt, p in map(_locator, siblings) if h == host]
    others = [p for _u, _pt, p in peers if p != parts]
    depth = 1
    while depth < len(parts) and any(p[-depth:] == parts[-depth:] for p in others):
        depth += 1
    name = "/".join(parts[-depth:]).replace("//", "/") or str(root)
    twins = [(u, pt) for u, pt, p in peers if p == parts]
    if user and any(u != user for u, _pt in twins):
        host = f"{user}@{host}"
    if port and any(pt != port for _u, pt in twins):
        host = f"{host}:{port}"
    return f"{name} on {host}" if host else name
