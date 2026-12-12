"""Exact foreground Console folder reviews and turn-owned read grants."""

from __future__ import annotations

import threading
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePath, PureWindowsPath
from typing import TYPE_CHECKING, Callable, Literal

if TYPE_CHECKING:
    from tldw_chatbook.Utils.filesystem_identity import DirectoryChain
    from tldw_chatbook.Workspaces.change_review_consent import ChangeReviewConsent
    from tldw_chatbook.Workspaces.models import WorkspaceRecord


@dataclass(frozen=True, slots=True)
class ProviderRoute:
    """What can receive this turn's scoped evidence, with credentials removed."""

    provider: str
    model: str
    endpoint: str

    @classmethod
    def capture(cls, provider: str, model: str, endpoint: str | None) -> ProviderRoute:
        from tldw_chatbook.Chat.console_project_instructions import (
            canonical_provider_endpoint_identity,
        )

        return cls(
            provider.strip().lower(),
            model,
            canonical_provider_endpoint_identity(endpoint),
        )

    @property
    def display(self) -> str:
        adapter = f"{display_value(self.provider)} / {display_value(self.model)}"
        return f"{adapter}\n{self.endpoint}" if self.endpoint else adapter


_ESCAPED_CATEGORIES = {"Cc", "Cf", "Cs", "Zl", "Zp"}


def display_value(value: str | PurePath) -> str:
    """Show control characters and literal backslashes as distinct escapes."""
    text = str(value)
    windows_path = isinstance(value, PureWindowsPath)
    if windows_path and not any(
        unicodedata.category(character) in _ESCAPED_CATEGORIES for character in text
    ):
        return text
    escaped = "".join(
        ascii(character)[1:-1]
        if character == "\\" or unicodedata.category(character) in _ESCAPED_CATEGORIES
        else character
        for character in text
    )
    # Quotes distinguish an escaped Windows path from ordinary native paths.
    return f'"{escaped}"' if windows_path else escaped


def _directory_key(directory: DirectoryChain) -> tuple[int, int] | str:
    identity = directory.identities[0]
    if identity.inode == 0:
        return str(directory.canonical_root)
    return identity.device, identity.inode


def _new_directories(
    previous: tuple[DirectoryChain, ...], candidates: tuple[DirectoryChain, ...]
) -> tuple[DirectoryChain, ...]:
    known = {_directory_key(chain) for chain in previous}
    known_paths = {str(chain.canonical_root) for chain in previous}
    additions = []
    for chain in candidates:
        identity, path = _directory_key(chain), str(chain.canonical_root)
        if identity not in known and path not in known_paths:
            known.add(identity)
            known_paths.add(path)
            additions.append(chain)
    return tuple(additions)


@dataclass(frozen=True, slots=True)
class FolderAccessDecision:
    request_id: str
    attempt_id: str
    revision: int
    action: Literal["allow_search", "deny", "pin", "skip"]


@dataclass(frozen=True, slots=True)
class FolderAccessReview:
    request_id: str
    attempt_id: str
    workspace_name: str
    destination: str
    reason: str
    revision: int = 0
    paths: tuple[Path, ...] = ()
    approved_paths: tuple[Path, ...] = ()
    error: str = ""
    operation: Literal["search", "pin"] = "search"
    change_review_enabled: bool = False


@dataclass(frozen=True, slots=True)
class ExternalFolderGrant:
    attempt_id: str
    workspace_id: str
    route: ProviderRoute
    directories: tuple[DirectoryChain, ...] = field(repr=False)
    exclusions: frozenset[Path] = field(default=frozenset(), repr=False)


@dataclass(eq=False, slots=True)
class ExternalFolderAccess:
    """Volatile scope owned by one exact Console execution attempt."""

    session_id: str
    workspace_id: str
    workspace_name: str
    attempt_id: str
    route: ProviderRoute
    current: Callable[[], bool] = field(repr=False)
    current_route: Callable[[], ProviderRoute | None] = field(repr=False)
    exclusions: Callable[[], frozenset[Path]] | None = field(default=None, repr=False)
    _grant: ExternalFolderGrant | None = field(default=None, init=False, repr=False)
    _search_denied: bool = field(default=False, init=False)
    _pending: bool = field(default=False, init=False)
    _skipped_pins: set[Path] = field(default_factory=set, init=False, repr=False)
    _skipped_pin_identities: set[tuple[int, int] | str] = field(
        default_factory=set, init=False, repr=False
    )
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def is_current(self) -> bool:
        return self.current() and self.current_route() == self.route

    def rebind_route(
        self, route: ProviderRoute, current_route: Callable[[], ProviderRoute | None]
    ) -> bool:
        """Retire the previous grant while retaining turn-wide Deny and Skip."""
        with self._lock:
            if self._pending:
                return False
            self.route = route
            self.current_route = current_route
            self._grant = None
            return True

    @property
    def grant(self) -> ExternalFolderGrant | None:
        with self._lock:
            return self._grant if self.is_current() else None

    @property
    def approved_paths(self) -> tuple[Path, ...]:
        grant = self.grant
        return (
            tuple(chain.canonical_root for chain in grant.directories) if grant else ()
        )

    @property
    def can_request_search(self) -> bool:
        with self._lock:
            return not self._search_denied and not self._pending and self.is_current()

    def can_propose_pin(
        self, target: Path, *, directory: DirectoryChain | None = None
    ) -> bool:
        """After a denied expansion, proposals can stay within existing grants."""
        with self._lock:
            return self._can_propose_pin_locked(target, directory)

    def _can_propose_pin_locked(
        self, target: Path, directory: DirectoryChain | None
    ) -> bool:
        skipped = (
            target in self._skipped_pins
            if directory is None
            else _directory_key(directory) in self._skipped_pin_identities
        )
        if ".." in target.parts or skipped or not self.is_current():
            return False
        if not self._search_denied:
            return True
        return self._grant is not None and any(
            target.is_relative_to(chain.canonical_root)
            for chain in self._grant.directories
        )

    def _open_review(self, pin: FolderPinProposal | None) -> bool:
        with self._lock:
            if self._pending or not self.is_current():
                return False
            if pin is None and self._search_denied:
                return False
            if pin is not None and not self._can_propose_pin_locked(
                pin.proposed_path, pin.directory
            ):
                return False
            self._pending = True
            return True

    def _close_review(
        self,
        decision: FolderAccessDecision | None,
        directories: tuple[DirectoryChain, ...],
        exclusions: frozenset[Path],
        pin: FolderPinProposal | None,
    ) -> FolderAccessDecision | None:
        with self._lock:
            self._pending = False
            if decision is None or not self.is_current():
                return None
            if pin is not None:
                if decision.action == "skip":
                    if pin.directory is None:
                        self._skipped_pins.add(pin.proposed_path)
                    else:
                        self._skipped_pin_identities.add(_directory_key(pin.directory))
                return decision
            if decision.action == "deny":
                self._search_denied = True
                return decision
            previous = self._grant.directories if self._grant else ()
            additions = _new_directories(previous, directories)
            if not additions:
                return None
            previous_exclusions = self._grant.exclusions if self._grant else frozenset()
            self._grant = ExternalFolderGrant(
                self.attempt_id,
                self.workspace_id,
                self.route,
                previous + additions,
                previous_exclusions | exclusions,
            )
            return decision


@dataclass(frozen=True, slots=True)
class FolderPinProposal:
    workspace: WorkspaceRecord
    proposed_path: Path
    directory: DirectoryChain | None = field(repr=False)
    change_review: ChangeReviewConsent
    error: str = ""


@dataclass(frozen=True, slots=True)
class FolderAccessRequest:
    access: ExternalFolderAccess
    reason: str
    pin: FolderPinProposal | None = None


@dataclass(slots=True)
class _FolderReviewState:
    request: FolderAccessRequest
    review: FolderAccessReview
    directories: tuple[DirectoryChain, ...] = ()
    approved_directories: tuple[DirectoryChain, ...] = ()
    token: object | None = None
    decision: FolderAccessDecision | None = None
    exclusions: frozenset[Path] = frozenset()

    def update(
        self, directories: tuple[DirectoryChain, ...], error: str
    ) -> FolderAccessReview:
        self.directories = directories
        self.review = replace(
            self.review,
            revision=self.review.revision + 1,
            paths=tuple(chain.canonical_root for chain in directories),
            error=error,
        )
        return self.review


def review_directory(path: Path) -> DirectoryChain:
    """Apply the shared workspace location rules before acquiring an identity."""
    from tldw_chatbook.Utils.filesystem_identity import (
        DirectoryIdentityError,
        capture_directory_chain,
    )
    from tldw_chatbook.Workspaces.registry_service import validate_folder_binding_path

    if not path.expanduser().is_absolute():
        raise DirectoryIdentityError("Enter an absolute folder path.")
    return capture_directory_chain(validate_folder_binding_path(path))


def _same_directory(chain: DirectoryChain) -> bool:
    from tldw_chatbook.Workspaces.registry_service import WorkspaceRegistryServiceError

    try:
        return review_directory(chain.canonical_root) == chain
    except (OSError, RuntimeError, ValueError, WorkspaceRegistryServiceError):
        return False
