"""Exact foreground Console folder reviews and turn-owned read grants."""

from __future__ import annotations

import threading
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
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


def display_value(value: str | Path) -> str:
    """Keep control characters in reviewed paths and labels visible as escapes."""
    return "".join(
        ascii(character)[1:-1]
        if unicodedata.category(character) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
        else character
        for character in str(value)
    )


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
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def is_current(self) -> bool:
        return self.current() and self.current_route() == self.route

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

    def can_propose_pin(self, target: Path) -> bool:
        """After a denied expansion, proposals can stay within existing grants."""
        with self._lock:
            return self._can_propose_pin_locked(target)

    def _can_propose_pin_locked(self, target: Path) -> bool:
        if (
            ".." in target.parts
            or target in self._skipped_pins
            or not self.is_current()
        ):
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
            if pin is not None and not self._can_propose_pin_locked(pin.proposed_path):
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
                    self._skipped_pins.add(pin.proposed_path)
                return decision
            if decision.action == "deny":
                self._search_denied = True
                return decision
            previous = self._grant.directories if self._grant else ()
            known = {chain.canonical_root for chain in previous}
            additions = tuple(
                chain for chain in directories if chain.canonical_root not in known
            )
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
