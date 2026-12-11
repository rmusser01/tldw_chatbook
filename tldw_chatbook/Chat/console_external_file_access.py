"""Exact foreground Console folder reviews and turn-owned read grants."""

from __future__ import annotations

import threading
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal
from uuid import uuid4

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


class FolderAccessReviewMixin:
    """Use the existing approval FIFO without exposing generic verdict authority."""

    def request_folder_access(
        self, request: FolderAccessRequest
    ) -> FolderAccessDecision | None:
        """Wait for one foreground Console review on the owning run's worker."""
        from tldw_chatbook.Workspaces.change_review_consent import ChangeReviewState

        access, pin = request.access, request.pin
        app = self.read_controller_app()
        run_id = self.read_global_current_run_id()()
        cancel_event = self.read_controller__bind_round_cancel_signal()(
            access.session_id
        )
        if (
            app is None
            or getattr(app, "served_relay_publisher", None) is not None
            or not run_id
            or not access.workspace_id
            or cancel_event is None
            or cancel_event.is_set()
            or (pin is not None and pin.workspace.workspace_id != access.workspace_id)
            or not access._open_review(pin)
        ):
            return None
        review = _FolderReviewState(
            request,
            FolderAccessReview(
                request_id=uuid4().hex,
                attempt_id=access.attempt_id,
                workspace_name=access.workspace_name,
                destination=access.route.display,
                reason=display_value(request.reason[:1000]),
                approved_paths=access.approved_paths if pin is None else (),
                operation="search" if pin is None else "pin",
                paths=() if pin is None else (pin.proposed_path,),
                change_review_enabled=pin is not None
                and pin.change_review.state is ChangeReviewState.ENABLED,
                error=pin.error if pin is not None else "",
            ),
            directories=(pin.directory,)
            if pin is not None and pin.directory is not None
            else (),
        )
        request_id = review.review.request_id
        state = {
            "event": threading.Event(),
            "session_id": access.session_id,
            "run_id": run_id,
            "cancel_event": cancel_event,
            "visit_event": self.read_controller__bind_visit_cancel_signal()(),
            "folder_review": review,
        }
        decision = None
        try:
            outcome = self.run_round(
                "approval",
                request_id,
                {
                    "round_id": request_id,
                    "session_id": access.session_id,
                    "run_id": run_id,
                    "folder_access": True,
                    "folder_operation": review.review.operation,
                    "timeout_seconds": self.read_controller__resolve_mcp_approval_timeout_seconds()(),
                },
                state,
                session_id=access.session_id,
                owning_session_id=access.session_id,
                deadline=None,
                is_parked=access.session_id != self._active_session_id(),
                human_wait_run_id=run_id,
            )
            if outcome == "decided" and not self._folder_round_cancelled(state):
                decision = review.decision
        finally:
            accepted = access._close_review(
                decision, review.directories, review.exclusions, pin
            )
        return accepted

    def _folder_round_cancelled(self, state: dict) -> bool:
        return self.read_controller__is_session_cancelled()(
            state["session_id"],
            cancel_event=state["cancel_event"],
            visit_event=state["visit_event"],
        )

    def _folder_review_locked(self, request_id: str) -> _FolderReviewState | None:
        state = self.registries["approval"].get(request_id)
        if state is None or not (review := state.get("folder_review")):
            return None
        if (
            state.get("revoked")
            or state.get("settled")
            or self._folder_round_cancelled(state)
        ):
            return None
        session_id = state["session_id"]
        if (
            session_id != self._active_session_id()
            or not review.request.access.current()
        ):
            return None
        head = self._pending_decision_payloads_locked(session_id)
        if not head or head[0].get("_decision_id") != request_id:
            return None
        return review

    def claim_folder_access_presentation(
        self, request_id: str
    ) -> tuple[object, FolderAccessReview] | None:
        """Bind an individual native Console card to this exact FIFO head."""
        with self.lock:
            review = self._folder_review_locked(request_id)
            if review is None or self.view_visible is False:
                return None
            review.token = object()
            return review.token, review.review

    def release_folder_access_presentation(
        self, request_id: str, token: object
    ) -> None:
        """Release the presentation without answering its pending request."""
        with self.lock:
            state = self.registries["approval"].get(request_id) or {}
            review = state.get("folder_review")
            if review is not None and review.token is token:
                review.token = None

    def folder_access_review(
        self, request_id: str, token: object
    ) -> FolderAccessReview | None:
        with self.lock:
            review = self._folder_review_locked(request_id)
            return (
                review.review if review is not None and review.token is token else None
            )

    def stage_folder_selection(
        self,
        request_id: str,
        presentation_token: object,
        paths: tuple[Path, ...],
        *,
        expected_revision: int | None = None,
    ) -> FolderAccessReview | None:
        """Validate selected folders off the UI thread and publish one exact edit."""
        with self.lock:
            review = self._folder_review_locked(request_id)
            if review is None or review.token is not presentation_token:
                return None
            before = review.review
            if before.operation == "pin":
                return None
            previous = {chain.canonical_root: chain for chain in review.directories}
            if expected_revision is not None and expected_revision != before.revision:
                return None
        from tldw_chatbook.Workspaces.registry_service import (
            WorkspaceRegistryServiceError,
        )

        directories = {}
        errors = []
        for path in dict.fromkeys(paths):
            try:
                chain = review_directory(path)
            except (OSError, RuntimeError, ValueError, WorkspaceRegistryServiceError):
                errors.append(display_value(path))
                continue
            original = previous.get(path)
            if original is not None and chain != original:
                errors.append(display_value(path))
                continue
            if chain.canonical_root not in before.approved_paths:
                directories[chain.canonical_root] = chain
        error = (
            f"Choose an available folder. Check {', '.join(errors)}" if errors else ""
        )
        with self.lock:
            review = self._folder_review_locked(request_id)
            if (
                review is None
                or review.token is not presentation_token
                or review.review is not before
            ):
                return None
            return review.update(tuple(directories.values()), error)

    def resolve_folder_access(
        self, decision: FolderAccessDecision, *, presentation_token: object
    ) -> bool:
        """Settle an exact typed selection after checking its current identities."""
        if not isinstance(decision, FolderAccessDecision):
            return False
        request_id = decision.request_id
        with self.lock:
            review = self._answerable_folder_review_locked(decision, presentation_token)
            if review is None:
                return False
            pin = review.request.pin
            allowed = {"pin", "skip"} if pin is not None else {"allow_search", "deny"}
            if decision.action not in allowed:
                return False
            directories = review.directories
            if decision.action in {"allow_search", "pin"} and not directories:
                return False
        invalid = ()
        exclusions = frozenset()
        if decision.action in {"allow_search", "pin"}:
            invalid = tuple(
                chain for chain in directories if not _same_directory(chain)
            )
            capture_exclusions = review.request.access.exclusions
            if pin is None and capture_exclusions is not None:
                try:
                    exclusions = capture_exclusions()
                except Exception:
                    return False
        with self.lock:
            review = self._answerable_folder_review_locked(decision, presentation_token)
            if review is None:
                return False
            if invalid:
                paths = ", ".join(
                    display_value(chain.canonical_root) for chain in invalid
                )
                if pin is None:
                    review.update(
                        tuple(chain for chain in directories if chain not in invalid),
                        f"Folder changed or became unavailable. Choose it again. {paths}",
                    )
                else:
                    review.directories = ()
                    review.review = replace(
                        review.review,
                        revision=review.review.revision + 1,
                        error="The folder changed or became unavailable. Request a new proposal.",
                    )
                return False
            state = self.registries["approval"][request_id]
            review.decision = decision
            review.exclusions = exclusions
            state.update(settled=True, terminal_reason="user")
            state["event"].set()
            return True

    def _answerable_folder_review_locked(
        self, decision: FolderAccessDecision, token: object
    ) -> _FolderReviewState | None:
        review = self._folder_review_locked(decision.request_id)
        if (
            review is None
            or review.token is not token
            or review.review.attempt_id != decision.attempt_id
            or review.review.revision != decision.revision
            or self.view_visible is False
            or not review.request.access.is_current()
        ):
            return None
        state = self.registries["approval"][decision.request_id]
        active_since = state.get("active_since")
        remaining = state.get("remaining_active_seconds")
        if active_since is not None and remaining is not None:
            now = self.read_controller_decision_monotonic_clock()()
            if now - active_since >= remaining:
                return None
        return review


def _same_directory(chain: DirectoryChain) -> bool:
    from tldw_chatbook.Workspaces.registry_service import WorkspaceRegistryServiceError

    try:
        return review_directory(chain.canonical_root) == chain
    except (OSError, RuntimeError, ValueError, WorkspaceRegistryServiceError):
        return False
