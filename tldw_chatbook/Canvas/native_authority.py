"""Application-owned Canvas browser authority for the native Console."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field, replace
from html.parser import HTMLParser
from threading import RLock
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from .compiler import compile_canvas_document
from .gateway import (
    BridgeConfirmationRequest,
    BridgeConfirmationResponse,
    BridgePreparationResponse,
    CanvasBridgeSettlementLease,
    CanvasGatewayEvent,
    CanvasGatewayNavigation,
    CanvasGatewayOption,
    CanvasGatewayProjection,
    CanvasGatewayScope,
    CanvasSourceResponse,
)
from .limits import (
    UnsupportedCanvasRuntimeProfile,
    sha256_utf8,
    validate_utf8_text,
)
from .models import (
    CanvasReadResult,
    CanvasRevisionInfo,
    CanvasScope,
)
# Resident once the Console is built (console_canvas_controller loads
# Canvas.compilation), so module scope would only inflate the ADR-097
# first-send census; the calls import them.
if TYPE_CHECKING:
    from .compilation import PreparedCanvasDocument
    from .profiles import ProfileSnapshot


class _TitleParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_title = False
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() == "title":
            self.in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() == "title":
            self.in_title = False

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.parts.append(data)


def _document_title(source: str) -> str:
    parser = _TitleParser()
    # TASK-74633: ``<![name`` in text is valid to the compiler, but HTMLParser
    # raises on it and quotes the source. Keep the title read so far.
    with suppress(AssertionError):
        parser.feed(source)
    title = " ".join("".join(parser.parts).split())
    return title[:200] or "Canvas"


def _validated_title(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Canvas title must be text")
    title = " ".join(value.split())
    validate_utf8_text(title, limit=800, field_name="Canvas title")
    if not title or len(title) > 200:
        raise ValueError("Canvas title must be 1–200 characters")
    return title


def _draft_payload(value: Any) -> str:
    """Preserve text verbatim and serialize structured bridge values as JSON."""

    if isinstance(value, str):
        return value

    def thaw(item: Any) -> Any:
        if isinstance(item, Mapping):
            return {key: thaw(child) for key, child in item.items()}
        if isinstance(item, tuple):
            return [thaw(child) for child in item]
        return item

    return json.dumps(
        thaw(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


@dataclass(slots=True)
class _Selection:
    canvas_id: str
    revision_id: str
    following: bool = True
    conversation_id: str | None = None
    owner: Any = None
    ephemeral: bool = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class _ParsedBlockImport:
    canvas_id: str
    revision_id: str
    content_sha256: str


@dataclass(frozen=True, slots=True)
class _ImportCapture:
    scope: CanvasScope
    selection: tuple[str, str] | None
    owner: Any
    view_generation: int
    parent_profile: str | None


@dataclass(frozen=True, slots=True)
class _PreparedImport:
    capture: _ImportCapture
    title: str
    plan: PreparedCanvasDocument


@dataclass(frozen=True, slots=True)
class CanvasBridgeTarget:
    """Exact source-free native chat target captured by one browser shell."""

    browser_session_id: str
    session_id: str
    conversation_id: str
    active_message_ids: tuple[str, ...]
    canvas_id: str
    revision_id: str
    ephemeral: bool = field(kw_only=True)


@dataclass(frozen=True, slots=True, repr=False)
class _PreparedNativeBridge:
    """Ephemeral composer guard or passive-download approval without payload data."""

    target: CanvasBridgeTarget
    request_id: str
    kind: str
    apply_submit: Callable[[str], None] | None = None

    def __repr__(self) -> str:
        return (
            "_PreparedNativeBridge("
            f"request_id={self.request_id!r}, kind={self.kind!r}, payload=<absent>)"
        )


@dataclass(slots=True)
class _PublicationReceipt:
    state_published: bool = False
    auto_opened: bool = False
    auto_open_in_flight: bool = False


_MAX_PARSED_BLOCK_IMPORTS = 512
_MAX_BROWSER_BINDINGS = 64
_MAX_PUBLICATION_RECEIPTS = 256


class NativeConsoleCanvasAuthority:
    """Resolve all browser state from the exact active Console scope."""

    def __init__(
        self,
        *,
        scope_resolver: Callable[[str], CanvasScope],
        canvas_controller: Any,
        run_scope_resolver: Callable[[str], CanvasScope] | None = None,
        bridge_sink: Callable[[CanvasBridgeTarget, str], None] | None = None,
        bridge_prepare: Callable[[CanvasBridgeTarget], Callable[[str], None]] | None = None,
        auto_open: Callable[[str, CanvasRevisionInfo], None] | None = None,
        publication_guard: Callable[[Any], bool] | None = None,
        enabled_reader: Callable[[], bool] | None = None,
    ) -> None:
        self._scope_resolver = scope_resolver
        self._run_scope_resolver = run_scope_resolver
        self._canvas_controller = canvas_controller
        self._compilation = canvas_controller.compilation
        self._bridge_sink = bridge_sink
        self._bridge_prepare = bridge_prepare
        self._auto_open = auto_open
        self._publication_guard = publication_guard
        self._enabled_reader = enabled_reader or (lambda: True)
        self._gateway_invalidator: Callable[[str], None] | None = None
        self._selection: dict[str, _Selection] = {}
        self._parsed_block_imports: OrderedDict[
            tuple[str, str, int | str], _ParsedBlockImport
        ] = OrderedDict()
        self._browser_targets: OrderedDict[str, CanvasBridgeTarget] = OrderedDict()
        self._publication_receipts: OrderedDict[str, _PublicationReceipt] = (
            OrderedDict()
        )
        self._events: dict[tuple[str, str], list[CanvasGatewayEvent]] = {}
        self._lock = RLock()
        self._disposed = False
        self._view_generation = 0
        canvas_controller.bind_selection_resolver(self._capture_selected_scope)

    def _new_selection(
        self,
        scope: CanvasScope,
        canvas_id: str,
        revision_id: str,
        following: bool = True,
    ) -> _Selection:
        return _Selection(
            canvas_id,
            revision_id,
            following,
            scope.conversation_id,
            self._canvas_controller.capture_selection_owner(
                scope, temporary=self._is_temporary(scope)
            ),
            ephemeral=self._is_temporary(scope),
        )

    def _capture_selected_scope(self, scope: CanvasScope) -> CanvasScope:
        """Validate the current native pin against the exact next-run authority."""
        with self._lock:
            if self._disposed or self._enabled_reader() is not True:
                raise RuntimeError("canvas_scope_unavailable")
            resolver = self._run_scope_resolver or self._scope_resolver
            current = resolver(scope.session_id)
            if (
                current.session_id != scope.session_id
                or current.conversation_id != scope.conversation_id
                or current.ephemeral != scope.ephemeral
                or current.active_message_ids != scope.active_message_ids
            ):
                raise RuntimeError("canvas_scope_unavailable")
            selection = self._selection.get(scope.session_id)
            if selection is None:
                return scope
            owner = self._canvas_controller.capture_selection_owner(
                scope, temporary=self._is_temporary(scope)
            )
            promoted = (
                selection.conversation_id == scope.session_id
                and selection.ephemeral
                and not self._is_temporary(scope)
                and owner is not None
                and selection.owner is owner
            )
            if (
                (
                    selection.conversation_id != scope.conversation_id
                    or selection.ephemeral != scope.ephemeral
                )
                and not promoted
            ) or selection.owner is not owner:
                raise RuntimeError("canvas_scope_unavailable")
            selected = replace(
                scope,
                selected_canvas_id=selection.canvas_id,
                selected_revision_id=selection.revision_id,
            )
            self._read_exact(selected, selection.canvas_id, selection.revision_id)
            if promoted:
                selection.conversation_id = scope.conversation_id
                selection.ephemeral = self._is_temporary(scope)
            return selected

    def dispose(self) -> None:
        """Fence publication replay state and release runtime-owned memory."""

        with self._lock:
            self._disposed = True
            self._publication_receipts.clear()
            self._parsed_block_imports.clear()
            self._browser_targets.clear()
            self._selection.clear()
            self._events.clear()
            self._gateway_invalidator = None

    def bind_gateway_invalidator(
        self, invalidator: Callable[[str], None] | None
    ) -> None:
        """Bind the runtime-owned capability revoker for unreachable shells."""

        self._gateway_invalidator = invalidator

    def rebind_view(
        self,
        *,
        scope_resolver: Callable[[str], CanvasScope],
        bridge_sink: Callable[[CanvasBridgeTarget, str], None] | None,
        bridge_prepare: Callable[[CanvasBridgeTarget], Callable[[str], None]] | None = None,
        auto_open: Callable[[str, CanvasRevisionInfo], None] | None,
        publication_guard: Callable[[Any], bool] | None = None,
    ) -> None:
        """Refresh view callbacks while preserving runtime-owned selections."""

        if self._scope_resolver != scope_resolver:
            self._view_generation += 1
        self._scope_resolver = scope_resolver
        self._bridge_sink = bridge_sink
        self._bridge_prepare = bridge_prepare
        self._auto_open = auto_open
        self._publication_guard = publication_guard

    def on_settlement_publication(self, publication: Any) -> None:
        """Publish committed tool revisions that still belong to the live branch."""

        try:
            if self._enabled_reader() is not True:
                return
        except Exception:  # noqa: BLE001 - policy reads fail closed
            return

        scope = getattr(publication, "scope", None)
        revisions = getattr(publication, "revisions", ())
        publication_id = getattr(publication, "publication_id", None)
        if (
            not isinstance(scope, CanvasScope)
            or not revisions
            or not isinstance(publication_id, str)
            or not publication_id.startswith("publication-")
        ):
            return
        if self._publication_guard is not None:
            if not self._publication_guard(publication):
                return
        else:
            current = self._scope_resolver(scope.session_id)
            if (
                current.session_id != scope.session_id
                or current.conversation_id != scope.conversation_id
                or current.ephemeral != scope.ephemeral
                or any(
                    not isinstance(info, CanvasRevisionInfo)
                    or info.origin.message_id not in current.active_message_ids
                    for info in revisions
                )
            ):
                return
        info = revisions[-1]
        with self._lock:
            if self._disposed:
                raise RuntimeError("canvas_publication_authority_disposed")
            receipt = self._publication_receipts.get(publication_id)
            if receipt is None:
                if len(self._publication_receipts) >= _MAX_PUBLICATION_RECEIPTS:
                    delivered = next(
                        (
                            receipt_id
                            for receipt_id, candidate in (
                                self._publication_receipts.items()
                            )
                            if candidate.state_published
                            and candidate.auto_opened
                            and not candidate.auto_open_in_flight
                        ),
                        None,
                    )
                    if delivered is None:
                        raise RuntimeError(
                            "canvas_publication_capacity_exhausted"
                        )
                    # The controller marks its listener delivered only after
                    # this method completes, so fully completed receipts are
                    # the sole replay-safe eviction candidates.
                    self._publication_receipts.pop(delivered, None)
                receipt = _PublicationReceipt()
                self._publication_receipts[publication_id] = receipt
            if not receipt.state_published:
                previous = self._selection.get(scope.session_id)
                preserve_pin = False
                if (
                    previous is not None
                    and not previous.following
                    and not any(
                        revision.parent_revision_id is None for revision in revisions
                    )
                ):
                    try:
                        self._read_exact(
                            replace(
                                scope,
                                selected_canvas_id=previous.canvas_id,
                                selected_revision_id=previous.revision_id,
                            ),
                            previous.canvas_id,
                            previous.revision_id,
                        )
                    except (RuntimeError, ValueError):
                        pass
                    else:
                        preserve_pin = True
                if not preserve_pin:
                    self._selection[scope.session_id] = self._new_selection(
                        scope, info.canvas_id, info.revision_id, True
                    )
                for revision in revisions:
                    self._publish(
                        scope.session_id,
                        revision,
                        "updated"
                        if previous is not None
                        and previous.canvas_id == revision.canvas_id
                        else "selection_changed",
                    )
                    previous = _Selection(
                        revision.canvas_id,
                        revision.revision_id,
                        ephemeral=self._is_temporary(scope),
                    )
                receipt.state_published = True
            if receipt.auto_opened:
                return
            if not any(revision.parent_revision_id is None for revision in revisions):
                receipt.auto_opened = True
                return
            if receipt.auto_open_in_flight:
                raise RuntimeError("canvas_publication_already_opening")
            receipt.auto_open_in_flight = True
        try:
            if self._enabled_reader() is True and self._auto_open is not None:
                self._auto_open(scope.session_id, info)
        except Exception:
            with self._lock:
                receipt.auto_open_in_flight = False
            raise
        with self._lock:
            receipt.auto_open_in_flight = False
            receipt.auto_opened = True

    def _capture_import(
        self, session_id: str, block_arguments: Mapping[str, Any]
    ) -> _ImportCapture:
        scope = self._scope_resolver(session_id)
        self._parsed_block_key(
            scope,
            **{
                key: block_arguments.get(key)
                for key in (
                    "source_message_id",
                    "origin_message_id",
                    "source_turn_id",
                    "block_index",
                    "block_identity",
                )
            },
        )
        with self._lock:
            if self._disposed or self._enabled_reader() is not True:
                raise RuntimeError("canvas_scope_unavailable")
            selected = self._selection.get(session_id)
            selection = (selected.canvas_id, selected.revision_id) if selected else None
            owner = self._canvas_controller.capture_interactive_owner(
                scope, temporary=self._is_temporary(scope)
            )
            parent_profile = None
            if selection is not None and not block_arguments.get("create_new", False):
                parent_profile = self._read_exact(
                    replace(
                        scope,
                        selected_canvas_id=selection[0],
                        selected_revision_id=selection[1],
                    ),
                    selection[0],
                    selection[1],
                ).revision.runtime_profile
            return _ImportCapture(
                scope, selection, owner, self._view_generation, parent_profile
            )

    def _prepare_import(self, capture: _ImportCapture, source: str) -> _PreparedImport:
        plan = self._canvas_controller.prepare_import(
            source,
            temporary=self._is_temporary(capture.scope),
            parent_profile=capture.parent_profile,
        )
        return _PreparedImport(capture, _document_title(source), plan)

    async def import_html_async(
        self,
        *,
        session_id: str,
        source: str,
        _is_current: Callable[[], bool] | None = None,
        **kwargs: Any,
    ) -> CanvasRevisionInfo:
        """Prepare only pure source off-loop; apply under freshly checked authority."""
        if _is_current is not None and not _is_current():
            raise RuntimeError("canvas_scope_unavailable")
        capture = self._capture_import(session_id, kwargs)
        existing = self._apply_import(
            session_id=session_id, source=source, capture=capture, **kwargs
        )
        if existing is not None:
            return existing
        prepared = await self._compilation.run_async(
            lambda: self._prepare_import(capture, source)
        )
        if _is_current is not None and not _is_current():
            raise RuntimeError("canvas_scope_unavailable")
        result = self._apply_import(
            session_id=session_id,
            source=source,
            capture=capture,
            _prepared=prepared,
            **kwargs,
        )
        assert result is not None
        return result

    def import_html(
        self, *, session_id: str, source: str, **kwargs: Any
    ) -> CanvasRevisionInfo:
        """Synchronous import for existing non-interactive callers."""
        capture = self._capture_import(session_id, kwargs)
        existing = self._apply_import(
            session_id=session_id, source=source, capture=capture, **kwargs
        )
        if existing is not None:
            return existing
        prepared = self._compilation.run(lambda: self._prepare_import(capture, source))
        result = self._apply_import(
            session_id=session_id,
            source=source,
            capture=capture,
            _prepared=prepared,
            **kwargs,
        )
        assert result is not None
        return result

    def _apply_import(
        self,
        *,
        session_id: str,
        source: str,
        capture: _ImportCapture,
        create_new: bool = False,
        source_message_id: str | None = None,
        origin_message_id: str | None = None,
        source_turn_id: str | None = None,
        block_index: int | None = None,
        block_identity: str | None = None,
        _prepared: _PreparedImport | None = None,
    ) -> CanvasRevisionInfo | None:
        """Create a revision from an authorized transcript block and select it."""

        scope = capture.scope
        parsed_key = self._parsed_block_key(
            scope,
            source_message_id=source_message_id,
            origin_message_id=origin_message_id,
            source_turn_id=source_turn_id,
            block_index=block_index,
            block_identity=block_identity,
        )
        revision_origin_message_id = (
            origin_message_id or source_message_id or scope.active_message_ids[-1]
        )
        origin_turn_id = source_turn_id or scope.run_id
        with self._lock:
            current = self._scope_resolver(session_id)
            selected = self._selection.get(session_id)
            selection = (selected.canvas_id, selected.revision_id) if selected else None
            if (
                self._disposed
                or self._enabled_reader() is not True
                or self._view_generation != capture.view_generation
                or current.session_id != scope.session_id
                or current.conversation_id != scope.conversation_id
                or current.ephemeral != scope.ephemeral
                or current.active_message_ids != scope.active_message_ids
                or selection != capture.selection
            ):
                raise RuntimeError("canvas_scope_unavailable")
            self._canvas_controller.validate_interactive_owner(
                scope, capture.owner, temporary=self._is_temporary(scope)
            )
            if parsed_key is not None and not create_new:
                prior = self._parsed_block_imports.get(parsed_key)
                if prior is None:
                    persisted = self._canvas_controller.find_interactive_import(
                        scope,
                        origin_message_id=revision_origin_message_id,
                        origin_turn_id=origin_turn_id,
                        content_sha256=sha256_utf8(source),
                        temporary=self._is_temporary(scope),
                    )
                    if persisted is not None:
                        prior = _ParsedBlockImport(
                            persisted.canvas_id,
                            persisted.revision_id,
                            persisted.content_sha256,
                        )
                        self._parsed_block_imports[parsed_key] = prior
                if prior is not None:
                    if prior.content_sha256 != sha256_utf8(source):
                        raise RuntimeError("Canvas block identity changed")
                    selected_scope = replace(
                        scope,
                        selected_canvas_id=prior.canvas_id,
                        selected_revision_id=prior.revision_id,
                    )
                    existing = self._read_exact(
                        selected_scope, prior.canvas_id, prior.revision_id
                    )
                    self._parsed_block_imports.move_to_end(parsed_key)
                    self._selection[session_id] = self._new_selection(
                        scope,
                        existing.revision.canvas_id,
                        existing.revision.revision_id,
                    )
                    return existing.revision
            if _prepared is None:
                return None
            selection = self._selection.get(session_id)
            if not create_new and selection is not None:
                result = self._update(
                    scope,
                    selection.canvas_id,
                    selection.revision_id,
                    source,
                    origin_message_id=revision_origin_message_id,
                    origin_turn_id=origin_turn_id,
                    prepared_plan=_prepared.plan,
                    expected_owner=capture.owner,
                )
                info = result.revision
            else:
                created = self._create(
                    scope,
                    _prepared.title,
                    source,
                    origin_message_id=revision_origin_message_id,
                    origin_turn_id=origin_turn_id,
                    prepared_plan=_prepared.plan,
                    expected_owner=capture.owner,
                )
                info = created.revision
            if parsed_key is not None and not create_new:
                self._parsed_block_imports[parsed_key] = _ParsedBlockImport(
                    info.canvas_id, info.revision_id, info.content_sha256
                )
                self._parsed_block_imports.move_to_end(parsed_key)
                while len(self._parsed_block_imports) > _MAX_PARSED_BLOCK_IMPORTS:
                    self._parsed_block_imports.popitem(last=False)
            self._selection[session_id] = self._new_selection(
                scope, info.canvas_id, info.revision_id
            )
            self._publish(session_id, info, "selection_changed")
            return info

    @staticmethod
    def _parsed_block_key(
        scope: CanvasScope,
        *,
        source_message_id: str | None,
        origin_message_id: str | None,
        source_turn_id: str | None,
        block_index: int | None,
        block_identity: str | None,
    ) -> tuple[str, str, int | str] | None:
        values = (
            source_message_id,
            origin_message_id,
            source_turn_id,
            block_index,
            block_identity,
        )
        if all(value is None for value in values):
            return None
        if (
            not isinstance(source_message_id, str)
            or not source_message_id
            or not isinstance(origin_message_id, str)
            or not origin_message_id
            or origin_message_id not in scope.active_message_ids
        ):
            raise RuntimeError("Canvas source message is not on the active branch")
        if not isinstance(source_turn_id, str) or not source_turn_id:
            raise ValueError("Canvas source turn is invalid")
        if type(block_index) is not int or not 0 <= block_index <= 1024:
            raise ValueError("Canvas block index is invalid")
        if block_identity == f"{source_message_id}:canvas-html:{block_index}":
            return (scope.conversation_id, origin_message_id, block_index)
        if block_identity == f"{source_message_id}:canvas-mermaid:{block_index}":
            return (scope.conversation_id, origin_message_id, f"mermaid:{block_index}")
        raise ValueError("Canvas block identity is invalid")

    def gateway_scope(
        self,
        *,
        session_id: str,
        browser_session_id: str,
        canvas_id: str | None = None,
        revision_id: str | None = None,
        follow_latest: bool = True,
    ) -> CanvasGatewayScope:
        """Select a reachable Canvas and return its source-free browser scope."""

        scope = self._scope_resolver(session_id)
        with self._lock:
            chosen = self._choose(scope, session_id, canvas_id, revision_id)
            self._selection[session_id] = self._new_selection(
                scope,
                chosen.revision.canvas_id,
                chosen.revision.revision_id,
                following=follow_latest,
            )
            event_key = (session_id, chosen.revision.canvas_id)
            prior_events = self._events.get(event_key)
            if prior_events and prior_events[-1].kind == "disconnected":
                prior_events.pop()
                if not prior_events:
                    self._events.pop(event_key, None)
            self._browser_targets[browser_session_id] = CanvasBridgeTarget(
                browser_session_id=browser_session_id,
                session_id=session_id,
                conversation_id=scope.conversation_id,
                active_message_ids=scope.active_message_ids,
                canvas_id=chosen.revision.canvas_id,
                revision_id=chosen.revision.revision_id,
                ephemeral=self._is_temporary(scope),
            )
            self._browser_targets.move_to_end(browser_session_id)
            while len(self._browser_targets) > _MAX_BROWSER_BINDINGS:
                self._browser_targets.popitem(last=False)
            return CanvasGatewayScope(
                browser_session_id=browser_session_id,
                conversation_session_id=session_id,
                canvas_id=chosen.revision.canvas_id,
                revision_id=chosen.revision.revision_id,
            )

    @property
    def profile_snapshot(self) -> ProfileSnapshot:
        """Return the same retained authority used to admit exact revisions."""
        return self._canvas_controller.profile_snapshot

    async def resolve_render_plan(self, scope: CanvasGatewayScope):
        captured = self._selected_scope(scope)
        owner = self._canvas_controller.capture_interactive_owner(
            captured, temporary=self._is_temporary(captured)
        )
        read = self._read_exact(captured, scope.canvas_id, scope.revision_id)
        snapshot = self._canvas_controller.profile_snapshot
        from .profiles import resolve_profile

        resolved = resolve_profile(
            snapshot,
            operation="load",
            parent_profile=read.revision.runtime_profile,
            has_diagrams=False,
        )
        if not resolved.executable:
            raise UnsupportedCanvasRuntimeProfile("unsupported Canvas runtime profile")
        plan = await self._compilation.run_async(
            lambda: compile_canvas_document(
                read.source, runtime_profile=resolved.profile_id, snapshot=snapshot
            )
        )
        current = self._selected_scope(scope)
        if (
            self._disposed
            or self._enabled_reader() is not True
            or current.conversation_id != captured.conversation_id
            or current.ephemeral != captured.ephemeral
            or current.active_message_ids != captured.active_message_ids
        ):
            raise RuntimeError("canvas_scope_unavailable")
        self._canvas_controller.validate_interactive_owner(
            captured, owner, temporary=self._is_temporary(captured)
        )
        return plan

    def control_scope_snapshot(self, scope: CanvasGatewayScope) -> CanvasScope:
        """Return the exact active branch scope for the private served channel."""

        canvas_scope = self._scope_resolver(scope.conversation_session_id)
        with self._lock:
            selection = self._selection.get(scope.conversation_session_id)
            if selection is None:
                return canvas_scope
            selected_scope = replace(
                canvas_scope,
                selected_canvas_id=selection.canvas_id,
                selected_revision_id=selection.revision_id,
            )
            target = self._browser_targets.get(scope.browser_session_id)
            if target is not None:
                self._browser_targets[scope.browser_session_id] = CanvasBridgeTarget(
                    browser_session_id=scope.browser_session_id,
                    session_id=canvas_scope.session_id,
                    conversation_id=canvas_scope.conversation_id,
                    active_message_ids=canvas_scope.active_message_ids,
                    canvas_id=selection.canvas_id,
                    revision_id=selection.revision_id,
                    ephemeral=self._is_temporary(canvas_scope),
                )
            return selected_scope

    def read_source(self, scope: CanvasGatewayScope) -> CanvasSourceResponse:
        read = self._read_gateway(scope)
        return CanvasSourceResponse(
            read.source, read.revision.content_sha256, read.revision.runtime_profile
        )

    def describe_selection(self, scope: CanvasGatewayScope) -> CanvasGatewayProjection:
        canvas_scope = self._selected_scope(scope)
        displayed = self._read_exact(canvas_scope, scope.canvas_id, scope.revision_id)
        items = self._list(
            replace(
                canvas_scope,
                selected_canvas_id=None,
                selected_revision_id=None,
            )
        )
        selection = self._selection.get(scope.conversation_session_id)
        return CanvasGatewayProjection(
            scope=scope,
            options=tuple(
                CanvasGatewayOption(item.canvas_id, item.revision_id, item.title)
                for item in items
            ),
            title=displayed.revision.title,
            sequence=displayed.revision.sequence,
            parent_revision_id=displayed.revision.parent_revision_id,
            source_bytes=displayed.revision.source_bytes,
            content_sha256=displayed.revision.content_sha256,
            origin_message_id=displayed.revision.origin.message_id,
            origin_turn_id=displayed.revision.origin.run_id,
            temporary=self._is_temporary(canvas_scope),
            following=selection.following if selection is not None else True,
        )

    def navigate(
        self,
        scope: CanvasGatewayScope,
        *,
        action: str,
        canvas_id: str | None = None,
        title: str | None = None,
    ) -> CanvasGatewayNavigation:
        """Apply one server-owned select/pin/follow/previous/rename transition."""

        session_id = scope.conversation_session_id
        canvas_scope = self._selected_scope(scope)
        with self._lock:
            following = self._selection.get(
                session_id,
                _Selection(
                    scope.canvas_id,
                    scope.revision_id,
                    ephemeral=self._is_temporary(canvas_scope),
                ),
            ).following
            if action == "select":
                if not canvas_id:
                    raise ValueError("Canvas selection is required")
                current = self._choose(canvas_scope, session_id, canvas_id, None)
                following = True
            elif action == "follow":
                current = self._choose(canvas_scope, session_id, scope.canvas_id, None)
                following = True
            else:
                current = self._read_exact(
                    canvas_scope, scope.canvas_id, scope.revision_id
                )
                if action == "pin":
                    following = False
                elif action == "previous":
                    parent = current.revision.parent_revision_id
                    if parent is None:
                        raise ValueError("Previous revision is unavailable")
                    current = self._read_exact(canvas_scope, scope.canvas_id, parent)
                    following = False
                elif action == "rename":
                    validated = _validated_title(title if title is not None else "")
                    current = self._rename(canvas_scope, current, validated)
                else:
                    raise ValueError("Unsupported Canvas navigation")
            self._selection[session_id] = self._new_selection(
                canvas_scope,
                current.revision.canvas_id,
                current.revision.revision_id,
                following,
            )
            next_scope = replace(
                scope,
                canvas_id=current.revision.canvas_id,
                revision_id=current.revision.revision_id,
            )
            return CanvasGatewayNavigation(
                next_scope, self.describe_selection(next_scope)
            )

    def sync_live_context(self, session_id: str | None) -> None:
        """Publish the reachable head after a real session or branch transition."""

        invalidated: list[str] = []
        with self._lock:
            for stale_session_id in tuple(self._selection):
                if stale_session_id != session_id:
                    invalidated.extend(
                        self._invalidate_unreachable_selection(stale_session_id)
                    )
            if session_id is None or self._selection.get(session_id) is None:
                self._revoke_browser_targets(invalidated)
                return
        scope = self._scope_resolver(session_id)
        with self._lock:
            selection = self._selection.get(session_id)
            if selection is None:
                return
            items = self._list(
                replace(scope, selected_canvas_id=None, selected_revision_id=None)
            )
            item = next(
                (
                    candidate
                    for candidate in items
                    if candidate.canvas_id == selection.canvas_id
                ),
                None,
            )
            selected_reachable = True
            try:
                self._read_exact(
                    scope, selection.canvas_id, selection.revision_id
                )
            except (RuntimeError, ValueError):
                selected_reachable = False
            if item is None or (not selection.following and not selected_reachable):
                invalidated.extend(
                    self._invalidate_unreachable_selection(session_id)
                )
                self._revoke_browser_targets(invalidated)
                return
            if item.revision_id == selection.revision_id:
                self._revoke_browser_targets(invalidated)
                return
            reachable = self._read_exact(scope, item.canvas_id, item.revision_id)
            if selection.following:
                self._selection[session_id] = self._new_selection(
                    scope, item.canvas_id, item.revision_id, True
                )
            self._publish(session_id, reachable.revision, "selection_changed")
        self._revoke_browser_targets(invalidated)

    def _invalidate_unreachable_selection(self, session_id: str) -> list[str]:
        """Drop one stale selection and publish a source-free terminal event."""

        selection = self._selection.pop(session_id, None)
        if selection is None:
            return []
        browser_ids = [
            browser_id
            for browser_id, target in self._browser_targets.items()
            if target.session_id == session_id
            and target.canvas_id == selection.canvas_id
        ]
        for browser_id in browser_ids:
            self._browser_targets.pop(browser_id, None)
        self._events.setdefault((session_id, selection.canvas_id), []).append(
            CanvasGatewayEvent(
                f"event-{uuid4().hex}",
                "disconnected",
                selection.canvas_id,
                selection.revision_id,
                {"notice": "unavailable_on_branch"},
            )
        )
        return browser_ids

    def _revoke_browser_targets(self, browser_ids: list[str]) -> None:
        invalidator = self._gateway_invalidator
        if invalidator is None:
            return
        for browser_id in browser_ids:
            invalidator(browser_id)

    def read_events(
        self, scope: CanvasGatewayScope, *, after_event_id: str | None
    ) -> tuple[CanvasGatewayEvent, ...]:
        events = tuple(
            self._events.get((scope.conversation_session_id, scope.canvas_id), ())
        )
        if after_event_id is None:
            return events[-1:]
        for index, event in enumerate(events):
            if event.event_id == after_event_id:
                return events[index + 1 :]
        return events[-1:]

    def confirm_bridge(
        self,
        scope: CanvasGatewayScope,
        request: BridgeConfirmationRequest,
        *,
        settlement: CanvasBridgeSettlementLease,
        preparation: object | None = None,
    ) -> BridgeConfirmationResponse:
        if not request.approved:
            return BridgeConfirmationResponse(request.request.request_id, "cancelled")
        if (
            not isinstance(preparation, _PreparedNativeBridge)
            or preparation.request_id != request.request.request_id
            or preparation.kind != request.request.kind
        ):
            return BridgeConfirmationResponse(request.request.request_id, "refused")
        target = preparation.target
        if not self._bridge_target_is_current(scope, target):
            return BridgeConfirmationResponse(request.request.request_id, "refused")
        try:
            if request.request.kind == "submit":
                if preparation.apply_submit is None:
                    return BridgeConfirmationResponse(request.request.request_id, "cancelled")
                text = request.request.submit_text()
                effect = lambda: self._apply_bridge_effect(
                    scope, target, text, preparation.apply_submit
                )
            else:
                request.request.download_payload()
                effect = lambda: self._apply_passive_download_approval(scope, target)
            if settlement.try_settle(effect):
                return BridgeConfirmationResponse(request.request.request_id, "confirmed")
        except RuntimeError:
            pass
        return BridgeConfirmationResponse(request.request.request_id, "refused")

    def prepare_bridge(
        self,
        scope: CanvasGatewayScope,
        request: Any,
    ) -> tuple[BridgePreparationResponse, object]:
        """Capture the exact composer before trusted UI exposes a confirmation."""

        from .models import CanvasBridgeRequest

        if not isinstance(request, CanvasBridgeRequest):
            raise TypeError("Canvas bridge preparation requires a validated request")
        target = self._browser_targets.get(scope.browser_session_id)
        if target is None or not self._bridge_target_is_current(scope, target):
            raise RuntimeError("Canvas bridge target is unavailable")
        projection = self.describe_selection(scope)
        if projection.scope != scope:
            raise RuntimeError("Canvas bridge target is unavailable")
        if request.kind == "submit":
            apply_submit = None
            if self._bridge_prepare is not None:
                apply_submit = self._bridge_prepare(target)
            elif self._bridge_sink is not None:
                apply_submit = lambda text: self._bridge_sink(target, text)
            complete_text = request.submit_text()
            presentation = BridgePreparationResponse(
                request_id=request.request_id,
                kind=request.kind,
                conversation_id=target.conversation_id,
                canvas_id=target.canvas_id,
                revision_id=target.revision_id,
                canvas_title=projection.title,
                revision_number=projection.sequence,
                complete_text=complete_text,
                byte_size=len(complete_text.encode("utf-8")),
            )
        else:
            download = request.download_payload()
            apply_submit = None
            presentation = BridgePreparationResponse(
                request_id=request.request_id,
                kind=request.kind,
                conversation_id=target.conversation_id,
                canvas_id=target.canvas_id,
                revision_id=target.revision_id,
                canvas_title=projection.title,
                revision_number=projection.sequence,
                complete_text=download.text_preview,
                filename=download.filename,
                mime_type=download.mime_type,
                byte_size=len(download.data),
            )
        return presentation, _PreparedNativeBridge(
            target=target,
            request_id=request.request_id,
            kind=request.kind,
            apply_submit=apply_submit,
        )

    def _apply_bridge_effect(
        self,
        scope: CanvasGatewayScope,
        target: CanvasBridgeTarget,
        text: str,
        apply_submit: Callable[[str], None],
    ) -> None:
        """Revalidate inside settlement immediately before the composer effect."""

        if not self._bridge_target_is_current(scope, target):
            raise RuntimeError("Canvas bridge target is unavailable")
        apply_submit(text)

    def _apply_passive_download_approval(
        self, scope: CanvasGatewayScope, target: CanvasBridgeTarget
    ) -> None:
        """Linearize browser-owned passive download approval against live scope."""

        if not self._bridge_target_is_current(scope, target):
            raise RuntimeError("Canvas bridge target is unavailable")

    def _bridge_target_is_current(
        self, scope: CanvasGatewayScope, target: CanvasBridgeTarget
    ) -> bool:
        if (
            target.browser_session_id != scope.browser_session_id
            or target.session_id != scope.conversation_session_id
            or target.canvas_id != scope.canvas_id
            or target.revision_id != scope.revision_id
        ):
            return False
        try:
            current = self._scope_resolver(target.session_id)
        except RuntimeError:
            return False
        return (
            current.session_id == target.session_id
            and current.conversation_id == target.conversation_id
            and current.ephemeral == target.ephemeral
            and current.active_message_ids == target.active_message_ids
        )

    def _selected_scope(self, gateway_scope: CanvasGatewayScope) -> CanvasScope:
        scope = self._scope_resolver(gateway_scope.conversation_session_id)
        return replace(
            scope,
            selected_canvas_id=gateway_scope.canvas_id,
            selected_revision_id=gateway_scope.revision_id,
        )

    def _read_gateway(self, scope: CanvasGatewayScope) -> CanvasReadResult:
        return self._read_exact(
            self._selected_scope(scope), scope.canvas_id, scope.revision_id
        )

    def _create(
        self,
        scope: CanvasScope,
        title: str,
        source: str,
        *,
        origin_message_id: str,
        origin_turn_id: str,
        prepared_plan: PreparedCanvasDocument,
        expected_owner: Any,
    ) -> Any:
        result = self._canvas_controller.interactive_create_canvas(
            scope,
            origin_message_id=origin_message_id,
            origin_turn_id=origin_turn_id,
            title=title,
            html=source,
            temporary=self._is_temporary(scope),
            _preparation=prepared_plan,
            _expected_owner=expected_owner,
        )
        return type(
            "InteractiveCreate",
            (),
            {
                "revision": result.revision,
                "source": source,
                "compatibility_issues": result.compatibility_issues,
            },
        )()

    def _update(
        self,
        scope: CanvasScope,
        canvas_id: str,
        parent_id: str,
        source: str,
        *,
        origin_message_id: str,
        origin_turn_id: str,
        prepared_plan: PreparedCanvasDocument,
        expected_owner: Any,
    ):
        result = self._canvas_controller.interactive_update_canvas(
            scope,
            origin_message_id=origin_message_id,
            origin_turn_id=origin_turn_id,
            canvas_id=canvas_id,
            expected_parent_revision_id=parent_id,
            html=source,
            temporary=self._is_temporary(scope),
            _preparation=prepared_plan,
            _expected_owner=expected_owner,
        )
        if not hasattr(result, "revision"):
            raise RuntimeError("Canvas changed before import")
        return result

    def _rename(
        self, scope: CanvasScope, current: CanvasReadResult, title: str
    ) -> CanvasReadResult:
        result = self._canvas_controller.interactive_rename_canvas(
            scope,
            origin_message_id=scope.active_message_ids[-1],
            canvas_id=current.revision.canvas_id,
            expected_parent_revision_id=current.revision.revision_id,
            title=title,
            temporary=self._is_temporary(scope),
        )
        if not hasattr(result, "revision"):
            raise RuntimeError("Canvas changed before rename")
        return self._read_exact(
            replace(
                scope,
                selected_canvas_id=result.revision.canvas_id,
                selected_revision_id=result.revision.revision_id,
            ),
            result.revision.canvas_id,
            result.revision.revision_id,
        )

    def _list(self, scope: CanvasScope):
        return self._canvas_controller.list_session_canvases(
            scope, temporary=self._is_temporary(scope)
        )

    def _choose(
        self,
        scope: CanvasScope,
        session_id: str,
        canvas_id: str | None,
        revision_id: str | None,
    ) -> CanvasReadResult:
        if canvas_id is None:
            selected = self._selection.get(session_id)
            canvas_id = selected.canvas_id if selected else None
        items = self._list(
            replace(scope, selected_canvas_id=None, selected_revision_id=None)
        )
        if canvas_id is None and items:
            canvas_id = items[0].canvas_id
        if canvas_id is None:
            raise ValueError("No Canvas is available")
        if revision_id is None:
            item = next((item for item in items if item.canvas_id == canvas_id), None)
            if item is None:
                raise ValueError("Canvas is not reachable")
            revision_id = item.revision_id
        return self._read_exact(scope, canvas_id, revision_id)

    def _read_exact(
        self, scope: CanvasScope, canvas_id: str, revision_id: str
    ) -> CanvasReadResult:
        selected = replace(
            scope, selected_canvas_id=canvas_id, selected_revision_id=revision_id
        )
        return self._canvas_controller.read_session_canvas(
            selected, canvas_id, temporary=self._is_temporary(scope)
        )

    def _publish(self, session_id: str, info: CanvasRevisionInfo, kind: str) -> None:
        metadata = {
            "title": info.title,
            "sequence": info.sequence,
            "source_bytes": info.source_bytes,
            "content_sha256": info.content_sha256,
            "temporary": self._is_temporary(self._scope_resolver(session_id)),
            "origin_message_id": info.origin.message_id,
            "origin_turn_id": info.origin.run_id,
        }
        self._events.setdefault((session_id, info.canvas_id), []).append(
            CanvasGatewayEvent(
                f"event-{uuid4().hex}", kind, info.canvas_id, info.revision_id, metadata
            )
        )

    def _is_temporary(self, scope: CanvasScope) -> bool:
        if type(scope.ephemeral) is not bool:
            raise RuntimeError("canvas_scope_unavailable")
        return scope.ephemeral
