"""Pure display-state contracts for the Library Browse ▸ Media canvas."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence

from rich.cells import cell_len, chop_cells

from tldw_chatbook.Workspaces.conversation_browser_state import (
    format_console_relative_age,
)
from tldw_chatbook.Library.library_pager_state import PageFreshness
from tldw_chatbook.Library.library_shell_state import library_choice_label

LIBRARY_MEDIA_EMPTY_COPY = (
    "No media in your Library yet. Import something to see it here."
)

# task-4025: the Trash view's honest empty state -- present tense, no
# promise of anything beyond what the surface does (items land here on
# delete and leave on restore).
LIBRARY_MEDIA_TRASH_EMPTY_COPY = (
    "Trash is empty. Items you delete from Media land here."
)

# task-4025 (F-018): every disabled Library action says why -- the Trash
# view's "Restore" action has three honest disabled reasons (still
# loading vs. the fetch failed vs. genuinely nothing there) plus its
# enabled description, mirroring the Export/Delete-selected tooltip pairs
# in library_shell_state.py. The error reason exists because a failed
# fetch also leaves zero rows -- without it the tooltip claimed "Nothing
# in Trash" for a Trash that merely could not be read (PR-1505 review).
LIBRARY_MEDIA_TRASH_RESTORE_TOOLTIP = "Restore the selected item to your Library."
LIBRARY_MEDIA_TRASH_RESTORE_DISABLED_EMPTY_TOOLTIP = "Nothing in Trash to restore."
LIBRARY_MEDIA_TRASH_RESTORE_DISABLED_LOADING_TOOLTIP = "Trash is still loading."
LIBRARY_MEDIA_TRASH_RESTORE_DISABLED_ERROR_TOOLTIP = "Trash could not be loaded."

LIBRARY_MEDIA_BROWSE_PAGE_SIZE = 20
#: Terminal CELLS of a match-reason keyword a row shows before eliding
#: (task-28008). It keeps the line SHORT; it does not make it fit
#: everywhere. At the Items pane's 36-cell floor a keyword row still clips
#: at the pane edge (pinned by
#: ``test_keyword_reason_clips_at_the_36_cell_items_floor``), and an
#: analysed + keyword row clips at the default width too.
#:
#: task-31955: cells, not code points. Ten CJK characters paint TWENTY
#: cells, so a code-point cap handed a CJK keyword twice the budget every
#: other keyword got.
_KEYWORD_REASON_CELLS = 10
_SQLITE_INTEGER_MAX = 2**63 - 1
_MEDIA_BROWSE_SORTS = frozenset(
    {
        "date_desc",
        "date_asc",
        "title_asc",
        "title_desc",
        "last_modified_asc",
        "last_modified_desc",
        "relevance",
    }
)

#: task-28013: the sort values the media browse chooser offers, in display
#: order, each mapped to its user-facing label. A deliberate subset of
#: ``_MEDIA_BROWSE_SORTS`` -- "relevance" is query-only (the scope validator
#: downgrades it without a query) so it is not a manual pick, and the
#: date_* pair duplicates last_modified_* for this local source.
MEDIA_SORT_CHOICES = (
    ("last_modified_desc", "Newest"),
    ("last_modified_asc", "Oldest"),
    ("title_asc", "Title A-Z"),
    ("title_desc", "Title Z-A"),
)
#: The exact Library Media browse row contract (task-28008). ``has_analysis``
#: is projected in SQL from the newest ``DocumentVersions`` row, so the list
#: and the Reader can never disagree about whether an item is analysed.
#: ``reviewed`` is NOT a media-DB fact: the projection leaves it ``None`` and
#: the screen decorates it from the active review set (``None`` = no active
#: set; ``False``/``True`` = in the set, not-yet/reviewed). Keyword match
#: reasons stay a per-query side channel, deliberately not an eighth key.
_MEDIA_SUMMARY_KEYS = frozenset(
    {
        "id",
        "backing_media_id",
        "title",
        "media_type",
        "updated_at",
        "has_analysis",
        "reviewed",
    }
)
_MEDIA_TRASH_SUMMARY_KEYS = frozenset(
    {"id", "backing_media_id", "title", "media_type", "trash_date"}
)
_MEDIA_TRASH_ENVELOPE_KEYS = frozenset({"items", "total", "limit", "offset", "types"})

_ID_KEYS = ("id", "media_id", "uuid")
_TYPE_KEYS = ("type", "media_type")
_UPDATED_KEYS = ("last_modified", "ingestion_date", "date", "updated_at")


@dataclass(frozen=True)
class MediaBrowseScope:
    """One immutable exact page request for the local Library Media source."""

    query: str = ""
    media_type: str | None = None
    sort_by: str = "last_modified_desc"
    page: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.query, str):
            raise TypeError("query must be a string.")
        if self.media_type is not None and not isinstance(self.media_type, str):
            raise TypeError("media_type must be a string or None.")
        if not isinstance(self.sort_by, str):
            raise TypeError("sort_by must be a string.")
        if type(self.page) is not int or self.page < 1:
            raise ValueError("page must be a positive integer.")
        if (self.page - 1) * LIBRARY_MEDIA_BROWSE_PAGE_SIZE > _SQLITE_INTEGER_MAX:
            raise ValueError("page offset exceeds SQLite's integer range.")

        query = self.query.strip()
        media_type = self.media_type
        if media_type is not None and not media_type.strip():
            media_type = None
        sort_by = self.sort_by.strip().lower()
        if sort_by not in _MEDIA_BROWSE_SORTS:
            raise ValueError("sort_by is not supported for Media browsing.")
        if sort_by == "relevance" and not query:
            sort_by = "last_modified_desc"
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "media_type", media_type)
        object.__setattr__(self, "sort_by", sort_by)

    @property
    def page_size(self) -> int:
        return LIBRARY_MEDIA_BROWSE_PAGE_SIZE

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.page_size

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            (self.query, self.media_type, self.sort_by, self.page),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def with_page(self, page: int) -> "MediaBrowseScope":
        return replace(self, page=page)

    def same_except_page(self, other: "MediaBrowseScope") -> bool:
        return isinstance(other, MediaBrowseScope) and self.with_page(
            1
        ) == other.with_page(1)


def _freeze_media_summary_value(value: Any) -> Any:
    if value is None or type(value) in {str, bool, int, float}:
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise TypeError("Media summary mappings require string keys.")
        return MappingProxyType(
            {key: _freeze_media_summary_value(item) for key, item in value.items()}
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_freeze_media_summary_value(item) for item in value)
    raise TypeError("Media summary values must be JSON-like immutable data.")


def library_media_int_backing_id(media_id: object) -> int | None:
    """The positive integer backing id behind a Library media display id.

    task-31962: ``library_screen`` grew three spellings of this one
    coercion (the row re-projection's, the review-selected handler's inline
    ``rsplit``, and the review cursor's ``int()``), which is how the next
    change to the id shape half-lands. This is the single owner.

    Args:
        media_id: A canonical ``local:media:<id>`` display id, a bare
            integer id in either text or int form, or anything else.

    Returns:
        The positive backing id, or ``None`` when the value carries none --
        a legacy ``media-<n>`` row id, an unparseable tail, ``None``, or a
        non-positive id (no media row has one).
    """
    if media_id is None:
        return None
    try:
        backing_id = int(str(media_id).rsplit(":", 1)[-1])
    except (TypeError, ValueError):
        return None
    return backing_id if backing_id > 0 else None


def validate_media_browse_items(
    items: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], ...]:
    """Validate and detach exact seven-key Library Media summary rows."""
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes, bytearray)):
        raise TypeError("Media browse result items must be a sequence.")
    stable_ids: set[str] = set()
    backing_ids: set[int] = set()
    frozen: list[Mapping[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise TypeError("Media browse result items must be mappings.")
        if set(item) != _MEDIA_SUMMARY_KEYS:
            raise ValueError(
                "Media browse items must contain exactly seven summary keys."
            )
        if type(item["has_analysis"]) is not bool:
            raise TypeError("has_analysis must be an exact bool.")
        if item["reviewed"] is not None and type(item["reviewed"]) is not bool:
            raise TypeError("reviewed must be True, False or None.")
        backing_id = item["backing_media_id"]
        if type(backing_id) is not int or backing_id < 1:
            raise ValueError("backing_media_id must be a positive integer.")
        stable_id = item["id"]
        if type(stable_id) is not str or stable_id != f"local:media:{backing_id}":
            raise ValueError("id must match the canonical backing_media_id.")
        if stable_id in stable_ids or backing_id in backing_ids:
            raise ValueError("Media browse identities must be page-unique.")
        stable_ids.add(stable_id)
        backing_ids.add(backing_id)
        frozen.append(
            MappingProxyType(
                {key: _freeze_media_summary_value(item[key]) for key in item}
            )
        )
    return tuple(frozen)


@dataclass(frozen=True)
class MediaBrowseResult:
    """One exact, immutable Library Media page returned by the service."""

    scope: MediaBrowseScope
    items: tuple[Mapping[str, Any], ...]
    total: int
    limit: int
    offset: int
    #: task-28008: row id -> the keyword that put an OTHERWISE invisible row
    #: on this page. Deliberately NOT an eighth summary key: the summary
    #: contract describes a row's own identity, which is the same whatever
    #: was typed, while a match reason is a fact about THIS query. It rides
    #: the page envelope instead, the way ``analysis_action_reason`` rides
    #: the canvas presentation. Empty whenever nothing needs explaining.
    match_reasons: Mapping[str, str] = MappingProxyType({})

    def __post_init__(self) -> None:
        if not isinstance(self.scope, MediaBrowseScope):
            raise TypeError("scope must be a MediaBrowseScope.")
        for field_name, value, minimum in (
            ("total", self.total, 0),
            ("limit", self.limit, 1),
            ("offset", self.offset, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(
                    f"{field_name} must be an integer of at least {minimum}."
                )
        if self.limit != self.scope.page_size:
            raise ValueError("limit must match the requested page size.")
        if self.offset != self.scope.offset:
            raise ValueError("offset must match the requested page offset.")
        frozen_items = validate_media_browse_items(self.items)
        expected_count = min(self.limit, max(self.total - self.offset, 0))
        if len(frozen_items) != expected_count:
            raise ValueError("Media browse result item count is invalid for this page.")
        object.__setattr__(self, "items", frozen_items)
        reasons = self.match_reasons
        if not isinstance(reasons, Mapping):
            raise TypeError("match_reasons must be a mapping.")
        if any(
            type(key) is not str
            or type(value) is not str
            or not key
            or not value.strip()
            for key, value in reasons.items()
        ):
            raise ValueError("match_reasons must map row ids to non-empty text.")
        object.__setattr__(self, "match_reasons", MappingProxyType(dict(reasons)))

    @property
    def last_page(self) -> int:
        return max(1, (self.total + self.limit - 1) // self.limit)

    @property
    def out_of_range(self) -> bool:
        return self.scope.page > self.last_page


def build_media_browse_result(
    scope: MediaBrowseScope, payload: Mapping[str, Any]
) -> MediaBrowseResult:
    """Build a fail-closed exact page from the Library summary envelope."""
    if not isinstance(payload, Mapping):
        raise TypeError("Media browse result must be a mapping.")
    for key in ("items", "total", "limit", "offset"):
        if key not in payload:
            raise ValueError(f"Media browse result is missing {key}.")
    raw_items = payload["items"]
    if not isinstance(raw_items, Sequence) or isinstance(
        raw_items, (str, bytes, bytearray)
    ):
        raise TypeError("Media browse result items must be a sequence.")
    return MediaBrowseResult(
        scope=scope,
        items=tuple(raw_items),
        total=payload["total"],
        limit=payload["limit"],
        offset=payload["offset"],
        match_reasons=payload.get("match_reasons") or {},
    )


@dataclass(frozen=True)
class MediaTrashScope:
    """One immutable exact-page request for the local Media Trash source."""

    query: str = ""
    media_type: str | None = None
    page: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.query, str):
            raise TypeError("query must be a string.")
        if self.media_type is not None and not isinstance(self.media_type, str):
            raise TypeError("media_type must be a string or None.")
        if type(self.page) is not int or self.page < 1:
            raise ValueError("page must be a positive integer.")
        if (self.page - 1) * LIBRARY_MEDIA_BROWSE_PAGE_SIZE > _SQLITE_INTEGER_MAX:
            raise ValueError("page offset exceeds SQLite's integer range.")

        query = self.query.strip()
        if "\x00" in query:
            raise ValueError("query cannot contain NUL.")
        if len(query) > 200:
            raise ValueError("query is limited to 200 characters.")
        media_type = self.media_type.strip() if self.media_type is not None else None
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "media_type", media_type or None)

    @property
    def page_size(self) -> int:
        return LIBRARY_MEDIA_BROWSE_PAGE_SIZE

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.page_size

    def with_page(self, page: int) -> "MediaTrashScope":
        return replace(self, page=page)

    def same_except_page(self, other: "MediaTrashScope") -> bool:
        return isinstance(other, MediaTrashScope) and self.with_page(
            1
        ) == other.with_page(1)


def _validate_media_trash_items(
    items: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes, bytearray)):
        raise TypeError("Media Trash items must be a sequence.")
    stable_ids: set[str] = set()
    backing_ids: set[int] = set()
    frozen: list[Mapping[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise TypeError("Media Trash items must be mappings.")
        if set(item) != _MEDIA_TRASH_SUMMARY_KEYS:
            raise ValueError("Media Trash items must contain exactly five keys.")

        backing_id = item["backing_media_id"]
        if type(backing_id) is not int or backing_id < 1:
            raise ValueError("backing_media_id must be a positive integer.")
        stable_id = item["id"]
        if type(stable_id) is not str or stable_id != f"local:media:{backing_id}":
            raise ValueError("id must be the canonical backing_media_id identity.")
        if stable_id in stable_ids or backing_id in backing_ids:
            raise ValueError("Media Trash identities must be page-unique.")

        title = item["title"]
        if type(title) is not str or not title.strip() or title != title.strip():
            raise ValueError("title must be non-empty trimmed text.")
        media_type = item["media_type"]
        if media_type is not None and (
            type(media_type) is not str
            or not media_type
            or media_type != media_type.strip()
        ):
            raise ValueError("media_type must be trimmed non-empty text or None.")
        trash_date = item["trash_date"]
        if trash_date is not None:
            if type(trash_date) is not str or trash_date != trash_date.strip():
                raise TypeError("trash_date must be an ISO timestamp or None.")
            if len(trash_date) <= 10 or trash_date[10] not in {"T", " "}:
                raise ValueError("trash_date must be an ISO timestamp or None.")
            try:
                datetime.fromisoformat(trash_date.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(
                    "trash_date must be an ISO timestamp or None."
                ) from exc

        stable_ids.add(stable_id)
        backing_ids.add(backing_id)
        frozen.append(MappingProxyType(dict(item)))
    return tuple(frozen)


@dataclass(frozen=True)
class MediaTrashResult:
    """One exact immutable page returned by the local Media Trash service."""

    scope: MediaTrashScope
    items: tuple[Mapping[str, Any], ...]
    total: int
    limit: int
    offset: int
    types: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.scope, MediaTrashScope):
            raise TypeError("scope must be a MediaTrashScope.")
        for field_name, value, minimum in (
            ("total", self.total, 0),
            ("limit", self.limit, 1),
            ("offset", self.offset, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(
                    f"{field_name} must be an integer of at least {minimum}."
                )
        if self.limit != self.scope.page_size:
            raise ValueError("limit must match the requested page size.")
        if self.offset != self.scope.offset:
            raise ValueError("offset must match the requested page offset.")

        frozen_items = _validate_media_trash_items(self.items)
        expected_count = min(self.limit, max(self.total - self.offset, 0))
        if len(frozen_items) != expected_count:
            raise ValueError("Media Trash item count is invalid for this page.")
        if type(self.types) is not tuple or any(
            type(value) is not str or not value or value != value.strip()
            for value in self.types
        ):
            raise ValueError("types must be nonblank trimmed strings.")
        if self.types != tuple(sorted(set(self.types))):
            raise ValueError("types must be sorted and unique.")
        object.__setattr__(self, "items", frozen_items)

    @property
    def last_page(self) -> int:
        return max(1, (self.total + self.limit - 1) // self.limit)

    @property
    def out_of_range(self) -> bool:
        return self.scope.page > self.last_page


def build_media_trash_result(
    scope: MediaTrashScope, payload: Mapping[str, Any]
) -> MediaTrashResult:
    """Build a fail-closed exact Trash page from the canonical envelope."""
    if not isinstance(scope, MediaTrashScope):
        raise TypeError("scope must be a MediaTrashScope.")
    if not isinstance(payload, Mapping):
        raise TypeError("Media Trash result must be a mapping.")
    if set(payload) != _MEDIA_TRASH_ENVELOPE_KEYS:
        raise ValueError("Media Trash result must contain exactly five keys.")
    raw_items = payload["items"]
    if not isinstance(raw_items, Sequence) or isinstance(
        raw_items, (str, bytes, bytearray)
    ):
        raise TypeError("Media Trash items must be a sequence.")
    raw_types = payload["types"]
    if not isinstance(raw_types, Sequence) or isinstance(
        raw_types, (str, bytes, bytearray)
    ):
        raise TypeError("Media Trash types must be a sequence.")
    return MediaTrashResult(
        scope=scope,
        items=tuple(raw_items),
        total=payload["total"],
        limit=payload["limit"],
        offset=payload["offset"],
        types=tuple(raw_types),
    )


MediaTrashRequestOrigin = Literal[
    "entry", "search", "type", "previous", "next", "retry", "mutation"
]
_MEDIA_TRASH_REQUEST_ORIGINS = frozenset(
    {"entry", "search", "type", "previous", "next", "retry", "mutation"}
)
_MEDIA_TRASH_MUTATION_STALE_COPY = "List may be out of date."


@dataclass(frozen=True)
class MediaTrashMutationTarget:
    """Full immutable identity captured before a Trash mutation."""

    stable_id: str
    backing_media_id: int
    title: str
    media_type: str | None
    trash_date: str | None
    page_index: int


@dataclass(frozen=True)
class MediaTrashBrowseState:
    """Complete immutable state owned by the Media Trash page source."""

    requested_scope: MediaTrashScope = MediaTrashScope()
    applied_result: MediaTrashResult | None = None
    retained_items: tuple[Mapping[str, Any], ...] = ()
    types: tuple[str, ...] = ()
    freshness: PageFreshness = "uninitialized"
    loading: bool = False
    error_copy: str = ""
    stale_copy: str = ""
    selected_id: str = ""
    confirmation_target: MediaTrashMutationTarget | None = None
    mutation_pending: bool = False
    request_origin: MediaTrashRequestOrigin = "entry"
    failed_scope: MediaTrashScope | None = None
    failed_origin: MediaTrashRequestOrigin | None = None
    committed_notice: str = ""


def _require_media_trash_state(state: MediaTrashBrowseState) -> None:
    if not isinstance(state, MediaTrashBrowseState):
        raise TypeError("state must be a MediaTrashBrowseState.")


def _require_media_trash_origin(origin: str) -> None:
    if origin not in _MEDIA_TRASH_REQUEST_ORIGINS:
        raise ValueError("origin is not a supported Media Trash request origin.")


def begin_media_trash_request(
    state: MediaTrashBrowseState,
    scope: MediaTrashScope,
    *,
    origin: MediaTrashRequestOrigin,
) -> MediaTrashBrowseState:
    """Begin one immutable exact-page request and clear page-local selection."""
    _require_media_trash_state(state)
    if not isinstance(scope, MediaTrashScope):
        raise TypeError("scope must be a MediaTrashScope.")
    _require_media_trash_origin(origin)
    if state.mutation_pending:
        raise ValueError("a Media Trash mutation is still pending.")
    return replace(
        state,
        requested_scope=scope,
        loading=True,
        error_copy="",
        selected_id="",
        confirmation_target=None,
        request_origin=origin,
        failed_scope=None,
        failed_origin=None,
    )


def apply_media_trash_result(
    state: MediaTrashBrowseState, result: MediaTrashResult
) -> MediaTrashBrowseState:
    """Apply one validated result for the state's current requested scope."""
    _require_media_trash_state(state)
    if not isinstance(result, MediaTrashResult):
        raise TypeError("result must be a MediaTrashResult.")
    if result.scope != state.requested_scope and not (
        result.scope.same_except_page(state.requested_scope)
        and result.scope.page < state.requested_scope.page
    ):
        raise ValueError("result scope must match the requested scope.")
    if result.out_of_range:
        raise ValueError("an out-of-range result cannot be applied.")
    selected_id = (
        str(result.items[0]["id"])
        if state.request_origin == "entry" and result.items
        else ""
    )
    return replace(
        state,
        applied_result=result,
        retained_items=result.items,
        types=result.types,
        freshness="fresh",
        loading=False,
        error_copy="",
        stale_copy="",
        selected_id=selected_id,
        confirmation_target=None,
        mutation_pending=False,
        failed_scope=None,
        failed_origin=None,
    )


def fail_media_trash_request(
    state: MediaTrashBrowseState,
    failed_scope: MediaTrashScope,
    *,
    copy: str,
) -> MediaTrashBrowseState:
    """Record a recoverable read failure without replacing retained authority."""
    _require_media_trash_state(state)
    if not isinstance(failed_scope, MediaTrashScope):
        raise TypeError("failed_scope must be a MediaTrashScope.")
    if not isinstance(copy, str) or not copy.strip():
        raise ValueError("copy must be non-empty text.")
    if state.freshness == "stale" or (
        state.applied_result is not None and failed_scope != state.requested_scope
    ):
        return replace(
            state,
            freshness="stale",
            loading=False,
            error_copy="",
            stale_copy=copy.strip(),
            confirmation_target=None,
            failed_scope=failed_scope,
            failed_origin=state.request_origin,
        )
    return replace(
        state,
        loading=False,
        error_copy=copy.strip(),
        confirmation_target=None,
        failed_scope=failed_scope,
        failed_origin=state.request_origin,
    )


def select_media_trash_item(
    state: MediaTrashBrowseState, stable_id: str
) -> MediaTrashBrowseState:
    """Select one visible item only while its page metadata is authoritative."""
    _require_media_trash_state(state)
    if not isinstance(stable_id, str):
        raise TypeError("stable_id must be a string.")
    visible_ids = {str(item["id"]) for item in state.retained_items}
    selected_id = (
        stable_id
        if state.freshness == "fresh"
        and not state.loading
        and not state.mutation_pending
        and stable_id in visible_ids
        else ""
    )
    return replace(
        state,
        selected_id=selected_id,
        confirmation_target=None,
        error_copy=state.error_copy if state.failed_scope is not None else "",
    )


def _media_trash_target_for_selected(
    state: MediaTrashBrowseState,
) -> MediaTrashMutationTarget | None:
    for page_index, item in enumerate(state.retained_items):
        if item["id"] == state.selected_id:
            return MediaTrashMutationTarget(
                stable_id=str(item["id"]),
                backing_media_id=int(item["backing_media_id"]),
                title=str(item["title"]),
                media_type=item["media_type"],
                trash_date=item["trash_date"],
                page_index=page_index,
            )
    return None


def open_media_trash_delete_confirmation(
    state: MediaTrashBrowseState,
) -> MediaTrashBrowseState:
    """Capture the full selected identity for irreversible confirmation."""
    _require_media_trash_state(state)
    target = (
        _media_trash_target_for_selected(state)
        if state.freshness == "fresh"
        and not state.loading
        and not state.mutation_pending
        else None
    )
    return replace(state, confirmation_target=target, error_copy="")


def cancel_media_trash_delete_confirmation(
    state: MediaTrashBrowseState,
) -> MediaTrashBrowseState:
    """Close permanent-delete confirmation without changing selection."""
    _require_media_trash_state(state)
    return replace(state, confirmation_target=None)


def begin_media_trash_mutation(
    state: MediaTrashBrowseState,
) -> MediaTrashBrowseState:
    """Claim the currently selected fresh identity for one mutation."""
    _require_media_trash_state(state)
    target = _media_trash_target_for_selected(state)
    if (
        target is None
        or state.freshness != "fresh"
        or state.loading
        or state.mutation_pending
        or (
            state.confirmation_target is not None
            and state.confirmation_target != target
        )
    ):
        return state
    return replace(
        state,
        mutation_pending=True,
        confirmation_target=None,
        error_copy="",
        failed_scope=None,
        failed_origin=None,
    )


def _require_pending_media_trash_target(
    state: MediaTrashBrowseState, target: MediaTrashMutationTarget
) -> None:
    if not isinstance(target, MediaTrashMutationTarget):
        raise TypeError("target must be a MediaTrashMutationTarget.")
    if not state.mutation_pending or _media_trash_target_for_selected(state) != target:
        raise ValueError("target does not own the pending Media Trash mutation.")


def fail_media_trash_mutation(
    state: MediaTrashBrowseState,
    target: MediaTrashMutationTarget,
    *,
    copy: str,
) -> MediaTrashBrowseState:
    """Release a pre-commit failure while retaining the authoritative row."""
    _require_media_trash_state(state)
    _require_pending_media_trash_target(state, target)
    if not isinstance(copy, str) or not copy.strip():
        raise ValueError("copy must be non-empty text.")
    return replace(
        state,
        mutation_pending=False,
        error_copy=copy.strip(),
        confirmation_target=None,
    )


def commit_media_trash_mutation(
    state: MediaTrashBrowseState,
    target: MediaTrashMutationTarget,
    *,
    notice: str,
) -> MediaTrashBrowseState:
    """Reconcile a committed removal and withdraw exact page authority."""
    _require_media_trash_state(state)
    _require_pending_media_trash_target(state, target)
    if not isinstance(notice, str) or not notice.strip():
        raise ValueError("notice must be non-empty text.")
    refresh_scope = (
        state.applied_result.scope
        if state.applied_result is not None
        else state.requested_scope
    )
    return replace(
        state,
        requested_scope=refresh_scope,
        retained_items=tuple(
            item for item in state.retained_items if item["id"] != target.stable_id
        ),
        freshness="stale",
        loading=True,
        error_copy="",
        stale_copy=_MEDIA_TRASH_MUTATION_STALE_COPY,
        selected_id="",
        confirmation_target=None,
        mutation_pending=False,
        request_origin="mutation",
        failed_scope=None,
        failed_origin=None,
        committed_notice=notice.strip(),
    )


@dataclass(frozen=True)
class LibraryMediaRow:
    """One selectable row in the Library Browse ▸ Media canvas."""

    media_id: str
    title: str
    media_type: str
    secondary: str
    selected: bool = False
    checked: bool = False
    loading: bool = False
    loaded: bool = False
    # task-28009: the row's review state -- ``True`` reviewed, ``False`` in
    # the active set but not yet, ``None`` outside any active set (the
    # screen decorates the browse rows; see
    # ``LibraryScreen._decorate_library_media_reviewed``).
    reviewed: bool | None = None


@dataclass(frozen=True)
class LibraryMediaCanvasState:
    """Pure display state for the Library Browse ▸ Media canvas."""

    rows: tuple[LibraryMediaRow, ...]
    type_options: tuple[str | None, ...]
    active_type: str | None
    status_copy: str
    empty_copy: str
    selected_id: str
    preview_lines: tuple[str, ...]
    count: int
    select_mode: bool = False
    selected_count: int = 0
    # TASK-34000.32 (ADR-067 amendment 2026-12-11): ``selected_count`` is
    # the whole basket; this is how many of it sit on the rendered page.
    # Both builders always pass it. ``None`` is a state built without page
    # facts, read as "all here" (see ``selected_here``), never as "all off".
    selected_on_page: int | None = None
    # task-2853 AC3: True while the bulk-delete confirmation ("Delete N
    # selected items? ..." + Delete/Cancel) should render in place of the
    # normal select-mode toolbar row.
    confirming_bulk_delete: bool = False
    # task-4022 AC2: count of items from the most recently completed bulk
    # delete, shown as a "✓ deleted · N items" receipt with Undo/Dismiss
    # until acted on or replaced by a newer bulk-delete action. 0 means no
    # receipt to show (the normal state).
    delete_receipt_count: int = 0
    # task-31220: when a receipt's Undo FAILS, the receipt stops claiming
    # success: "<n> of <m> · <reason>" here retitles it "✗ undo failed
    # · <n> of <m> · <reason>" and turns Undo into "Retry undo" over the
    # still-failed ids ``delete_receipt_count`` now names. "" (the
    # default) is the ordinary "✓ deleted" receipt.
    delete_receipt_undo_failure: str = ""
    # task-14902: True while the type chooser's direct-pick strip replaces
    # the browse toolbar row (the Notes Sort choice-strip pattern).
    type_choices_visible: bool = False
    # TASK-34000.32 (L-19, AC#5): the select toolbar's Keywords… chooser.
    keyword_choices_visible: bool = False
    query: str = ""
    # task-28013: the browse sort chooser -- ``sort_by`` is the active
    # MediaBrowseScope sort, ``sort_choices_visible`` is True while its
    # direct-pick strip replaces the toolbar row (same choice-strip pattern
    # as the type chooser and the Prompts/Notes sort choosers).
    sort_by: str = "last_modified_desc"
    sort_choices_visible: bool = False
    # task-31236: name of the most recently dismissed review set, rendered
    # as a "✓ dismissed · <name>" receipt with Undo/Dismiss until acted on
    # or replaced. "" means no receipt (the normal state).
    review_dismiss_receipt_name: str = ""
    # task-28007 AC#3/AC#4: the Select-mode bulk-Analyze run's in-list
    # receipt. While ``analyze_receipt_running`` the copy is "Analyzing 3
    # of 40 · 2 failed"; once it settles, "✓ analyzed · 38 of 40 · 2
    # failed" with Retry failed/Dismiss. ``analyze_choice_count`` is the
    # AC#3 arming instead: "N already analyzed — Skip them | Overwrite",
    # which runs nothing until the user picks. All-zero means no receipt.
    analyze_receipt_total: int = 0
    analyze_receipt_done: int = 0
    analyze_receipt_failed: int = 0
    analyze_receipt_running: bool = False
    analyze_choice_count: int = 0
    # task-32350: the applied-scope line under the Media header ("Media · 1
    # of 11 · filter “notes” · all types · sort: Newest") and whether it
    # carries a Clear. Built from the APPLIED scope only, never from the
    # filter Input's draft. "" / False is a browse state built without it.
    scope_line: str = ""
    scope_clearable: bool = False

    @property
    def selected_here(self) -> int:
        """How many selected items are on this page: ``selected_on_page``,
        or the whole count when the state carries no page facts."""
        if self.selected_on_page is None:
            return self.selected_count
        return self.selected_on_page


def library_media_selection_summary(total: int, on_page: int) -> str:
    """"N selected · M on this page" (ADR-067 amendment 2026-12-11)."""
    return f"{total} selected · {on_page} on this page"


def library_media_offpage_note(total: int, on_page: int) -> str:
    """The line every bulk action shows first when the basket spans pages.

    Amendment point 3 (planner ruling R3): Review, Analyze and Export act
    on one press, so the statement stands under the summary. "" when every
    selected item is on the page.
    """
    off_page = total - on_page
    return f"Actions include {off_page} not on this page." if off_page > 0 else ""


#: TASK-34000.32 fix round 2 (ADR-067 amendment point 4, "reported per
#: item"): a bulk report names at most this many items, then counts the rest.
LIBRARY_MEDIA_REPORT_NAMES = 3
_REPORT_NAME_MAX_CHARS = 30


def library_media_report_names(count: int, titles: Sequence[str]) -> str:
    """Name the items a bulk report covers: '"A", "B", "C" and 2 more'.

    The one names shape every bulk action's report shares (TASK-34000.32 fix
    round 2). Each title is put on one line and clipped to 30 characters,
    at a word break when there is one in its second half. The text is
    literal; a caller that shows it passes ``markup=False``.

    Args:
        count: How many items the report covers.
        titles: Their titles in selection order; only the first three are
            named.
    """
    shown: list[str] = []
    for title in titles[:LIBRARY_MEDIA_REPORT_NAMES]:
        text = " ".join(str(title).split()) or "Untitled media"
        if len(text) > _REPORT_NAME_MAX_CHARS:
            cut = text[: _REPORT_NAME_MAX_CHARS - 1]
            space = cut.rfind(" ")
            if space >= _REPORT_NAME_MAX_CHARS // 2:
                cut = cut[:space]
            text = cut.rstrip() + "…"
        shown.append(f'"{text}"')
    rest = count - len(shown)
    if rest > 0:
        return f"{', '.join(shown)} and {rest} more"
    return " and ".join(shown) if len(shown) < 3 else f"{shown[0]}, {shown[1]} and {shown[2]}"


def library_media_unresolved_notice(action: str, count: int, titles: Sequence[str]) -> str:
    """The one sentence a bulk action uses for ids it could not resolve.

    ADR-067 amendment 2026-12-11, point 4 (TASK-34000.32): an id trashed or
    deleted elsewhere is reported per item and leaves the selection.

    Args:
        action: The action's name as its button says it ("Review", "Export").
        count: How many selected ids no longer resolve (> 0).
        titles: Their titles, in selection order (the first three named).
    """
    noun, verb, pronoun = ("item", "is", "it") if count == 1 else ("items", "are", "they")
    return (
        f"{action} skipped {count} selected {noun} that {verb} no longer in the "
        f"Library ({library_media_report_names(count, titles)}); {pronoun} left "
        "the selection."
    )


def library_media_delete_failed_notice(
    failed: int, total: int, *, left: int, titles: Sequence[str]
) -> str:
    """Bulk Delete's warning when some selected items were not deleted.

    task-3020 AC6: pluralized off the denominator (the whole confirmed
    batch), so a batch of one reads "1 of 1 selected media item.", never
    "item(s)". ADR-067 amendment point 4 (TASK-34000.32): items the service
    refused leave the selection, and the sentence says so the way Review
    and Export do ("; it/they left the selection."). A missing service
    refuses nothing (``left=0``) and the selection stays.

    Args:
        failed: How many of the batch were not deleted.
        total: The whole confirmed batch.
        left: How many of the failed items left the selection.
        titles: The titles of those that left, named per item in the shared
            shape (fix round 2); unused when ``left`` is 0.
    """
    noun = "item" if total == 1 else "items"
    if left <= 0:
        return f"Could not delete {failed} of {total} selected media {noun}."
    names = library_media_report_names(left, titles)
    pronoun = "it" if left == 1 else "they"
    return (
        f"Could not delete {failed} of {total} selected media {noun} ({names}); "
        f"{pronoun} left the selection."
    )


@dataclass(frozen=True)
class LibraryMediaTrashRow:
    """One selectable row in the Library media Trash view (task-4025)."""

    media_id: str
    title: str
    media_type: str
    secondary: str
    selected: bool = False


@dataclass(frozen=True)
class LibraryMediaTrashState:
    """Pure display state for the Library media Trash view (task-4025).

    Attributes:
        rows: Trashed items in the seam's own trash_date-DESC order.
        count: Total trashed items reported by the seam (may exceed
            ``len(rows)`` when the fetch page was smaller than the trash).
        status_copy: Honest truncation line ("showing X of N") when the
            fetched rows undercount the total, else "".
        empty_copy: The empty-Trash copy -- only when the fetch has landed
            (``loading`` False), succeeded (``error`` empty), and found
            nothing; "" otherwise so a loading/error state never claims
            "Trash is empty".
        selected_id: Resolved selected row id ("" when there are no rows).
        loading: True while the trash fetch has not landed yet.
        error: Fetch-failure copy, "" on success.
        notice: Restore feedback line (e.g. "Restored 'Title'."), "" when
            nothing to report. Feedback only -- never a receipt: ADR-055's
            receipts accompany destruction, and restore is recovery.
        reference_now: The instant every row's "trashed <age>" was measured
            against (task-31635 fix round 1). Kept so a surface derived
            from the SAME state -- the permanent-delete confirmation -- can
            date its captured item against the same clock instead of
            re-reading `now` and disagreeing by an hour at a boundary.
    """

    rows: tuple[LibraryMediaTrashRow, ...]
    count: int
    status_copy: str
    empty_copy: str
    selected_id: str
    loading: bool = False
    error: str = ""
    notice: str = ""
    reference_now: datetime | None = None


def media_trash_age_copy(trash_date: str | None, *, now: datetime | None = None) -> str:
    """Render one trash timestamp the way the Trash list renders it.

    task-31635 (critique #5 item 2): the rows say ``trashed 6h`` and the
    permanent-delete confirmation said ``2026-08-11T11:00:00+00:00``, so
    one screen named the same instant two ways and neither matched the
    other. Both now read this.

    Args:
        trash_date: ISO-8601-ish deletion timestamp, or ``None``.
        now: Reference time; defaults to the current UTC time.

    Returns:
        ``"trashed <age>"``, or ``""`` when the value is absent or
        unparseable (the caller decides what to say instead).
    """
    reference = now if now is not None else datetime.now(timezone.utc)
    age = format_console_relative_age(str(trash_date or ""), now=reference)
    return f"trashed {age}" if age else ""


def media_updated_age_copy(value: str, *, now: datetime) -> str:
    """Return the Media row's age, labelled for the field it actually is.

    task-32347 (critique #10 P1): the bare compact age ("10m") sat where a
    reader of an `audio` or `video` row reads a DURATION -- the same row
    read 11m and 14m later (A caps 36/39/47). The Trash list solved this
    long ago by labelling its own age ("trashed 3m"); this is the browse
    list's half of the same rule, in the same grammar -- "updated 3m", not
    "updated 3m ago" (review round 1). The LABEL is what removes the
    duration reading. The four cells the " ago" cost landed exactly where
    this pane is tightest: at the Items pane's narrow widths they pushed a
    keyword row's own term off the line.

    The word is "updated", not "added" (re-review round 1, finding A): the
    value is the record's ``last_modified``, which is what the browse
    contract projects into ``updated_at`` and what the preview pane two
    functions down already labels "Updated:". An "added" label would be a
    second ambiguity in place of the first -- pressing Generate writes
    ``last_modified``, so an "added" age would move when nothing was added.

    ``format_console_relative_age`` returns the word "now" under a minute,
    which no "updated N" phrasing survives, so that case gets its own
    sentence.

    Args:
        value: The record's timestamp text.
        now: Reference time.

    Returns:
        "updated 10m", "updated just now", or "" when unparseable.
    """
    age = format_console_relative_age(value, now=now)
    if not age:
        return ""
    return "updated just now" if age == "now" else f"updated {age}"


def build_library_media_trash_state(
    records: Sequence[Any] | None,
    *,
    total: int = 0,
    selected_id: str = "",
    now: datetime | None = None,
    loading: bool | None = None,
    error: str = "",
    notice: str = "",
) -> LibraryMediaTrashState:
    """Build the Library media Trash view display state (task-4025).

    Args:
        records: Trash records from ``list_media_trash`` (id/title/type,
            plus ``trash_date`` where the seam selected it). ``None`` means
            the fetch has not landed yet (loading). Row order is preserved
            as given -- the seam already orders by ``trash_date DESC``, and
            re-sorting here would silently disagree with it for rows whose
            ``trash_date`` did not survive the projection.
        total: The seam's total trashed-item count (may exceed the fetched
            rows).
        selected_id: Requested selected media id; falls back to the first
            row when absent.
        now: Reference time for the "trashed <age>" secondary; defaults to
            current UTC time.
        loading: Explicit loading override; defaults to ``records is None``.
        error: Fetch-failure copy to surface instead of rows.
        notice: Restore feedback line to pass through.

    Returns:
        Immutable Trash view state.
    """
    reference_now = now if now is not None else datetime.now(timezone.utc)
    resolved_loading = (records is None) if loading is None else bool(loading)

    entries: list[tuple[str, str, str, str]] = []
    for record in records or ():
        if not isinstance(record, Mapping):
            continue
        media_id = _first_present_text(record, _ID_KEYS)
        if not media_id:
            continue
        entries.append(
            (
                media_id,
                _record_title(record),
                _first_present_text(record, _TYPE_KEYS),
                _first_present_text(record, ("trash_date",)),
            )
        )

    resolved_selected_id = str(selected_id or "")
    entry_ids = {media_id for media_id, _, _, _ in entries}
    if resolved_selected_id not in entry_ids:
        resolved_selected_id = entries[0][0] if entries else ""

    rows = []
    for media_id, title, media_type, trash_date in entries:
        # The list's own secondary vocabulary ("{type} · {age}" / "{type}"
        # / "media"), with the age labelled for what it is here: when the
        # item was trashed, not when it was updated.
        trashed_age = media_trash_age_copy(trash_date, now=reference_now)
        rows.append(
            LibraryMediaTrashRow(
                media_id=media_id,
                title=title,
                media_type=media_type,
                secondary=_secondary_text(media_type, trashed_age),
                selected=media_id == resolved_selected_id,
            )
        )

    resolved_total = max(int(total or 0), len(rows))
    status_copy = (
        f"showing {len(rows)} of {resolved_total}"
        if rows and resolved_total > len(rows)
        else ""
    )
    empty_copy = (
        LIBRARY_MEDIA_TRASH_EMPTY_COPY
        if not rows and not resolved_loading and not error
        else ""
    )

    return LibraryMediaTrashState(
        rows=tuple(rows),
        count=resolved_total,
        status_copy=status_copy,
        empty_copy=empty_copy,
        selected_id=resolved_selected_id,
        loading=resolved_loading,
        error=str(error or ""),
        notice=str(notice or ""),
        reference_now=reference_now,
    )


@dataclass(frozen=True)
class _MediaEntry:
    """Internal per-record fields used before rendering a display row."""

    media_id: str
    title: str
    media_type: str
    updated_raw: str
    sort_timestamp: datetime | None


def build_library_media_browse_state(
    result: MediaBrowseResult,
    *,
    type_options: tuple[str, ...],
    retained_items: tuple[Mapping[str, Any], ...] | None = None,
    selected_id: str = "",
    now: datetime | None = None,
    select_mode: bool = False,
    selected_ids: frozenset[str] = frozenset(),
    confirming_bulk_delete: bool = False,
    delete_receipt_count: int = 0,
    delete_receipt_undo_failure: str = "",
    type_choices_visible: bool = False,
    keyword_choices_visible: bool = False,
    sort_choices_visible: bool = False,
    loading_id: str = "",
    loaded_id: str = "",
    marked_loaded_id: str | None = None,
    hold_reader_item: bool = False,
    review_dismiss_receipt_name: str = "",
    analyze_receipt_total: int = 0,
    analyze_receipt_done: int = 0,
    analyze_receipt_failed: int = 0,
    analyze_receipt_running: bool = False,
    analyze_choice_count: int = 0,
    unfiltered_total: int | None = None,
) -> LibraryMediaCanvasState:
    """Project one exact Media page without filtering, sorting, or slicing it.

    Args:
        marked_loaded_id: The id the row marker may call "loaded"
            (TASK-34000.32, L-16). ``None`` means ``loaded_id``. The
            Reader passes "" while it holds no detail; the highlight hold
            below still reads ``loaded_id`` (TASK-34000.18).
        hold_reader_item: Whether the highlight belongs to the item the
            Reader holds. TASK-34000.18, owner Q2 (b): an ORDER fact, not a
            scope fact -- the screen passes True while the viewer is the
            active view AND no user scope change (a type choice, a typed
            query, the filter Clear, a sort or page change) has happened
            since the item was opened or selected for the Reader -- then
            the held item (``loading_id`` while a selection is pending, else
            ``loaded_id``) takes the highlight when it is on the page and
            suppresses the row-0 fallback when it is not (opened by link
            from another page, under any sticky filter: a highlight never
            names a document the Reader isn't showing). False (the default,
            and what the screen passes once the user has moved the list on
            after the open, or for the list view) keeps the TASK-15457
            contract: the selection follows the canvas and falls back to
            row 0 when the user's filter dropped its row, so "Open in
            viewer" never opens an invisible item.
        unfiltered_total: The Library's whole Media count, for the scope
            line's "N of M" (task-32350). ``None`` (the default) means the
            screen has no trustworthy total yet, and the line says "N".
        review_dismiss_receipt_name: Name of the most recently dismissed
            review set, rendered as a "✓ dismissed · <name>" undo receipt
            until acted on or replaced (task-31236). "" (the default)
            means no receipt to show.
        analyze_receipt_total: Items in the current bulk-Analyze run.
        analyze_receipt_done: Items of that run whose analysis persisted.
        analyze_receipt_failed: Items of that run that failed.
        analyze_receipt_running: Whether that run is still in flight.
        analyze_choice_count: Items in the pressed selection that already
            carry an analysis, arming the AC#3 Skip/Overwrite choice
            instead of running. 0 (the default) means no choice to make.
    """
    if not isinstance(result, MediaBrowseResult):
        raise TypeError("result must be a MediaBrowseResult.")
    if type(type_options) is not tuple or any(
        type(value) is not str or not value.strip() for value in type_options
    ):
        raise ValueError("type_options must be an exact tuple of non-empty strings.")
    normalized_types = tuple(sorted(set(type_options)))
    if len(normalized_types) != len(type_options):
        raise ValueError("type_options must contain unique source values.")
    items = (
        result.items
        if retained_items is None
        else validate_media_browse_items(retained_items)
    )
    reference_now = now if now is not None else datetime.now(timezone.utc)
    page_ids = {str(item["id"]) for item in items}
    resolved_selected_id = selected_id if selected_id in page_ids else ""
    # TASK-34000.18 (owner ruling, Q2 (b)): a highlight must never name a
    # document the Reader isn't showing. While the Reader is open, the item
    # it holds -- the pending one while a selection is loading (fix round
    # 1, I-1: ``begin_selection`` keeps the OLD loaded id, which must not
    # win), else the loaded one -- takes the cue when it is on the page and
    # leaves every row unmarked when it is not (opened by link from an
    # import receipt, a landing "Open" or a Search/RAG result on another
    # page, whatever filter was already in force). Once the user changes
    # scope after the open, or in the list view, the TASK-15457 contract is
    # unchanged: the fallback is row 0.
    held_id = (loading_id or loaded_id) if hold_reader_item else ""
    marked = loaded_id if marked_loaded_id is None else marked_loaded_id
    if not resolved_selected_id and items:
        if held_id in page_ids:
            resolved_selected_id = held_id
        elif not held_id:
            resolved_selected_id = str(items[0]["id"])
    rows = tuple(
        LibraryMediaRow(
            media_id=str(item["id"]),
            title=_record_title(item),
            media_type=_first_present_text(item, ("media_type",)),
            secondary=_secondary_text(
                _first_present_text(item, ("media_type",)),
                media_updated_age_copy(
                    _first_present_text(item, ("updated_at",)), now=reference_now
                ),
                analysed=bool(item["has_analysis"]),
                keyword=result.match_reasons.get(str(item["id"]), ""),
            ),
            selected=item["id"] == resolved_selected_id,
            checked=item["id"] in selected_ids,
            loading=item["id"] == loading_id,
            loaded=item["id"] == marked,
            reviewed=item["reviewed"],
        )
        for item in items
    )
    selected = next(
        (item for item in items if item["id"] == resolved_selected_id), None
    )
    preview_lines = ()
    if selected is not None:
        media_type = _first_present_text(selected, ("media_type",)) or "unknown"
        age = format_console_relative_age(
            _first_present_text(selected, ("updated_at",)), now=reference_now
        )
        preview_lines = (
            _record_title(selected),
            f"Type: {media_type}",
            f"Updated: {age or 'unknown'}",
            # task-31957: the row says "· analysed" or stays silent (a
            # 36-cell line cannot spend cells saying "no"); this pane is a
            # labelled line per fact, so it answers both ways with the
            # row's own word instead of leaving the two surfaces to
            # disagree about the same item. Kept to the pane's own narrow
            # measure -- inside the Items pane it has ~15 cells of text
            # width, which "Analysis: analysed" (18) would wrap.
            f"Analysed: {'yes' if selected['has_analysis'] else 'no'}",
        )
    # task-31635 (critique #5 item 8, declined-and-announced): a filter that
    # narrows to exactly one row has that row loaded into the Reader before
    # the user asks -- deliberate, and pinned both ways (the first result is
    # selected; clearing the filter restores the previous anchor). Saying so
    # is the honest half the list was missing; changing it would break the
    # pinned behaviour. Only for a single hit: with several rows nothing
    # surprising happened, and the line would just spend a row.
    status_copy = (
        "1 result · Enter opens"
        if result.scope.query and len(rows) == 1
        else ""
    )
    empty_copy = ""
    if not rows:
        if result.scope.query and result.scope.media_type is not None:
            # task-32213 (critique #9 row 10): BOTH facets produced this
            # empty page, so the sentence names both -- a query miss inside
            # a type scope used to read as if the whole library had been
            # searched, and the type went unmentioned.
            empty_copy = (
                f"No media of type '{result.scope.media_type}' matched "
                f"“{result.scope.query}” in titles, content or keywords."
            )
        elif result.scope.query:
            # task-31274: name the fields the filter actually searched
            # (LIBRARY_BROWSE_SEARCH_FIELDS in media_reading_scope_service).
            empty_copy = (
                f"No media matched “{result.scope.query}” "
                "in titles, content or keywords."
            )
        elif result.scope.media_type is not None:
            empty_copy = f"No media of type '{result.scope.media_type}'."
        else:
            empty_copy = LIBRARY_MEDIA_EMPTY_COPY
    # task-32350 (critique #10 P1): the filter box holds a DRAFT until it is
    # submitted (deliberate -- the debounce at
    # library_media_controller.py:2235 is what makes typing usable), so the
    # box and the list can legitimately disagree. Nothing said which one the
    # rows came from. This line is built from the APPLIED scope only, so it
    # cannot echo an unsubmitted draft.
    scope_parts = [
        f"Media · {result.total} of {unfiltered_total}"
        if unfiltered_total is not None and unfiltered_total >= result.total
        else f"Media · {result.total}"
    ]
    if result.scope.query:
        scope_parts.append(f"filter “{result.scope.query}”")
    scope_parts.append(
        f"type {result.scope.media_type}"
        if result.scope.media_type is not None
        else "all types"
    )
    # The same call the sort chooser's own Button label makes
    # (library_media_canvas.py), so the line and the control can never name
    # the same sort two ways.
    scope_parts.append(
        library_choice_label(
            "sort", dict(MEDIA_SORT_CHOICES).get(result.scope.sort_by, "Newest")
        )
    )
    scope_line = " · ".join(scope_parts)
    scope_clearable = bool(result.scope.query) or result.scope.media_type is not None
    return LibraryMediaCanvasState(
        rows=rows,
        type_options=(None, *normalized_types),
        active_type=result.scope.media_type,
        status_copy=status_copy,
        empty_copy=empty_copy,
        selected_id=resolved_selected_id,
        preview_lines=preview_lines,
        count=result.total,
        select_mode=select_mode,
        selected_count=len(selected_ids),
        selected_on_page=sum(row.checked for row in rows),
        confirming_bulk_delete=confirming_bulk_delete,
        delete_receipt_count=max(0, delete_receipt_count),
        delete_receipt_undo_failure=delete_receipt_undo_failure,
        type_choices_visible=type_choices_visible,
        keyword_choices_visible=keyword_choices_visible,
        query=result.scope.query,
        sort_by=result.scope.sort_by,
        sort_choices_visible=sort_choices_visible,
        review_dismiss_receipt_name=review_dismiss_receipt_name,
        analyze_receipt_total=max(0, analyze_receipt_total),
        analyze_receipt_done=max(0, analyze_receipt_done),
        analyze_receipt_failed=max(0, analyze_receipt_failed),
        analyze_receipt_running=bool(analyze_receipt_running),
        analyze_choice_count=max(0, analyze_choice_count),
        scope_line=scope_line,
        scope_clearable=scope_clearable,
    )


def _first_present_text(record: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = record.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def _record_title(record: Mapping[str, Any]) -> str:
    value = record.get("title")
    if value is None:
        return "Untitled media"
    text = str(value).strip()
    return text or "Untitled media"


def _parse_timestamp(value: str) -> datetime | None:
    text = (value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _trailing_regional_indicators(text: str) -> int:
    """Count the trailing U+1F1E6..U+1F1FF run.

    A regional-indicator flag is a PAIR of these code points; an odd trailing
    run means the last one is a dangling half-flag (task-32044).
    """
    count = 0
    for ch in reversed(text):
        if 0x1F1E6 <= ord(ch) <= 0x1F1FF:
            count += 1
        else:
            break
    return count


def _secondary_text(
    media_type: str, age: str, *, analysed: bool = False, keyword: str = ""
) -> str:
    """Return secondary display text: '{type} · {age}' or fallback.

    ``age`` arrives already labelled from ``media_updated_age_copy``
    ("updated 5m") or ``media_trash_age_copy`` ("trashed 5m") -- task-32347;
    the cell counts below are that longer form's.

    Rules:
    - If type and age both present: 'type · age'
    - If only type (no age): 'type'
    - If no type: 'media' (regardless of age)
    - task-28008: an item whose newest version carries analysis text gets a
      trailing ' · analysed'. A WORD, not a colour or a glyph: the row has
      to say what it means at the Items pane's 36-cell floor -- which
      'document · updated 5m · analysed' (32 cells) no longer does with room
      to spare the way the unlabelled 'document · 5m · analysed' (24) did.
    - task-28008 (critique #5 P2): a row the browse filter found through a
      keyword alone gets a trailing ' · keyword: <term>', the term capped
      at ten CELLS (task-31955 -- a code-point cap let ten CJK characters
      take twenty) so an arbitrarily long tag cannot run away with the
      line. The cap does NOT buy a fit: at the Items pane's 36-cell floor
      'article · updated 2m · keyword: notes' (37 cells) clips at the pane
      edge, and 'type · age · analysed · keyword: term' clips at the default width
      too -- the cap bounds the damage, it does not remove it. The cap is
      the term's OWN width, not the pane's, so the line does not change
      under the in-place density and select-mode rebuilds, which re-derive
      the label from this text.
    """
    has_type = bool(media_type)
    has_age = bool(age)

    if has_type and has_age:
        text = f"{media_type} · {age}"
    elif has_type:
        text = media_type
    else:
        # When no type, return 'media' regardless of age
        text = "media"
    if analysed:
        text = f"{text} · analysed"
    if keyword:
        # ``chop_cells`` cuts by CELLS, so a wide character costs the two
        # cells it actually paints and a ZWJ emoji cluster is never split
        # mid-sequence (task-31955). Rich is already a hard dependency and
        # ``console_prompt_queue`` uses the same module, so this adds
        # nothing to install.
        # ``chop_cells`` returns NOTHING for text that paints nothing (a
        # lone ZWJ or combining mark survives the caller's non-empty
        # check), so the whole keyword is the fallback -- a zero-width one
        # has nothing to cut.
        head = next(iter(chop_cells(keyword, _KEYWORD_REASON_CELLS)), keyword)
        cut = head != keyword
        # task-32044: rich's splitter is not full UAX #29. A regional-
        # indicator (flag) PAIR is two code points painted as one 2-cell
        # glyph, and ``chop_cells`` fills the budget to the tail, so it can
        # keep just the first indicator of a pair. rich counts that lone half
        # as one cell but a terminal paints it as a 2-cell box, drifting the
        # row frame +2. Drop the dangling half so only whole flags -- which
        # rich and the terminal both measure as 2 cells -- ever paint.
        if _trailing_regional_indicators(head) % 2:
            head = head[:-1]
            cut = True
        # A cut landing on a space would paint "abcdefghi …"; the space is
        # the cut's own artefact, not part of the term.
        term = head.rstrip()
        # A cut head with no VISIBLE cells (zero-width, or nothing but
        # spaces) leaves the label introducing nothing -- "keyword: " or,
        # past the cap, "keyword: …". Say nothing instead.
        if cell_len(term.strip()):
            if cut:
                term += "…"
            text = f"{text} · keyword: {term}"
    return text


def _sort_key(entry: _MediaEntry) -> tuple[int, float]:
    if entry.sort_timestamp is None:
        return (1, 0.0)
    return (0, -entry.sort_timestamp.timestamp())


def build_library_media_state(
    records: Sequence[Mapping[str, Any]],
    *,
    active_type: str = "All",
    selected_id: str = "",
    now: datetime | None = None,
    limit: int = 75,
    select_mode: bool = False,
    selected_ids: frozenset[str] = frozenset(),
    confirming_bulk_delete: bool = False,
    delete_receipt_count: int = 0,
    delete_receipt_undo_failure: str = "",
    type_choices_visible: bool = False,
    keyword_choices_visible: bool = False,
    review_dismiss_receipt_name: str = "",
    analyze_receipt_total: int = 0,
    analyze_receipt_done: int = 0,
    analyze_receipt_failed: int = 0,
    analyze_receipt_running: bool = False,
    analyze_choice_count: int = 0,
) -> LibraryMediaCanvasState:
    """Build the Library Browse ▸ Media canvas display state.

    Args:
        records: Media records from the screen's media service.
            Tolerated to have missing/None fields.
        active_type: Filter rows to this media type, or "All" for no filter.
        selected_id: Requested selected media id; falls back to the
            first displayed row when absent from the filtered/limited rows.
        now: Reference time for relative age labels; defaults to current UTC time.
        limit: Maximum number of rows to display after sorting and filtering.
        delete_receipt_count: Count of items from the most recently
            completed bulk delete, rendered as a "✓ deleted · N items"
            receipt with Undo/Dismiss until acted on or replaced by a
            newer bulk-delete action. 0 (the default) means no receipt to
            show.
        delete_receipt_undo_failure: "<n> of <m> · <reason>" when that
            receipt's Undo failed, retitling it "✗ undo failed · ..."
            with a "Retry undo" over the still-failed ids (task-31220).
            "" (the default) keeps the ordinary "✓ deleted" receipt.
        review_dismiss_receipt_name: Name of the most recently dismissed
            review set, rendered as a "✓ dismissed · <name>" undo receipt
            until acted on or replaced (task-31236). "" (the default)
            means no receipt to show.
        analyze_receipt_total: Items in the current bulk-Analyze run.
        analyze_receipt_done: Items of that run whose analysis persisted.
        analyze_receipt_failed: Items of that run that failed.
        analyze_receipt_running: Whether that run is still in flight.
        analyze_choice_count: Items in the pressed selection that already
            carry an analysis, arming the AC#3 Skip/Overwrite choice
            instead of running. 0 (the default) means no choice to make.

    Returns:
        Immutable canvas state: rows, type options, active type, status/empty copy,
        selection, preview lines, and total count.
    """
    reference_now = now if now is not None else datetime.now(timezone.utc)

    entries: list[_MediaEntry] = []
    for record in records:
        if not isinstance(record, Mapping):
            continue
        media_id = _first_present_text(record, _ID_KEYS)
        if not media_id:
            continue
        updated_raw = _first_present_text(record, _UPDATED_KEYS)
        media_type = _first_present_text(record, _TYPE_KEYS)
        entries.append(
            _MediaEntry(
                media_id=media_id,
                title=_record_title(record),
                media_type=media_type,
                updated_raw=updated_raw,
                sort_timestamp=_parse_timestamp(updated_raw),
            )
        )

    # Calculate total count before filtering
    total_count = len(entries)

    # Filter by active_type if not "All"
    if active_type != "All":
        filtered_entries = [e for e in entries if e.media_type == active_type]
    else:
        filtered_entries = entries

    # Sort by updated timestamp desc (missing last)
    filtered_entries.sort(key=_sort_key)

    # Apply limit
    limited_entries = filtered_entries[: max(0, limit)]

    # Resolve selected_id
    resolved_selected_id = str(selected_id or "")
    displayed_ids = {entry.media_id for entry in limited_entries}
    if resolved_selected_id not in displayed_ids:
        resolved_selected_id = limited_entries[0].media_id if limited_entries else ""

    # Build rows
    rows = tuple(
        LibraryMediaRow(
            media_id=entry.media_id,
            title=entry.title,
            media_type=entry.media_type,
            secondary=_secondary_text(
                entry.media_type,
                media_updated_age_copy(entry.updated_raw, now=reference_now),
            ),
            selected=entry.media_id == resolved_selected_id,
            checked=entry.media_id in selected_ids,
        )
        for entry in limited_entries
    )
    selected_count = sum(1 for r in rows if r.checked)

    # Build type_options: ("All",) + sorted distinct non-empty types
    distinct_types = {entry.media_type for entry in entries if entry.media_type}
    if active_type != "All":
        distinct_types.add(active_type)
    type_options = ("All",) + tuple(sorted(distinct_types))

    # Build status_copy and empty_copy
    if active_type != "All":
        # When filtering by type, report the count of all matches (pre-limit).
        status_copy = f"{len(filtered_entries)} of {total_count} · type: {active_type}"
        if not rows:
            empty_copy = f"No media of type '{active_type}'."
        else:
            empty_copy = ""
    else:
        # When showing all, no status copy
        status_copy = ""
        if not rows:
            empty_copy = LIBRARY_MEDIA_EMPTY_COPY
        else:
            empty_copy = ""

    # Build preview_lines for selected row
    selected_entry = next(
        (entry for entry in limited_entries if entry.media_id == resolved_selected_id),
        None,
    )
    if selected_entry is None:
        preview_lines: tuple[str, ...] = ()
    else:
        age = format_console_relative_age(selected_entry.updated_raw, now=reference_now)
        type_text = selected_entry.media_type or "unknown"
        age_text = age or "unknown"
        preview_lines = (
            selected_entry.title,
            f"Type: {type_text}",
            f"Updated: {age_text}",
        )

    return LibraryMediaCanvasState(
        rows=rows,
        type_options=type_options,
        active_type=active_type,
        status_copy=status_copy,
        empty_copy=empty_copy,
        selected_id=resolved_selected_id,
        preview_lines=preview_lines,
        count=total_count,
        select_mode=select_mode,
        selected_count=len(selected_ids),
        selected_on_page=selected_count,
        confirming_bulk_delete=confirming_bulk_delete,
        delete_receipt_count=max(0, delete_receipt_count),
        delete_receipt_undo_failure=delete_receipt_undo_failure,
        type_choices_visible=type_choices_visible,
        keyword_choices_visible=keyword_choices_visible,
        review_dismiss_receipt_name=review_dismiss_receipt_name,
        analyze_receipt_total=max(0, analyze_receipt_total),
        analyze_receipt_done=max(0, analyze_receipt_done),
        analyze_receipt_failed=max(0, analyze_receipt_failed),
        analyze_receipt_running=bool(analyze_receipt_running),
        analyze_choice_count=max(0, analyze_choice_count),
    )
