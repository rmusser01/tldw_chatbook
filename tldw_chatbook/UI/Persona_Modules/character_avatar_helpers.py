"""Existing Personas thumbnail helpers shared by the screen's public seams."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Coroutine, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger
from textual.css.query import QueryError

from tldw_chatbook.Actor_Packs.contracts import ActorPackValidationError
from tldw_chatbook.Character_Chat.expression_generation import (
    canonical_visual_identity_reactions,
)
from tldw_chatbook.Character_Chat.visual_identity import (
    CANONICAL_EXPRESSION_SLOTS,
    VisualIdentityCandidate,
    VisualIdentityResolution,
    display_label_for_expression_key,
)
from tldw_chatbook.UI.Persona_Modules.personas_preview_coordinator import _drain_async
from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
    VisualIdentityAssetMetadata,
    VisualIdentityPackMetadata,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_state import (
    _ActorPackPortraitChoice,
    _VisualIdentityPreviewSnapshot,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_image_view import ConsoleImageRenderCache
from tldw_chatbook.Character_Chat.character_avatar import (
    AVATAR_IMAGE_SUFFIX_COPY as PERSONAS_AVATAR_IMAGE_SUFFIX_COPY,
)
from tldw_chatbook.Character_Chat.character_avatar import (
    AVATAR_IMAGE_SUFFIXES as PERSONAS_AVATAR_IMAGE_SUFFIXES,
)
from tldw_chatbook.Character_Chat.character_avatar import (
    AVATAR_MAX_BYTES as PERSONAS_AVATAR_MAX_BYTES,
)
from tldw_chatbook.Character_Chat.character_avatar import (
    AVATAR_MAX_SIZE_COPY as PERSONAS_AVATAR_MAX_SIZE_COPY,
)
from tldw_chatbook.Chat.console_expression_state import EXPRESSION_IMAGE_STATES
from tldw_chatbook.Utils.path_validation import validate_path, validate_path_simple
from tldw_chatbook.Widgets.Persona_Widgets.personas_character_editor_widget import (
    PersonasCharacterEditorWidget,
)

AVATAR_THUMB_COLS = 24
AVATAR_THUMB_LINES = 10


def _read_avatar_image_bytes(self, path: str) -> bytes:
    candidate = validate_path_simple(path, require_exists=True)
    if not candidate.is_file():
        raise ValueError("Choose an existing avatar image file.")
    if candidate.suffix.lower() not in PERSONAS_AVATAR_IMAGE_SUFFIXES:
        raise ValueError(
            f"Unsupported avatar image type. Use {PERSONAS_AVATAR_IMAGE_SUFFIX_COPY}."
        )
    if candidate.stat().st_size > PERSONAS_AVATAR_MAX_BYTES:
        raise ValueError(
            f"Avatar image must be {PERSONAS_AVATAR_MAX_SIZE_COPY} or smaller."
        )
    data = candidate.read_bytes()
    if not data:
        raise ValueError("Avatar image file is empty.")
    return data


def _fit_avatar_cell_size(pixel_width: int, pixel_height: int) -> tuple[int, int]:
    """Fit a PIL image's pixel size into the avatar thumb box, in cells.

    Terminal cells are roughly twice as tall (in pixels) as they are
    wide, so the image's aspect ratio is first converted from pixels to
    "cell units" (halving the height) before fitting it into the
    ``AVATAR_THUMB_COLS`` x ``AVATAR_THUMB_LINES`` box. Both returned
    dimensions are explicit ints >= 1 - leaving either as "auto" is what
    reintroduced the 0-size ``ValueError`` this rendering path already
    works around (see the caller's comment).

    Args:
        pixel_width: Source image width in pixels.
        pixel_height: Source image height in pixels.

    Returns:
        ``(width_cells, height_cells)``, each clamped to
        ``[1, AVATAR_THUMB_COLS]`` / ``[1, AVATAR_THUMB_LINES]``.
    """
    if pixel_width <= 0 or pixel_height <= 0:
        return AVATAR_THUMB_COLS, AVATAR_THUMB_LINES
    # Aspect ratio expressed in cell units (width-cells : height-cells).
    cell_aspect = pixel_width / (pixel_height / 2)
    box_aspect = AVATAR_THUMB_COLS / AVATAR_THUMB_LINES
    if cell_aspect >= box_aspect:
        # Image is relatively wider than the box - fit to width.
        w_cells = AVATAR_THUMB_COLS
        h_cells = max(1, round(AVATAR_THUMB_COLS / cell_aspect))
    else:
        # Image is relatively taller than the box - fit to height.
        h_cells = AVATAR_THUMB_LINES
        w_cells = max(1, round(AVATAR_THUMB_LINES * cell_aspect))
    w_cells = max(1, min(AVATAR_THUMB_COLS, w_cells))
    h_cells = max(1, min(AVATAR_THUMB_LINES, h_cells))
    return w_cells, h_cells


def _build_avatar_pixels(cache: ConsoleImageRenderCache, cache_key: str):
    """Build a quadrant-mosaic renderable sized to the avatar thumb box.

    ``cache.get_pixels`` thumbnails to the 80x40 chat-transcript box,
    which is far larger than the character editor's compact avatar
    preview; reusing it produces an oversized grid that Rich does not
    reflow, so the small thumb container just crops it to a top-left
    sliver. This instead pulls the cached full-size PIL image and bakes
    it to the avatar box via the quadrant mosaic (2x2 subpixels per
    cell -- double the horizontal detail of the old half-block Pixels
    renderer, same universal Block Elements font coverage).

    Args:
        cache: The render cache holding the decoded avatar image.
        cache_key: The per-session cache key ``prepare`` was called with.

    Returns:
        A mosaic ``Text`` renderable fitted to the avatar box, or
        ``None`` when the image is not (or no longer) cached.
    """
    from ...Utils.mosaic_render import mosaic_from_image

    pil = cache.get_pil(cache_key)
    if pil is None:
        return None
    return mosaic_from_image(pil, AVATAR_THUMB_COLS, AVATAR_THUMB_LINES, fit="cover")


async def _render_all_character_editor_thumbnails(
    self, character_id: int | None
) -> None:
    """Render the avatar thumbnail plus all 3 expression-state thumbnails.

    Called whenever the character editor session's identity changes: a
    new create/edit session opens, or a save assigns a brand-new
    character its first id (Roleplay P3d-1 Task 4). ``character_id``
    gates the expression slots - ``None`` (a still-unsaved character)
    clears them instead of reading the DB, since there is no row to read.

    Args:
        character_id: The loaded character's row id, or ``None`` when
            the editor session has not been saved yet.
    """
    await self._render_character_editor_avatar()
    try:
        editor = self.query_one(PersonasCharacterEditorWidget)
    except QueryError:
        return
    if character_id is None:
        for state in EXPRESSION_IMAGE_STATES:
            editor.set_expression_thumbnail(state, None)
        return
    for state in EXPRESSION_IMAGE_STATES:
        await self._render_character_expression_slot(character_id, state)


def _unbound_persona_shared_visual_identity_metadata() -> (
    VisualIdentityPackMetadata
):
    """Return canonical path-free slots for creating a Persona binding."""

    return VisualIdentityPackMetadata(
        binding_id=0,
        pack_id=0,
        pack_version_id=0,
        title="Shared Visual Identity reactions",
        source_kind="unbound",
        default_expression_key="neutral",
        assets=tuple(
            VisualIdentityAssetMetadata(
                asset_id=-index,
                expression_key=key,
                original_label=key,
                display_label=display_label_for_expression_key(key),
                content_type="",
                is_animated=False,
            )
            for index, key in enumerate(CANONICAL_EXPRESSION_SLOTS, start=1)
        ),
    )

def _visual_identity_pack_metadata(
    graph: dict[str, Any] | None,
) -> VisualIdentityPackMetadata | None:
    """Build the complete path-free identity used for live graph checks."""

    if graph is None:
        return None

    pack_row = graph["pack"]
    version_row = graph["version"]
    return VisualIdentityPackMetadata(
        binding_id=int(graph["binding"]["id"]),
        pack_id=int(pack_row["id"]),
        pack_version_id=int(version_row["id"]),
        title=str(pack_row["title"]),
        source_kind=str(pack_row["source_kind"]),
        default_expression_key=str(version_row["default_expression_key"]),
        assets=tuple(
            VisualIdentityAssetMetadata(
                asset_id=int(asset["id"]),
                expression_key=str(asset["expression_key"]),
                original_label=str(asset["original_expression_key"]),
                display_label=str(asset["display_label"]),
                content_type=str(asset["content_type"]),
                is_animated=bool(asset["is_animated"]),
            )
            for asset in graph["assets"]
        ),
    )

def _visual_identity_graph_matches_snapshot(
    snapshot: _VisualIdentityPreviewSnapshot,
    graph: dict[str, Any] | None,
) -> bool:
    """Check the live binding graph without reading or decoding asset bytes."""

    if graph is None:
        return False
    binding = graph["binding"]
    pack = graph["pack"]
    version = graph["version"]
    asset = next(
        (
            row
            for row in graph["assets"]
            if str(row["expression_key"]) == snapshot.asset.expression_key
        ),
        None,
    )
    return bool(
        asset is not None
        and int(binding["id"]) == snapshot.binding_id
        and int(pack["id"]) == snapshot.pack_id
        and int(version["id"]) == snapshot.pack_version_id
        and str(pack["source_kind"]) == snapshot.source_kind
        and int(asset["id"]) == snapshot.asset.asset_id
        and str(asset["content_type"]) == snapshot.asset.content_type
        and bool(asset["is_animated"]) == snapshot.asset.is_animated
    )

def _visual_identity_resolution_identity(
    resolution: VisualIdentityResolution,
) -> tuple[object, ...]:
    """Return every source field that can distinguish selected pixels."""

    return (
        resolution.actor_kind,
        resolution.actor_id,
        resolution.requested_expression_key,
        resolution.manual_expression_key,
        resolution.resolved_expression_key,
        resolution.pack_id,
        resolution.pack_version_id,
        resolution.asset_id,
        resolution.expression_id,
        resolution.storage_source,
        resolution.storage_relpath,
        resolution.content_type,
        resolution.is_animated,
        resolution.resolution_source,
        resolution.fallback_reason,
        resolution.cache_identity,
    )

def _visual_identity_direction(
    candidate: VisualIdentityCandidate, asset: VisualIdentityAssetMetadata
) -> str:
    """Read the retained asset's generation direction, with a stable fallback."""

    row = next(
        (
            stored
            for stored in candidate.assets
            if str(stored.get("expression_key")) == asset.expression_key
        ),
        {},
    )
    context = row.get("source_context_json", row.get("source_context", {}))
    if isinstance(context, str):
        try:
            context = json.loads(context)
        except (TypeError, ValueError, json.JSONDecodeError):
            context = {}
    direction = (
        context.get("visual_direction") if isinstance(context, dict) else None
    )
    return str(direction or asset.display_label)

def _canonical_visual_identity_assets() -> tuple[VisualIdentityAssetMetadata, ...]:
    """Build path-free metadata for every approved reaction row."""

    return tuple(
        VisualIdentityAssetMetadata(
            asset_id=-(index + 1),
            expression_key=reaction.expression_key,
            original_label=reaction.original_label,
            display_label=reaction.display_label,
            content_type="image/png",
            is_animated=False,
        )
        for index, reaction in enumerate(canonical_visual_identity_reactions())
    )


def _actor_pack_portrait_name(data: bytes) -> str:
    """Infer the only supported bounded raster suffix without exposing a path."""

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "portrait.png"
    if data.startswith(b"\xff\xd8\xff"):
        return "portrait.jpg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "portrait.gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "portrait.webp"
    raise ValueError("actor_pack_portrait_invalid")

def _eligible_actor_pack_portraits(
    records: list[object],
    *,
    validate_actor_portrait: Callable[[str, bytes], Any],
) -> tuple[_ActorPackPortraitChoice, ...]:
    choices: list[_ActorPackPortraitChoice] = []
    for raw in records:
        if not isinstance(raw, Mapping):
            continue
        character_id = raw.get("id")
        revision = raw.get("version")
        name = raw.get("name")
        portrait = raw.get("image")
        if (
            type(character_id) is not int
            or character_id < 1
            or type(revision) is not int
            or revision < 1
            or type(name) is not str
            or not name.strip()
            or type(portrait) is not bytes
        ):
            continue
        try:
            validate_actor_portrait(_actor_pack_portrait_name(portrait), portrait)
        except (ActorPackValidationError, ValueError):
            continue
        choices.append(
            _ActorPackPortraitChoice(
                character_id=character_id,
                name=name.strip(),
                revision=revision,
                sha256=hashlib.sha256(portrait).hexdigest(),
            )
        )
    return tuple(
        sorted(choices, key=lambda choice: (choice.name, choice.character_id))
    )


def _normalize_actor_pack_destination(value: object) -> Path:
    """Append the Actor Pack suffix exactly once without resolving authority."""

    if not isinstance(value, (str, Path)):
        raise ValueError("actor_pack_export_destination_invalid")
    destination = Path(value)
    if destination.name in {"", ".", ".."}:
        raise ValueError("actor_pack_export_destination_invalid")
    if destination.suffix.lower() != ".tldw-actor-pack":
        destination = destination.with_name(destination.name + ".tldw-actor-pack")
    return destination


def _actor_pack_export_filename(name: str) -> str:
    """Return a portable, non-empty default archive filename."""

    safe = "".join(char for char in name if char.isalnum() or char in " -_").strip()
    return f"{safe or 'actor'}.tldw-actor-pack"


def _actor_pack_import_error_copy(category: str | None) -> str:
    """Map fixed backend categories to path-free recovery copy."""

    return {
        "actor_pack_import_cancelled": "Actor Pack import cancelled.",
        "actor_pack_import_invalid": "This is not a valid Actor Pack.",
        "actor_pack_import_unsupported": (
            "This Actor Pack uses features this version cannot activate."
        ),
        "actor_pack_import_review_stale": (
            "The actor or staged pack changed. Review the Actor Pack again."
        ),
        "actor_pack_import_identity_conflict": (
            "This portable UUID belongs to a different actor kind."
        ),
        "actor_pack_import_disk_unavailable": (
            "There is not enough verified private storage to import this pack."
        ),
        "actor_pack_import_storage_unavailable": (
            "Backup or restore is using this profile. Import again when it finishes."
        ),
        "actor_pack_import_creation_blocked": (  # TASK-41114
            "An earlier persona Actor Pack import was interrupted. Choose \"Keep my "
            "current personas and clear the interrupted import\" above, then try again."
        ),
    }.get(category, "Actor Pack import failed.")


def _write_text_to_chosen_path(target_path: str, content: str) -> None:
    """Write export text to the file the user chose, after validating its path.

    Mirrors the PNG export's check: the chosen path is validated against its
    own parent (``validate_path`` rejects hidden or dot components and
    resolution escapes), so a legitimate user-chosen directory stays valid.
    It confines nothing beyond that, so it serves only an explicit user pick.

    Args:
        target_path: The destination file the user picked.
        content: The text to write, encoded as UTF-8.

    Raises:
        ValueError: The destination's directory does not exist, or
            ``validate_path`` refuses the path.
        OSError: The file cannot be written.
    """
    target = Path(target_path).expanduser()
    if not target.parent.exists():
        raise ValueError(f"destination directory does not exist: {target.parent}")
    validated = validate_path(
        target,
        base_directory=target.parent,
        redact_paths=True,
    )
    validated.write_text(content, encoding="utf-8")


#: The one Import picker's title (frame slice B2b, spec 1.4.6): every format it
#: takes, in words. Never "[": the shared picker's border title parses markup
#: (TASK-34401, open; "[/]" raises MarkupError on dev).
ROLEPLAY_IMPORT_TITLE = (
    "Import a card (PNG, WebP, JSON, Markdown), lore book, chat dictionary, "
    "Actor Pack or Buddy"
)
#: The default filter's formats: every Roleplay format including Markdown cards/dictionaries.
_ROLEPLAY_IMPORT_SUFFIXES = (
    ".png",
    ".webp",
    ".json",
    ".md",
    ".markdown",
    ".tldw-actor-pack",
    ".tldw-persona-vpack",
)
#: "Import as:" row words for the kinds a JSON or Markdown file can be.
_IMPORT_AS_LABELS = {
    "character": "Character card",
    "persona": "Persona",
    "lore": "Lore book",
    "dictionary": "Chat dictionary",
}


def _roleplay_import_filters() -> Any:
    """Build the one Import picker's filters (frame slice B2b, owner decision D3).

    Module-level so the default tester can be unit-tested without mounting
    the screen. "Roleplay files" (the default) lists card images, JSON and
    both pack formats, and deliberately leaves Markdown out (task-431 AC#1):
    a plain docs folder must not read as a folder of character cards.
    Markdown and All Files stay available as sub-filters; the sniff decides
    what a picked file is. On dev Characters, Lore, Dictionaries and Actor
    Packs each had a picker with its own filters (Dictionaries' default held
    Markdown, which "Roleplay files" does not).
    """
    from ...Widgets.enhanced_file_picker import Filters

    return Filters(
        (
            "Roleplay files",
            lambda p: p.suffix.lower() in _ROLEPLAY_IMPORT_SUFFIXES,
        ),
        ("Markdown", lambda p: p.suffix.lower() in (".md", ".markdown")),
        ("All Files", lambda p: True),
    )


def _character_duplicate_payload(
    source: Mapping[str, Any], characters: Iterable[Mapping[str, Any]]
) -> dict[str, Any]:
    """Return the create payload of a character Duplicate (task-443).

    Moved unchanged from ``PersonasScreen._duplicate_selected_character``.

    Args:
        source: The full source card.
        characters: The cached character list; the copy's name ("<name>
            (copy)", then "(copy 2)", ...) is the first none of them has.
    """
    base_name = str(source.get("name") or "Character")
    base = f"{base_name} (copy)"
    existing = {str(c.get("name") or "") for c in characters}
    name = base
    suffix = 2
    while name in existing:
        name = f"{base_name} (copy {suffix})"
        suffix += 1
    return {
        "name": name,
        "description": source.get("description"),
        "personality": source.get("personality"),
        "scenario": source.get("scenario"),
        "image": source.get("image"),
        "post_history_instructions": source.get("post_history_instructions"),
        "first_message": source.get("first_message"),
        "message_example": source.get("message_example"),
        "creator_notes": source.get("creator_notes"),
        "system_prompt": source.get("system_prompt"),
        "alternate_greetings": source.get("alternate_greetings"),
        "tags": source.get("tags"),
        "creator": source.get("creator"),
        "character_version": source.get("character_version"),
        "extensions": source.get("extensions"),
    }


async def _finish_shielded(
    work: Coroutine[Any, Any, Any], notify: Callable[[str, str], None], action: str
) -> Any:
    """Run ``work`` to its end even when the caller is cancelled (TASK-47508).

    A cancelled caller (Unmount cancelling a screen's worker) waits for
    ``work``, through repeated cancels, then re-raises the cancellation. An
    error from ``work`` is re-raised as it was, unless the caller had been
    cancelled: then it is logged, reported once as "``action`` may not have
    finished: <error>" through ``notify`` (the work may already have
    persisted, so it never says "failed"), and the cancellation is re-raised,
    because an error would end a default ``exit_on_error`` worker, and with
    it the app.

    Args:
        work: The coroutine to finish.
        notify: Posts ``(message, severity)`` app-wide, literally.
        action: What the work is, for that report, e.g. "Delete".

    Returns:
        What ``work`` returned.
    """
    outcome = await _drain_async(work, task_name=work.__qualname__)
    if outcome.error is not None and outcome.cancellation is not None:
        logger.opt(exception=outcome.error).error(
            "{} failed after its caller was cancelled.", work.__qualname__
        )
        notify(f"{action} may not have finished: {outcome.error}", "error")
        raise outcome.cancellation
    if outcome.error is not None or outcome.cancellation is not None:
        raise outcome.error or outcome.cancellation
    return outcome.value
