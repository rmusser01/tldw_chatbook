# chatbook_creator.py
# Description: Service for creating chatbooks/knowledge packs
#
"""
Chatbook Creator
----------------

Handles the creation and packaging of chatbooks from database content.
"""

from tldw_chatbook.Backup_Recovery.local_content_lifetime import call as content_call
from tldw_chatbook.Backup_Recovery.local_content_lifetime import operation as content_operation
from tldw_chatbook.Backup_Recovery.local_content_lifetime import own_database

import base64
import hashlib
import html
import json
import os
import shutil
import tempfile
import threading
import unicodedata
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, TextIO, Tuple

from loguru import logger

from ..Canvas.archive import export_canvas_archive, validate_exported_canvas_origins
from ..DB.assistant_generation_state import normalize_assistant_generation_state
from ..Chat.citation_service_factory import (
    build_local_citation_conversation_service,
)
from ..Provider_Contract.provider_continuation import (
    dump_provider_continuation_json,
    parse_provider_continuation_json,
)
from ..Provider_Contract.thinking_blocks import (
    THINKING_EXPORT_WARNING,
    ThinkingEnvelopeValidationError,
    ThinkingEnvelopeVersionError,
    normalize_thinking_history_policy,
    thinking_envelope_to_exchange,
)
from ..config import load_console_library_migration_seed
from ..DB.ChaChaNotes_DB import CharactersRAGDB
from ..DB.Client_Media_DB_v2 import MediaDatabase, fetch_keywords_for_media_batch
from ..DB.Prompts_DB import PromptsDatabase
from ..Notes.note_frontmatter import render_note_frontmatter
from ..Prompt_Management.prompt_chatbook_record import encode_chatbook_prompt_record
from ..STT.persistence import load_transcription_provenance_document
from ..Utils.input_validation import sanitize_string
from ..Utils.path_validation import validate_filename
from ..Utils.paths import get_user_data_dir
from ..Utils.private_paths import secure_private_directory
from ..Utils.text import sanitize_filename
from .archive_paths import is_unsafe_member_component
from .chatbook_models import (
    ChatbookContent,
    ChatbookManifest,
    ChatbookVersion,
    ContentItem,
    ContentType,
    Relationship,
)
from tldw_chatbook.Utils.timestamps import utc_now_iso

#: Ids per keyword batch read (``_read_keywords_in_slices``). Each reader
#: binds one SQL variable per id and SQLite caps bound variables (32,766;
#: 999 before 3.32), so a Library with more items than that used to fail
#: the whole export on ``too many SQL variables`` (TASK-34000.19 fix round
#: 1, I-2). Same figure as ``ChaChaNotes_DB._ID_LIST_BATCH_CAP``.
_KEYWORD_READ_BATCH_CAP = 500

CITATION_MESSAGE_EXPORT_KEYS = ("citation_validation", "evidence_bundle", "citations")
MAX_CITATION_REPORT_SNIPPET_CHARS = 1000
MAX_CITATION_REPORT_MESSAGES = 100
MAX_CITATION_REPORT_REFERENCES_PER_MESSAGE = 50
MAX_CITATION_REPORT_TOTAL_REFERENCES = 200


def _coerce_media_timestamp(value: Any) -> Optional[datetime]:
    """Normalize a Media DB ``DATETIME`` column to a ``datetime``.

    ``MediaDatabase`` opens its connection with ``PARSE_DECLTYPES`` and a
    registered ``DATETIME`` converter, so ``ingestion_date``/
    ``last_modified`` come back as real ``datetime`` instances (not ISO
    strings) -- ``datetime.fromisoformat`` would raise on them directly.
    """
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


def _content_sources(values):
    owner = values["self"]
    return (
        *owner.db_paths.values(),
        owner.temp_dir,
        values.get("output_path"),
        values.get("chatbook_path"),
    )


#: Longest note file name, in UTF-8 bytes, suffix included: the importer
#: refuses an archive path part over this (``_MAX_ARCHIVE_PATH_COMPONENT_BYTES``)
#: and Linux and APFS refuse to create such a file.
_MAX_NOTE_FILE_NAME_BYTES = 255

#: Names one note may try that exist on disk before its export gives up on
#: it. The bundle directory is new, so only a filesystem that reports every
#: name as existing gets near this; the cap keeps that from spinning the
#: export worker forever.
_MAX_NOTE_FILE_NAME_ATTEMPTS = 10_000

#: Windows device names (Microsoft's "Naming Files, Paths, and Namespaces"
#: list, ``COM0``/``LPT0`` and the superscript digits included). ``CON.md``,
#: ``nul.md`` or ``COM1.old.md`` opens the device rather than a file: the
#: part before the first dot counts, trailing spaces ignored, any case.
_WINDOWS_DEVICE_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{port}{digit}" for port in ("COM", "LPT") for digit in "0123456789¹²³"}
)


def _bundle_name_key(name: str) -> str:
    """Return the key the importer's archive preflight compares member paths by."""
    return unicodedata.normalize("NFC", name).casefold()


class _NoteFileNamer:
    """Create each exported note's file under a name no other note in the bundle has.

    TASK-34000.81: the name was ``sanitize_filename(title) + ".md"``, so titles
    that sanitize alike (``a/b`` and ``a:b`` are both ``ab``) or differ only in
    case or Unicode normalization wrote ONE file, and the second body
    overwrote the first. Now:

    * a taken name gets `` (2)``, `` (3)``... before ``.md``. Names are equal
      when NFC-normalized and casefolded, the key the importer's archive
      preflight rejects duplicate members by and a superset of what NTFS and
      APFS treat as one file;
    * the file is created with mode ``"x"``, so a name the key cannot see as
      taken (an NTFS 8.3 short name such as ``MEETIN~1.md`` resolving to an
      existing long name) moves on to the next number instead of overwriting;
    * every name fits in 255 UTF-8 bytes, suffix included, cut on a character
      boundary;
    * a title that sanitizes to nothing starts at ``(2).md``, and a Windows
      device stem (``CON``, ``nul``, ``COM1.old``) gets a leading ``_``.
      Treating the device name as taken is not enough: every numbered name
      of ``COM1.old`` (``COM1.old (2).md``...) is still the device.

    The next number per stem is kept, so many identical titles cost linear
    rather than quadratic time. After ``_MAX_NOTE_FILE_NAME_ATTEMPTS`` names
    that already exist on disk, ``create`` raises ``FileExistsError`` and
    that one note is skipped and logged.
    """

    def __init__(self) -> None:
        self._taken: Set[str] = set()
        self._next_number: Dict[str, int] = {}

    def create(
        self,
        directory: Path,
        title: str,
        *,
        note_id: object | None = None,
    ) -> Tuple[Path, TextIO]:
        """Create a new file for a note titled ``title`` and open it for writing.

        Args:
            directory: The bundle's ``content/notes`` directory.
            title: The note's title.
            note_id: Optional note identifier; when supplied and the sanitized
                name is unsafe on Windows (device name or control characters,
                TASK-46458), the file is named from a hash of ``note_id``.

        Returns:
            The created path and its open text handle (UTF-8, no newline
            translation); the caller closes it.

        Raises:
            FileExistsError: ``_MAX_NOTE_FILE_NAME_ATTEMPTS`` of the names
                this call tried already existed on disk (counted over the
                whole call, never reset). The message carries no path, since
                a path holds the note's title.
        """
        stem = sanitize_filename(title)
        if note_id is not None and is_unsafe_member_component(f"{stem}.md"):
            digest = hashlib.sha256(str(note_id).encode("utf-8"))
            stem = f"note-{digest.hexdigest()[:12]}"
        elif stem.partition(".")[0].rstrip(" ").upper() in _WINDOWS_DEVICE_STEMS:
            stem = f"_{stem}"
        stem_key = _bundle_name_key(stem)
        number = self._next_number.get(stem_key, 1 if stem else 2)
        attempts_on_disk = 0
        while True:
            name = self._name(stem, number)
            number += 1
            key = _bundle_name_key(name)
            if key in self._taken:
                continue
            self._taken.add(key)
            path = directory / name
            try:
                handle = open(path, "x", encoding="utf-8", newline="")
            except FileExistsError:
                attempts_on_disk += 1
                if attempts_on_disk >= _MAX_NOTE_FILE_NAME_ATTEMPTS:
                    self._next_number[stem_key] = number
                    raise FileExistsError(
                        f"no free note file name after {attempts_on_disk} tries"
                    ) from None
                continue
            self._next_number[stem_key] = number
            return path, handle

    @staticmethod
    def _name(stem: str, number: int) -> str:
        if number == 1:
            suffix = ".md"
        elif stem:
            suffix = f" ({number}).md"
        else:
            suffix = f"({number}).md"
        budget = _MAX_NOTE_FILE_NAME_BYTES - len(suffix.encode("utf-8"))
        head = stem.encode("utf-8")[:budget].decode("utf-8", "ignore")
        return f"{head}{suffix}"


@dataclass(frozen=True)
class ExportProgress:
    """A single progress tick emitted during chatbook creation."""

    phase: str
    current: int
    total: int


class ChatbookExportCancelled(Exception):
    """Raised internally when cancel_check() returns True at a checkpoint."""


class _ConversationGraphProjectionError(RuntimeError):
    """Raised when a V2 export cannot read the complete message graph."""


class PromptChatbookExportError(RuntimeError):
    """Report one bounded Prompt collection failure.

    Attributes:
        archive_item_id: Opaque archive-local Prompt identifier.
        category: Fixed stage where collection failed.
    """

    def __init__(self, archive_item_id: str, category: str) -> None:
        self.archive_item_id = archive_item_id
        self.category = category
        super().__init__("Unable to export one or more Prompts.")

    def __repr__(self) -> str:
        return (
            "PromptChatbookExportError("
            f"archive_item_id={self.archive_item_id!r}, category={self.category!r})"
        )


class ChatbookExportEmptyError(RuntimeError):
    """Every selected item failed to collect -- refuse to write the archive.

    task-32232: ``create_chatbook`` raises this instead of packaging a
    bundle holding only a README and ``content_items: []`` while reporting
    success (the Library's selected-media export did exactly that for
    every canonical ``local:media:<n>`` id).

    Attributes:
        requested: How many selected items the run started with.
    """

    def __init__(self, requested: int) -> None:
        """Build the error for a selection that collected nothing.

        Args:
            requested: How many items the run had selected -- every one of
                which failed to collect. Always >= 1: the guard that raises
                this never fires for an empty selection.
        """
        self.requested = requested
        super().__init__(
            f"Export produced no content: none of the {requested} selected "
            "items could be collected."
        )


#: The content types ``create_chatbook`` actually collects. ``EMBEDDING``/
#: ``EVALUATION`` have no collector, so a selection naming one must not
#: count towards the "asked for N, collected 0" guard below.
_COLLECTED_CONTENT_TYPES = frozenset(
    {
        ContentType.CONVERSATION,
        ContentType.NOTE,
        ContentType.CHARACTER,
        ContentType.MEDIA,
        ContentType.PROMPT,
        ContentType.KEPT_BRIEFING,
    }
)


class ChatbookCreator:
    """Service for creating chatbooks from database content."""

    @content_call(lambda values: ())
    def __init__(self, db_paths: Dict[str, str]):
        """
        Initialize the chatbook creator.

        Args:
            db_paths: Dictionary mapping database names to their paths
        """
        logger.info(f"ChatbookCreator.__init__: Initializing with db_paths={db_paths}")
        self.db_paths = db_paths
        try:
            configured_temp_dir = get_user_data_dir() / "temp" / "chatbooks"
            logger.info(
                "ChatbookCreator.__init__: Creating temp directory at "
                f"{configured_temp_dir}"
            )
            with content_operation((configured_temp_dir,)):
                self.temp_dir = secure_private_directory(
                    configured_temp_dir,
                    create=True,
                    application_owned=True,
                ).lexical_path
        except OSError as exc:
            # The system temp root may be aliased (e.g. /var on macOS).
            # Resolve its parent while retaining the created leaf for validation.
            with content_operation((Path(tempfile.gettempdir()).resolve(),)):
                created = Path(tempfile.mkdtemp(prefix="tldw_chatbook-chatbooks-"))
                fallback_root = created.parent.resolve() / created.name
                with content_operation((fallback_root,)):
                    self.temp_dir = secure_private_directory(
                        fallback_root, create=False, application_owned=True
                    ).lexical_path
            logger.warning(f"Configured Chatbook temporary directory unavailable ({type(exc).__name__}); using private temporary storage.")
        self.missing_dependencies: Set[int] = set()
        self.auto_included_characters: Set[int] = set()
        self._selected_characters: Set[str] = (
            set()
        )  # Track explicitly selected characters
        # Progress/cancel hooks are stored per-thread so a single ChatbookCreator
        # instance reused across exports (e.g. ChatbookCreationWindow keeps one)
        # can never have one export's callbacks overwrite another's if two ever
        # run concurrently on different threads.
        self._thread_local = threading.local()
        logger.info("ChatbookCreator.__init__: Initialization complete")

    def _emit_progress(self, phase: str, current: int, total: int) -> None:
        cb = getattr(self._thread_local, "progress_callback", None)
        if cb is None:
            return
        try:
            cb(ExportProgress(phase=phase, current=current, total=total))
        except Exception:
            logger.opt(exception=True).debug(
                "ChatbookCreator: progress_callback raised; ignored"
            )

    def _check_cancel(self) -> None:
        cancel_check = getattr(self._thread_local, "cancel_check", None)
        if cancel_check is not None and cancel_check():
            raise ChatbookExportCancelled()

    def _cleanup_run(self, work_dir: Optional[Path]) -> None:
        """Remove this run's temp artifacts on any exit path.

        ``work_dir`` is a temp directory we created (safe to rmtree).
        Partial archive cleanup is owned by ``_create_zip_archive``, which can
        distinguish a file it created from a pre-existing sibling.
        """
        if work_dir is not None:
            try:
                if work_dir.is_dir():
                    shutil.rmtree(work_dir, ignore_errors=True)
            except OSError:
                logger.opt(exception=True).debug(
                    f"ChatbookCreator: could not remove work_dir {work_dir}"
                )

    @content_call(_content_sources)
    def create_chatbook(
        self,
        name: str,
        description: str,
        content_selections: Dict[ContentType, List[str]],
        output_path: Path,
        author: Optional[str] = None,
        include_media: bool = False,
        media_quality: str = "thumbnail",
        include_embeddings: bool = False,
        tags: List[str] = None,
        categories: List[str] = None,
        auto_include_dependencies: bool = True,
        progress_callback: Optional[Callable[["ExportProgress"], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Create a chatbook from selected content.

        Args:
            name: Name of the chatbook
            description: Description of the chatbook
            content_selections: Dictionary mapping content types to lists of IDs
            output_path: Path where the chatbook should be saved
            author: Author name (optional)
            include_media: Whether to include media files
            media_quality: Quality of media to include (thumbnail/compressed/original)
            include_embeddings: Whether to include embeddings
            tags: List of tags for the chatbook
            categories: List of categories for the chatbook
            auto_include_dependencies: Whether to automatically include missing character dependencies

        Returns:
            Tuple of (success, message, dependency_info)
            dependency_info contains:
                - missing_dependencies: List of character IDs that were referenced but not included
                - auto_included: List of character IDs that were automatically included
        """
        logger.info(f"ChatbookCreator.create_chatbook: Starting creation of '{name}'")
        logger.info(
            f"ChatbookCreator.create_chatbook: Options - include_media={include_media}, media_quality={media_quality}, include_embeddings={include_embeddings}, auto_include_dependencies={auto_include_dependencies}"
        )
        logger.info(
            f"ChatbookCreator.create_chatbook: Content selections - {[(t.value, len(ids)) for t, ids in content_selections.items()]}"
        )

        self._thread_local.progress_callback = progress_callback
        self._thread_local.cancel_check = cancel_check
        work_dir: Optional[Path] = None
        partial_path: Optional[Path] = None
        try:
            # Reset dependency tracking
            self.missing_dependencies.clear()
            self.auto_included_characters.clear()
            self._selected_characters = set(
                content_selections.get(ContentType.CHARACTER, [])
            )
            logger.info(
                f"ChatbookCreator.create_chatbook: Tracking {len(self._selected_characters)} explicitly selected characters"
            )

            # Create temporary working directory
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            work_dir = Path(
                tempfile.mkdtemp(prefix=f"chatbook_{timestamp}_", dir=self.temp_dir)
            )
            logger.info(
                f"ChatbookCreator.create_chatbook: Working directory created at {work_dir}"
            )

            # Initialize manifest
            logger.info("ChatbookCreator.create_chatbook: Initializing manifest")
            manifest = ChatbookManifest(
                version=ChatbookVersion.V2,
                name=name,
                description=description,
                author=author,
                include_media=include_media,
                include_embeddings=include_embeddings,
                media_quality=media_quality,
                tags=tags or [],
                categories=categories or [],
            )
            logger.info(
                f"ChatbookCreator.create_chatbook: Manifest created - version {manifest.version}, media={include_media}, embeddings={include_embeddings}"
            )

            # Initialize content container
            content = ChatbookContent()

            # Process each content type
            logger.info("ChatbookCreator.create_chatbook: Processing content types")

            # Collect conversations
            if ContentType.CONVERSATION in content_selections:
                logger.info(
                    f"ChatbookCreator.create_chatbook: Collecting {len(content_selections[ContentType.CONVERSATION])} conversations"
                )
                self._collect_conversations(
                    content_selections[ContentType.CONVERSATION],
                    work_dir,
                    manifest,
                    content,
                    auto_include_dependencies,
                )

            # Collect notes
            if ContentType.NOTE in content_selections:
                logger.info(
                    f"ChatbookCreator.create_chatbook: Collecting {len(content_selections[ContentType.NOTE])} notes"
                )
                self._collect_notes(
                    content_selections[ContentType.NOTE], work_dir, manifest, content
                )

            # Collect characters
            if ContentType.CHARACTER in content_selections:
                logger.info(
                    f"ChatbookCreator.create_chatbook: Collecting {len(content_selections[ContentType.CHARACTER])} characters"
                )
                self._collect_characters(
                    content_selections[ContentType.CHARACTER],
                    work_dir,
                    manifest,
                    content,
                )

            # Collect media (if enabled)
            if include_media and ContentType.MEDIA in content_selections:
                logger.info(
                    f"ChatbookCreator.create_chatbook: Collecting {len(content_selections[ContentType.MEDIA])} media items (quality={media_quality})"
                )
                self._collect_media(
                    content_selections[ContentType.MEDIA],
                    work_dir,
                    manifest,
                    content,
                    media_quality,
                )

            # Collect prompts
            if ContentType.PROMPT in content_selections:
                logger.info(
                    f"ChatbookCreator.create_chatbook: Collecting {len(content_selections[ContentType.PROMPT])} prompts"
                )
                self._collect_prompts(
                    content_selections[ContentType.PROMPT], work_dir, manifest, content
                )

            # Collect kept briefings (task-1870); their kept scripts ride
            # along nested inside each briefing's own payload, never as a
            # separately selectable content type.
            if ContentType.KEPT_BRIEFING in content_selections:
                logger.info(
                    f"ChatbookCreator.create_chatbook: Collecting {len(content_selections[ContentType.KEPT_BRIEFING])} kept briefings"
                )
                self._collect_kept_briefings(
                    content_selections[ContentType.KEPT_BRIEFING],
                    work_dir,
                    manifest,
                    content,
                )

            # Auto-discover relationships
            logger.info("ChatbookCreator.create_chatbook: Discovering relationships")
            self._discover_relationships(manifest, content)

            # Update statistics
            manifest.total_conversations = len(content.conversations)
            manifest.total_notes = len(content.notes)
            manifest.total_characters = len(content.characters)
            manifest.total_media_items = len(content.media_items)
            manifest.total_prompts = len(content.prompts)
            manifest.total_kept_briefings = len(content.kept_briefings)
            logger.info(
                f"ChatbookCreator.create_chatbook: Final stats - conversations={manifest.total_conversations}, notes={manifest.total_notes}, characters={manifest.total_characters}, media={manifest.total_media_items}, prompts={manifest.total_prompts}, kept_briefings={manifest.total_kept_briefings}"
            )

            # task-32232: refuse to write a bundle that carries NOTHING the
            # caller selected. Every collector logs-and-continues per item
            # (a deleted row, an unparseable id, a serialization failure),
            # so a whole selection could fail and still produce a
            # README-plus-empty-manifest archive the caller reported as a
            # success -- the data-loss shape this guard closes. A PARTIAL
            # collection still succeeds (the archive genuinely holds
            # content); only "asked for N, collected 0" fails.
            #
            # Selected media counts as requested even when ``include_media``
            # is False (PR #2568 review): ``ChatbookCreationWindow`` lets a
            # user select only media with "Include media files" unchecked,
            # and skipping the collector under that flag is not a reason to
            # call the resulting empty archive a success.
            requested_items = sum(
                len(ids)
                for content_type, ids in content_selections.items()
                if content_type in _COLLECTED_CONTENT_TYPES
            )
            if requested_items and not manifest.content_items:
                raise ChatbookExportEmptyError(requested_items)

            exported_conversation_ids = tuple(
                str(conversation["id"]) for conversation in content.conversations
            )
            if exported_conversation_ids and self.db_paths.get("ChaChaNotes"):
                canvas_db = CharactersRAGDB(
                    self.db_paths["ChaChaNotes"],
                    "chatbook_canvas_exporter",
                    console_library_migration_seed=load_console_library_migration_seed(),
                )
                try:
                    with canvas_db.transaction():
                        canvas_archive = export_canvas_archive(
                            canvas_db,
                            exported_conversation_ids,
                            work_dir,
                        )
                        validate_exported_canvas_origins(
                            canvas_archive,
                            tuple(content.conversations),
                        )
                finally:
                    canvas_db.close_connection()
                if canvas_archive is not None:
                    manifest.canvas_archive = canvas_archive
                    manifest.version = ChatbookVersion.V4

            # Write manifest
            manifest_path = work_dir / "manifest.json"
            logger.info(
                f"ChatbookCreator.create_chatbook: Writing manifest to {manifest_path}"
            )
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest.to_dict(), f, indent=2, ensure_ascii=False)

            # Create README
            logger.info("ChatbookCreator.create_chatbook: Creating README")
            self._create_readme(work_dir, manifest)

            # Package into archive (atomic finalize: write .partial, then os.replace)
            if output_path.suffix != ".zip":
                output_path = output_path.with_suffix(".zip")
            partial_path = output_path.with_name(output_path.name + ".partial")
            logger.info(
                f"ChatbookCreator.create_chatbook: Creating ZIP archive at {output_path}"
            )
            try:
                self._create_zip_archive(
                    work_dir,
                    output_path,
                    partial_path,
                    deterministic=manifest.version is ChatbookVersion.V4,
                )
            except OSError as error:
                # task-32251 AC#4, narrowed by review F6: ONLY the packaging
                # step. A live export reported `[Errno 2] No such file or
                # directory: '...notes-bundle.zip.partial'` -- an internal
                # temp file the user never named -- and the first fix caught
                # `OSError` for the whole method, so a failure READING a
                # source file would have claimed the bundle could not be
                # written. Those still fall through to the generic branch.
                # Metadata only, deliberately: an OSError's own message
                # carries the destination path, and this sink is persistent.
                logger.error(
                    "ChatbookCreator.create_chatbook: could not write the "
                    "archive error_type={}",
                    type(error).__name__,
                )
                reason = error.strerror or "the file system refused the write"
                return (
                    False,
                    f"Could not write the bundle to {output_path}: {reason}.",
                    {
                        "missing_dependencies": list(self.missing_dependencies),
                        "auto_included": list(self.auto_included_characters),
                    },
                )

            # Best-effort size calc: the archive is already finalized on disk
            # (os.replace done inside _create_zip_archive), so a stat() failure
            # here must NOT flip a successful export into a reported failure.
            try:
                manifest.total_size_bytes = output_path.stat().st_size
                logger.info(
                    f"ChatbookCreator.create_chatbook: Archive size: {manifest.total_size_bytes} bytes"
                )
            except OSError:
                logger.opt(exception=True).debug(
                    "ChatbookCreator.create_chatbook: could not stat finalized archive"
                )

            # (temp work_dir + any leftover .partial are cleaned up in the
            # `finally` below, on every exit path — success, cancel, error.)

            # Prepare dependency info
            dependency_info = {
                "output_path": str(output_path),
                "missing_dependencies": list(self.missing_dependencies),
                "auto_included": list(self.auto_included_characters),
                "archive_version": manifest.version.value,
                "canvas_included": manifest.canvas_archive is not None,
            }

            # Build success message
            message = f"Chatbook created successfully at {output_path}"
            if self.auto_included_characters:
                message += f". Auto-included {len(self.auto_included_characters)} character dependencies"
            if self.missing_dependencies:
                message += f". Warning: {len(self.missing_dependencies)} character dependencies are missing"

            logger.info(f"ChatbookCreator.create_chatbook: Success - {message}")
            return True, message, dependency_info

        except ChatbookExportCancelled:
            logger.info("ChatbookCreator.create_chatbook: cancelled by request")
            return (
                False,
                "Export cancelled",
                {
                    "cancelled": True,
                    "missing_dependencies": list(self.missing_dependencies),
                    "auto_included": list(self.auto_included_characters),
                },
            )
        except ChatbookExportEmptyError as exc:
            # task-32232: the caller renders its own copy for this one --
            # ``dependency_info["empty_export_requested"]`` carries the
            # selection size so the UI can say how many items were asked
            # for without re-deriving it from a message string.
            logger.error(
                "ChatbookCreator.create_chatbook: refused to write an empty "
                "archive ({} items selected, 0 collected)",
                exc.requested,
            )
            return (
                False,
                str(exc),
                {
                    "missing_dependencies": list(self.missing_dependencies),
                    "auto_included": list(self.auto_included_characters),
                    "empty_export_requested": exc.requested,
                },
            )
        except PromptChatbookExportError as exc:
            logger.error(
                "ChatbookCreator.create_chatbook: Prompt export failed "
                "item={} category={}",
                exc.archive_item_id,
                exc.category,
            )
            dependency_info = {
                "missing_dependencies": list(self.missing_dependencies),
                "auto_included": list(self.auto_included_characters),
            }
            return False, "Unable to export one or more Prompts.", dependency_info
        except Exception as e:
            logger.opt(exception=True).error(
                "ChatbookCreator.create_chatbook: Error creating chatbook"
            )
            dependency_info = {
                "missing_dependencies": list(self.missing_dependencies),
                "auto_included": list(self.auto_included_characters),
            }
            return False, f"Error creating chatbook: {str(e)}", dependency_info
        finally:
            # Single cleanup point for every exit path (success/cancel/error):
            # remove the temp work_dir and any leftover .partial archive, and
            # clear this thread's hooks so a reused instance never leaks them.
            self._cleanup_run(work_dir)
            self._thread_local.progress_callback = None
            self._thread_local.cancel_check = None

    @content_call(_content_sources)
    def _collect_conversations(
        self,
        conversation_ids: List[str],
        work_dir: Path,
        manifest: ChatbookManifest,
        content: ChatbookContent,
        auto_include_dependencies: bool,
    ) -> None:
        """Collect conversations and their messages."""
        logger.info(
            f"ChatbookCreator._collect_conversations: Collecting {len(conversation_ids)} conversations"
        )
        db_path = self.db_paths.get("ChaChaNotes")
        if not db_path:
            logger.warning(
                "ChatbookCreator._collect_conversations: ChaChaNotes database path not configured"
            )
            return

        db = own_database(
            CharactersRAGDB(
                db_path,
                "chatbook_creator",
                console_library_migration_seed=load_console_library_migration_seed(),
            )
        )
        try:
            self._collect_conversations_with_database(
                conversation_ids,
                work_dir,
                manifest,
                content,
                auto_include_dependencies,
                db=db,
            )
        finally:
            db.close_connection()

    def _collect_conversations_with_database(
        self,
        conversation_ids: list[str],
        work_dir: Path,
        manifest: ChatbookManifest,
        content: ChatbookContent,
        auto_include_dependencies: bool,
        *,
        db: CharactersRAGDB,
    ) -> None:
        """Collect conversations through one caller-owned database handle."""

        conversation_service, _, _ = build_local_citation_conversation_service(
            db,
            sidecar_path=get_user_data_dir() / "tldw_chatbook_chat_rag_context.json",
        )
        conv_dir = work_dir / "content" / "conversations"
        conv_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"ChatbookCreator._collect_conversations: Created conversations directory at {conv_dir}"
        )
        # TASK-34000.19 (L-04): one batch read of the active keyword
        # membership for the whole selection -- ADR-057's shape for Prompts.
        # It rides in the conversation's own JSON (``keywords``) and in the
        # manifest item's ``tags``; a conversation with none carries ``[]``
        # in both. The reader pre-seeds every requested id with ``[]`` and
        # returns keyword ROW dicts, so the text is ``row["keyword"]``.
        keywords_by_conversation = self._read_keywords_in_slices(
            [str(conv_id) for conv_id in conversation_ids],
            db.get_keywords_for_conversations,
        )

        total = len(conversation_ids)
        for idx, conv_id in enumerate(conversation_ids):
            self._check_cancel()
            self._emit_progress("conversations", idx + 1, total)
            logger.debug(
                f"ChatbookCreator._collect_conversations: Processing conversation {conv_id}"
            )
            try:
                # Get conversation details
                conv = db.get_conversation_by_id(conv_id)
                if not conv:
                    logger.warning(
                        f"ChatbookCreator._collect_conversations: Conversation {conv_id} not found"
                    )
                    continue

                # V2 is a graph package, so include inactive variants and
                # tombstones rather than flattening the currently visible path.
                db_messages = self._conversation_graph_messages(db, str(conv_id))
                context_messages = conversation_service.get_messages_with_context(
                    conv_id
                )
                messages = self._merge_message_context(db_messages, context_messages)
                logger.debug(
                    f"ChatbookCreator._collect_conversations: Found {len(messages) if messages else 0} messages for conversation {conv_id}"
                )

                # Create conversation data
                # Convert datetime to string if needed
                created_at = conv["created_at"]
                if hasattr(created_at, "isoformat"):
                    created_at = created_at.isoformat()

                last_modified = conv.get("last_modified", conv["created_at"])
                if hasattr(last_modified, "isoformat"):
                    last_modified = last_modified.isoformat()

                exported_messages: list[dict[str, Any]] = []
                citation_messages: list[dict[str, Any]] = []
                # Positions >= 1 are batch-fetched per CHUNK of messages —
                # batching keeps the query count low while bounding peak
                # memory (the rows carry BLOBs; an attachment-heavy
                # conversation must not materialize every image at once).
                # Position 0 rides in each message row's legacy image columns.
                for chunk_start in range(
                    0, len(messages), self._ATTACHMENT_FETCH_CHUNK
                ):
                    chunk = messages[
                        chunk_start : chunk_start + self._ATTACHMENT_FETCH_CHUNK
                    ]
                    chunk_ids = [
                        str(msg["id"]) for msg in chunk if msg.get("id") is not None
                    ]
                    extra_attachments = (
                        db.get_attachments_for_messages(chunk_ids) if chunk_ids else {}
                    )
                    self._export_message_chunk(
                        chunk,
                        extra_attachments,
                        conv_dir,
                        exported_messages,
                        citation_messages,
                    )
                title = conv.get("title", conv.get("conversation_name", "Untitled"))
                from tldw_chatbook.Chat.reasoning_prefill_persistence import (
                    prefill_exchange_metadata,
                )

                citation_metadata: dict[str, Any] = {}
                if citation_messages:
                    citation_report_path, citation_report_metadata = (
                        self._write_conversation_citation_report(
                            conv_dir,
                            str(conv_id),
                            title,
                            citation_messages,
                        )
                    )
                    citation_metadata = self._conversation_citation_export_metadata(
                        citation_messages,
                        citation_report_path,
                    )
                    citation_metadata.update(citation_report_metadata)

                active_leaf = db.get_conversation_active_leaf(str(conv_id))
                if not isinstance(active_leaf, (str, int)):
                    active_leaf = None
                conv_data = {
                    "id": str(conv["id"]),
                    "name": title,
                    "created_at": created_at,
                    "updated_at": last_modified,
                    "character_id": conv.get("character_id"),
                    "metadata": prefill_exchange_metadata(conv.get("metadata")),
                    "thinking_history_policy": normalize_thinking_history_policy(
                        conv.get("thinking_history_policy")
                    ),
                    "active_leaf_message_id": str(active_leaf)
                    if active_leaf is not None
                    else None,
                    "messages": exported_messages,
                    "keywords": [
                        row["keyword"]
                        for row in keywords_by_conversation.get(str(conv_id), [])
                    ],
                }
                conv_data["selected_path_message_ids"] = self._selected_path_ids(
                    exported_messages,
                    conv_data["active_leaf_message_id"],
                )
                contains_private = any(
                    "_private" in message for message in exported_messages
                )
                contains_thinking = any(
                    bool(message.get("_thinking", {}).get("blocks"))
                    for message in exported_messages
                )
                if contains_private:
                    conv_data["private_data_warning"] = (
                        "This conversation contains private provider continuation data."
                    )
                    citation_metadata["contains_private_provider_continuation"] = True
                if contains_thinking:
                    citation_metadata["contains_model_thinking"] = True
                if contains_private or contains_thinking:
                    conv_data["sensitive_data_warning"] = THINKING_EXPORT_WARNING
                    citation_metadata["sensitive_data_warning"] = (
                        THINKING_EXPORT_WARNING
                    )

                # Write conversation file
                conv_file = self._conversation_export_path(
                    conv_dir, str(conv_id), ".json"
                )
                with open(conv_file, "w", encoding="utf-8") as f:
                    json.dump(conv_data, f, indent=2, ensure_ascii=False)

                # Add to content
                content.conversations.append(conv_data)

                # Add to manifest
                manifest.content_items.append(
                    ContentItem(
                        id=str(conv_id),
                        type=ContentType.CONVERSATION,
                        title=title,
                        created_at=datetime.fromisoformat(conv_data["created_at"]),
                        updated_at=datetime.fromisoformat(conv_data["updated_at"]),
                        tags=list(conv_data["keywords"]),
                        metadata=citation_metadata,
                        file_path=f"content/conversations/{conv_file.name}",
                    )
                )

                # Track character dependency if present
                if conv.get("character_id"):
                    self._add_character_dependency(
                        conv["character_id"],
                        manifest,
                        content,
                        work_dir,
                        auto_include_dependencies,
                    )

            except _ConversationGraphProjectionError:
                raise
            except Exception as e:
                logger.error(f"Error collecting conversation {conv_id}: {e}")

    # Messages per get_attachments_for_messages call during export: batches
    # queries while bounding how many attachment BLOBs sit in memory at once.
    _ATTACHMENT_FETCH_CHUNK = 50

    @staticmethod
    def _read_keywords_in_slices(
        ids: Sequence[Any],
        reader: Callable[[list[Any]], Mapping[Any, Any]],
    ) -> dict[Any, Any]:
        """Run one keyword batch reader over ``ids`` in bounded slices.

        Each reader binds one SQL variable per id, so an unsliced read of a
        selection larger than SQLite's variable limit raised ``too many SQL
        variables`` before the per-item loop and failed the whole export
        (TASK-34000.19 fix round 1, I-2). ``_KEYWORD_READ_BATCH_CAP`` ids
        per slice, the shape of ``ChaChaNotes_DB._ID_LIST_BATCH_CAP``.

        Args:
            ids: The whole selection, already in the reader's own id type.
            reader: One of the three batch readers, taking a list of ids.

        Returns:
            The merged per-id result of every slice.
        """
        merged: dict[Any, Any] = {}
        cap = max(1, int(_KEYWORD_READ_BATCH_CAP))
        for start in range(0, len(ids), cap):
            merged.update(reader(list(ids[start : start + cap])))
        return merged

    @staticmethod
    def _frontmatter_safe_keyword(keyword: str) -> bool:
        """Whether ``keyword`` can sit on a note's frontmatter ``tags:`` line.

        The line is plain text inside a ``---`` fence that the importer
        splits on, so a keyword holding a line break or ``---`` would
        corrupt the imported body. Such keywords stay in the manifest (the
        record) and are left out of this one line (fix round 1, M-6).
        """
        return (
            "---" not in keyword and "\n" not in keyword and "\r" not in keyword
        )

    @staticmethod
    def _conversation_graph_messages(
        db: CharactersRAGDB, conversation_id: str, *, limit: int | None = None
    ) -> list[dict[str, Any]]:
        """Return graph rows in archive order, optionally capped at SQL fetch.

        Args:
            db: Caller-owned database handle.
            conversation_id: Conversation whose complete graph is projected.
            limit: Optional SQL row ceiling, including any overflow sentinel.

        Returns:
            Message mappings in timestamp and insertion order.

        Raises:
            _ConversationGraphProjectionError: The database returns no row list.
        """
        cursor = db.execute_query(
            """
            SELECT id, conversation_id, parent_message_id, sender, content,
                   image_data, image_mime_type, timestamp, role, deleted,
                   variant_of, variant_number, is_selected_variant,
                   total_variants, provider_continuation_json,
                   thinking_blocks_json, assistant_generation_state
              FROM messages
             WHERE conversation_id = ?
             ORDER BY timestamp ASC, rowid ASC
            """
            + (" LIMIT ?" if limit is not None else ""),
            (conversation_id, limit) if limit is not None else (conversation_id,),
        )
        rows = cursor.fetchall()
        if not isinstance(rows, list):
            raise _ConversationGraphProjectionError(
                "Conversation graph projection unavailable."
            )
        return [dict(row) for row in rows]

    @staticmethod
    def _selected_path_ids(
        messages: Sequence[Mapping[str, Any]], active_leaf_message_id: object
    ) -> list[str]:
        """Return the root-to-leaf owner path without flattening siblings."""
        by_id = {str(message["id"]): message for message in messages}
        current = str(active_leaf_message_id) if active_leaf_message_id else None
        path: list[str] = []
        seen: set[str] = set()
        while current in by_id and current not in seen:
            seen.add(current)
            path.append(current)
            parent = by_id[current].get("parent_id")
            current = str(parent) if parent is not None else None
        path.reverse()
        return path

    @classmethod
    def _export_message_chunk(
        cls,
        chunk: Sequence[Mapping[str, Any]],
        extra_attachments: Mapping[str, list],
        conv_dir: Path,
        exported_messages: list,
        citation_messages: list,
    ) -> None:
        """Export one chunk of a conversation's messages.

        Args:
            chunk: Message rows for this chunk, in conversation order.
            extra_attachments: Positions >= 1 rows keyed by message id
                (fetched for exactly this chunk).
            conv_dir: The chatbook work dir's conversations directory.
            exported_messages: Accumulator for every exported message dict.
            citation_messages: Accumulator for citation-bearing messages.
        """
        for order, msg in enumerate(chunk, start=len(exported_messages)):
            timestamp = msg.get("timestamp") or msg.get("created_at") or utc_now_iso()
            if hasattr(timestamp, "isoformat"):
                timestamp = timestamp.isoformat()
            message_id = msg.get("id")
            message_data = {
                "id": str(message_id),
                "parent_id": str(msg["parent_message_id"])
                if msg.get("parent_message_id") is not None
                else None,
                "role": msg.get("role") or msg.get("sender"),
                "content": msg["message"]
                if "message" in msg
                else msg.get("content", ""),
                "timestamp": timestamp,
                "order": order,
                "deleted": bool(msg.get("deleted")),
                "variant_of": str(msg["variant_of"])
                if msg.get("variant_of") is not None
                else None,
                "variant_number": int(msg.get("variant_number") or 1),
                "is_selected_variant": bool(msg.get("is_selected_variant")),
                "total_variants": int(msg.get("total_variants") or 1),
            }
            private_json = msg.get("provider_continuation_json")
            checkpoint = None
            if private_json is not None:
                checkpoint = parse_provider_continuation_json(private_json)
                canonical = dump_provider_continuation_json(checkpoint)
                message_data["_private"] = {
                    "provider_continuation": json.loads(canonical or "null")
                }
            # Soft deletion retains the durable semantic envelope and only
            # changes visibility/ownership. V2 archives keep the tombstone for
            # graph identity, but the V2 importer deliberately rejects
            # `_thinking` on a deleted row. Project only active thinking into
            # the archive; do not mutate the retained database bytes or strip
            # the separately governed private continuation.
            thinking_json = (
                None if message_data["deleted"] else msg.get("thinking_blocks_json")
            )
            if thinking_json is not None:
                if message_data["role"] != "assistant":
                    raise _ConversationGraphProjectionError(
                        "Conversation graph projection unavailable."
                    )
                try:
                    thinking_payload = thinking_envelope_to_exchange(thinking_json)
                except ThinkingEnvelopeVersionError as error:
                    raise _ConversationGraphProjectionError(str(error)) from None
                except ThinkingEnvelopeValidationError:
                    raise _ConversationGraphProjectionError(
                        "Conversation graph projection unavailable."
                    ) from None
                if thinking_payload is not None:
                    message_data["_thinking"] = thinking_payload
            raw_state = msg.get("assistant_generation_state")
            if raw_state is not None and message_data["role"] != "assistant":
                raise _ConversationGraphProjectionError(
                    "Conversation graph projection unavailable."
                )
            try:
                generation_state = normalize_assistant_generation_state(
                    role=message_data["role"],
                    raw_state=raw_state,
                    has_valid_active_continuation=(
                        checkpoint is not None and checkpoint.state == "active"
                    ),
                )
            except ValueError:
                raise _ConversationGraphProjectionError(
                    "Conversation graph projection unavailable."
                ) from None
            message_data["assistant_generation_state"] = (
                generation_state.value if generation_state is not None else None
            )
            attachment_entries = cls._export_message_attachments(
                msg,
                extra_attachments.get(str(message_id), []),
                conv_dir,
                str(message_id),
            )
            if attachment_entries:
                message_data["attachments"] = attachment_entries
            citation_payload = cls._message_citation_export_payload(msg)
            if citation_payload:
                message_data.update(citation_payload)
                citation_messages.append(message_data)
            exported_messages.append(message_data)

    _ATTACHMENT_MIME_EXTENSIONS = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
        "image/gif": ".gif",
        "image/bmp": ".bmp",
        "image/tiff": ".tiff",
        "image/svg+xml": ".svg",
    }

    @classmethod
    def _attachment_extension(cls, mime_type: Optional[str]) -> str:
        """Return a file extension for an attachment mime type.

        Args:
            mime_type: The attachment's mime type, possibly None/unknown.

        Returns:
            A dotted extension; ``.bin`` when the mime type is unknown.
        """
        if not mime_type:
            return ".bin"
        known = cls._ATTACHMENT_MIME_EXTENSIONS.get(mime_type.lower())
        if known:
            return known
        import mimetypes

        return mimetypes.guess_extension(mime_type) or ".bin"

    @classmethod
    def _export_message_attachments(
        cls,
        msg: Mapping[str, Any],
        extra_rows: list[Mapping[str, Any]],
        conv_dir: Path,
        message_id: str,
    ) -> list[dict[str, Any]]:
        """Write a message's image attachments into the chatbook work dir.

        Position 0 comes from the legacy ``image_data``/``image_mime_type``
        message columns; positions >= 1 from the ``message_attachments``
        table rows. Files land under ``content/conversations/attachments/``
        and the returned entries reference them by chatbook-relative path.

        Args:
            msg: The DB message row (may carry legacy image columns).
            extra_rows: Position-ordered attachment rows (positions >= 1).
            conv_dir: The chatbook work dir's conversations directory.
            message_id: The exported message's id (used in filenames).

        Returns:
            Manifest entries (position, file, mime_type, display_name), or
            an empty list when the message has no attachments.
        """
        if not message_id or message_id == "None":
            return []  # a filename keyed on a missing id would collide/corrupt
        tiers: list[dict[str, Any]] = []
        legacy_data = msg.get("image_data")
        if legacy_data:
            tiers.append(
                {
                    "position": 0,
                    "data": legacy_data,
                    "mime_type": msg.get("image_mime_type") or "image/png",
                    "display_name": "",
                }
            )
        tiers.extend(dict(row) for row in extra_rows)
        entries: list[dict[str, Any]] = []
        attachments_dir = conv_dir / "attachments"
        if any(row.get("data") for row in tiers):
            attachments_dir.mkdir(parents=True, exist_ok=True)
        for row in tiers:
            data = row.get("data")
            if not data:
                continue
            extension = cls._attachment_extension(row.get("mime_type"))
            file_name = f"{message_id}-{row['position']}{extension}"
            (attachments_dir / file_name).write_bytes(data)
            entries.append(
                {
                    "position": row["position"],
                    "file": f"content/conversations/attachments/{file_name}",
                    "mime_type": row.get("mime_type") or "",
                    "display_name": row.get("display_name") or "",
                }
            )
        return entries

    @staticmethod
    def _merge_message_context(
        db_messages: Sequence[Mapping[str, Any]],
        context_messages: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        context_by_id = {
            str(message.get("id")): message for message in context_messages
        }
        merged_messages: list[dict[str, Any]] = []
        for message in db_messages:
            merged = dict(message)
            context = context_by_id.get(str(message.get("id")))
            if context:
                if context.get("rag_context") is not None:
                    merged["rag_context"] = context.get("rag_context")
                if context.get("citations") is not None:
                    merged["citations"] = context.get("citations")
            merged_messages.append(merged)
        return merged_messages

    @staticmethod
    def _message_citation_export_payload(message: Mapping[str, Any]) -> dict[str, Any]:
        """Return JSON-safe citation/evidence payloads attached to an exported message."""
        metadata = (
            message.get("metadata")
            if isinstance(message.get("metadata"), Mapping)
            else {}
        )
        rag_context = (
            message.get("rag_context")
            if isinstance(message.get("rag_context"), Mapping)
            else {}
        )
        payload: dict[str, Any] = {}
        for key in CITATION_MESSAGE_EXPORT_KEYS:
            value = message.get(key)
            if value is None:
                value = metadata.get(key)
            if value is None:
                value = rag_context.get(key)
            if not ChatbookCreator._has_exportable_citation_value(value):
                continue
            payload[key] = ChatbookCreator._json_safe_payload(value)
        return payload

    @staticmethod
    def _conversation_export_path(conv_dir: Path, conv_id: str, suffix: str) -> Path:
        filename = f"conversation_{ChatbookCreator._safe_conversation_file_id(conv_id)}{suffix}"
        validate_filename(filename)
        return conv_dir / filename

    @staticmethod
    def _safe_conversation_file_id(conv_id: str) -> str:
        candidate = sanitize_filename(str(conv_id)).strip().strip(".")
        if candidate:
            filename = f"conversation_{candidate}.json"
            try:
                validate_filename(filename)
                return candidate
            except ValueError:
                pass
        digest = hashlib.sha256(str(conv_id).encode("utf-8")).hexdigest()[:12]
        return f"id-{digest}"

    @staticmethod
    def _has_exportable_citation_value(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, (str, bytes, Mapping, list, tuple, set)):
            return bool(value)
        return True

    @staticmethod
    def _json_safe_payload(value: Any) -> Any:
        to_payload = getattr(value, "to_payload", None)
        if callable(to_payload):
            return ChatbookCreator._json_safe_payload(to_payload())

        model_dump = getattr(value, "model_dump", None)
        if callable(model_dump):
            return ChatbookCreator._json_safe_payload(
                model_dump(mode="json", exclude_none=True)
            )

        if isinstance(value, Mapping):
            return {
                str(key): ChatbookCreator._json_safe_payload(nested_value)
                for key, nested_value in value.items()
            }
        if isinstance(value, (list, tuple, set)):
            return [ChatbookCreator._json_safe_payload(item) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    @staticmethod
    def _conversation_citation_export_metadata(
        citation_messages: list[dict[str, Any]],
        citation_report_path: str,
    ) -> dict[str, Any]:
        evidence_source_count = 0
        evidence_snippet_count = 0
        for message in citation_messages:
            evidence_bundle = message.get("evidence_bundle")
            if not isinstance(evidence_bundle, Mapping):
                continue
            references = evidence_bundle.get("references")
            if not isinstance(references, list):
                continue
            evidence_source_count += len(references)
            evidence_snippet_count += sum(
                1
                for reference in references
                if isinstance(reference, Mapping)
                and ChatbookCreator._citation_report_snippet(reference.get("snippet"))
            )

        return {
            "citation_report_path": citation_report_path,
            "citation_message_count": len(citation_messages),
            "evidence_source_count": evidence_source_count,
            "evidence_snippet_count": evidence_snippet_count,
        }

    def _write_conversation_citation_report(
        self,
        conv_dir: Path,
        conv_id: str,
        title: str,
        citation_messages: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        """Write a human-readable citation/source report for exported conversations."""
        report_file = self._conversation_export_path(conv_dir, conv_id, "_citations.md")
        report_metadata: dict[str, Any] = {}
        total_references_written = 0
        truncated = len(citation_messages) > MAX_CITATION_REPORT_MESSAGES
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(
                f"# Citations and Evidence: {self._markdown_report_text(title)}\n\n"
            )
            for message in citation_messages[:MAX_CITATION_REPORT_MESSAGES]:
                references_remaining = (
                    MAX_CITATION_REPORT_TOTAL_REFERENCES - total_references_written
                )
                if references_remaining <= 0:
                    truncated = True
                    break
                written, section_truncated = (
                    self._write_message_citation_report_section(
                        f,
                        message,
                        references_remaining=references_remaining,
                    )
                )
                total_references_written += written
                truncated = truncated or section_truncated
            if truncated:
                f.write(
                    "Report truncated: full citation and evidence payloads remain "
                    "available in the conversation JSON.\n"
                )
        if truncated:
            report_metadata["citation_report_truncated"] = True
        return f"content/conversations/{report_file.name}", report_metadata

    @staticmethod
    def _write_message_citation_report_section(
        handle: Any,
        message: Mapping[str, Any],
        *,
        references_remaining: int,
    ) -> tuple[int, bool]:
        message_id = ChatbookCreator._markdown_report_text(message.get("id", "unknown"))
        handle.write(f"## Message {message_id}\n\n")
        handle.write(
            f"Role: {ChatbookCreator._markdown_report_text(message.get('role', 'unknown'))}\n\n"
        )

        validation = message.get("citation_validation")
        if isinstance(validation, Mapping):
            status = validation.get("status")
            if status is not None:
                handle.write(
                    f"Citation status: {ChatbookCreator._markdown_report_text(status)}\n"
                )
            cited_ids = validation.get("cited_evidence_ids")
            if isinstance(cited_ids, list) and cited_ids:
                handle.write(
                    "Cited evidence: "
                    f"{', '.join(ChatbookCreator._markdown_report_text(item) for item in cited_ids)}\n"
                )
            unknown_ids = validation.get("unknown_citation_ids")
            if isinstance(unknown_ids, list) and unknown_ids:
                handle.write(
                    "Unknown evidence: "
                    f"{', '.join(ChatbookCreator._markdown_report_text(item) for item in unknown_ids)}\n"
                )
            handle.write("\n")

        evidence_bundle = message.get("evidence_bundle")
        if not isinstance(evidence_bundle, Mapping):
            return 0, False

        bundle_id = evidence_bundle.get("bundle_id")
        query = evidence_bundle.get("query")
        source = evidence_bundle.get("source")
        if bundle_id is not None:
            handle.write(
                f"Evidence bundle: {ChatbookCreator._markdown_report_text(bundle_id)}\n"
            )
        if source is not None:
            handle.write(f"Source: {ChatbookCreator._markdown_report_text(source)}\n")
        if query is not None:
            handle.write(f"Query: {ChatbookCreator._markdown_report_text(query)}\n")
        handle.write("\n")

        references = evidence_bundle.get("references")
        if not isinstance(references, list) or not references:
            return 0, False

        handle.write("### Sources\n\n")
        reference_limit = min(
            len(references),
            references_remaining,
            MAX_CITATION_REPORT_REFERENCES_PER_MESSAGE,
        )
        references_written = 0
        for reference in references[:reference_limit]:
            if not isinstance(reference, Mapping):
                continue
            evidence_id = ChatbookCreator._markdown_report_text(
                reference.get("evidence_id", "unknown")
            )
            title = ChatbookCreator._markdown_report_text(
                reference.get("title", "Untitled source")
            )
            source_type = ChatbookCreator._markdown_report_text(
                reference.get("source_type", "source")
            )
            authority = ChatbookCreator._markdown_report_text(
                reference.get("authority_label", "unknown authority")
            )
            status = ChatbookCreator._markdown_report_text(
                reference.get("status", "unknown")
            )
            handle.write(
                f"- {evidence_id} | {source_type} | {title} | {authority} | {status}\n"
            )
            source_id = reference.get("source_id")
            if source_id is not None:
                handle.write(
                    f"  - Source id: {ChatbookCreator._markdown_report_text(source_id)}\n"
                )
            snippet = ChatbookCreator._citation_report_snippet(reference.get("snippet"))
            if snippet:
                handle.write(f"  - Snippet: {snippet}\n")
            references_written += 1
        handle.write("\n")
        section_truncated = len(references) > reference_limit
        return references_written, section_truncated

    @staticmethod
    def _citation_report_snippet(value: Any) -> str:
        raw = "" if value is None else str(value)
        text = " ".join(raw.split())
        if len(text) > MAX_CITATION_REPORT_SNIPPET_CHARS:
            text = text[: MAX_CITATION_REPORT_SNIPPET_CHARS - 3].rstrip() + "..."
        return ChatbookCreator._markdown_report_text(
            text, max_length=MAX_CITATION_REPORT_SNIPPET_CHARS
        )

    @staticmethod
    def _markdown_report_text(
        value: Any, *, max_length: int = MAX_CITATION_REPORT_SNIPPET_CHARS
    ) -> str:
        raw = "" if value is None else str(value)
        text = " ".join(sanitize_string(raw, max_length=max_length).split())
        return html.escape(text, quote=False).replace("|", "\\|")

    @content_call(_content_sources)
    def _collect_notes(
        self,
        note_ids: List[str],
        work_dir: Path,
        manifest: ChatbookManifest,
        content: ChatbookContent,
    ) -> None:
        """Collect notes and export as markdown."""
        db_path = self.db_paths.get("ChaChaNotes")
        if not db_path:
            return

        db = own_database(
            CharactersRAGDB(
                db_path,
                "chatbook_creator",
                console_library_migration_seed=load_console_library_migration_seed(),
            )
        )
        notes_dir = work_dir / "content" / "notes"
        notes_dir.mkdir(parents=True, exist_ok=True)
        # TASK-34000.19 (L-04): the notes table has no keyword column, so the
        # old ``note.get("keywords")`` was always empty and every note shipped
        # ``"tags": []``. One batch read of the active membership instead
        # (ADR-057's shape for Prompts); the frontmatter ``tags:`` line and
        # the manifest item's ``tags`` both carry it. Ids with no keywords are
        # absent from the result, so a note with none carries ``[]``.
        keywords_by_note = self._read_keywords_in_slices(
            [str(note_id) for note_id in note_ids],
            db.get_keywords_for_notes_batch,
        )

        total = len(note_ids)
        note_file_namer = _NoteFileNamer()
        # Sorted, so which of two colliding titles keeps the plain file name
        # does not change between runs (the creation wizard's selection is a
        # set's order; TASK-34000.81).
        for idx, note_id in enumerate(sorted(note_ids, key=str)):
            self._check_cancel()
            self._emit_progress("notes", idx + 1, total)
            try:
                # Get note details
                note = db.get_note_by_id(note_id)
                if not note:
                    continue

                # Create note metadata
                # Convert datetime to string if needed
                created_at = note["created_at"]
                if hasattr(created_at, "isoformat"):
                    created_at = created_at.isoformat()

                last_modified = note.get("last_modified", note["created_at"])
                if hasattr(last_modified, "isoformat"):
                    last_modified = last_modified.isoformat()

                note_data = {
                    "id": note["id"],
                    "title": note["title"],
                    "content": note["content"],
                    "created_at": created_at,
                    "updated_at": last_modified,
                    "tags": list(keywords_by_note.get(str(note["id"]), [])),
                }

                # Write markdown file
                note_file, note_handle = note_file_namer.create(
                    notes_dir, note["title"], note_id=note["id"]
                )
                with note_handle as f:
                    # Frontmatter through the one YAML renderer (TASK-34000.31):
                    # a title with a colon or a leading ``*``/``#`` is quoted,
                    # tags are a list, and the importer reads it back with the
                    # same ``split_frontmatter`` Add from files… uses.
                    fields: dict[str, object] = {
                        "id": note["id"],
                        "title": note["title"],
                        "created_at": note_data["created_at"],
                        "updated_at": note_data["updated_at"],
                    }
                    # ``_frontmatter_safe_keyword`` stays: the dumper would
                    # quote a keyword holding ``---`` or a line break into
                    # valid YAML, but a reader that still splits on the first
                    # fence -- the pre-fix importer, a foreign tool -- would
                    # cut the body there. The manifest is the record, so the
                    # keyword loses nothing by staying off this block.
                    frontmatter_tags = [
                        tag
                        for tag in note_data["tags"]
                        if self._frontmatter_safe_keyword(tag)
                    ]
                    if frontmatter_tags:
                        fields["tags"] = list(frontmatter_tags)
                    f.write(render_note_frontmatter(fields))
                    f.write("\n")

                    # Write content
                    f.write(note["content"])

                # Add to content
                content.notes.append(note_data)

                # Add to manifest
                manifest.content_items.append(
                    ContentItem(
                        id=note_id,
                        type=ContentType.NOTE,
                        title=note["title"],
                        created_at=datetime.fromisoformat(note_data["created_at"]),
                        updated_at=datetime.fromisoformat(note_data["updated_at"]),
                        tags=note_data["tags"],
                        file_path=f"content/notes/{note_file.name}",
                    )
                )

            except Exception as e:
                logger.error(f"Error collecting note {note_id}: {e}")

    @content_call(_content_sources)
    def _collect_characters(
        self,
        character_ids: List[str],
        work_dir: Path,
        manifest: ChatbookManifest,
        content: ChatbookContent,
    ) -> None:
        """Collect character cards."""
        db_path = self.db_paths.get("ChaChaNotes")
        if not db_path:
            return

        db = own_database(
            CharactersRAGDB(
                db_path,
                "chatbook_creator",
                console_library_migration_seed=load_console_library_migration_seed(),
            )
        )
        chars_dir = work_dir / "content" / "characters"
        chars_dir.mkdir(parents=True, exist_ok=True)

        total = len(character_ids)
        for idx, char_id in enumerate(character_ids):
            self._check_cancel()
            self._emit_progress("characters", idx + 1, total)
            try:
                # Get character card (which includes all details)
                char = db.get_character_card_by_id(int(char_id))
                if not char:
                    continue

                self._write_character_record(char, chars_dir, manifest, content)

            except Exception as e:
                logger.error(f"Error collecting character {char_id}: {e}")

    @staticmethod
    def _write_character_record(
        character: dict,
        directory: Path,
        manifest: ChatbookManifest,
        content: ChatbookContent,
        *,
        auto_included: bool = False,
    ) -> None:
        """Write one portable character in the same form for both selection routes."""
        from ..Character_Chat.character_card_formats import portable_v2_card_data

        character_id = str(character["id"])
        timestamp = datetime.fromisoformat(utc_now_iso())
        record = {
            "id": character["id"],
            "name": character["name"],
            "description": character.get("description", ""),
            "personality": character.get("personality", ""),
            "created_at": timestamp.isoformat(),
            "updated_at": timestamp.isoformat(),
            "spec": "chara_card_v2",
            "spec_version": "2.0",
            "data": portable_v2_card_data(character),
        }
        if (
            isinstance(portrait := character.get("image"), (bytes, bytearray, memoryview))
            and portrait
        ):
            record["image"] = base64.b64encode(portrait).decode("ascii")
            record["image_encoding"] = "base64"
        filename = f"character_{character_id}.json"
        with (directory / filename).open("w", encoding="utf-8") as output:
            json.dump(record, output, indent=2, ensure_ascii=False)
        content.characters.append(record)
        manifest.content_items.append(
            ContentItem(
                id=character_id,
                type=ContentType.CHARACTER,
                title=character["name"],
                description=character.get("description"),
                created_at=timestamp,
                updated_at=timestamp,
                file_path=f"content/characters/{filename}",
                metadata={"auto_included": True} if auto_included else {},
            )
        )

    @content_call(_content_sources)
    def _collect_media(
        self,
        media_ids: List[str],
        work_dir: Path,
        manifest: ChatbookManifest,
        content: ChatbookContent,
        quality: str,
    ) -> None:
        """Collect media items and their files."""
        db_path = self.db_paths.get("Media")
        if not db_path:
            logger.warning("Media database path not configured")
            return

        db = own_database(MediaDatabase(db_path, "chatbook_creator"))
        media_dir = work_dir / "content" / "media"
        media_dir.mkdir(parents=True, exist_ok=True)

        # Create metadata directory
        metadata_dir = media_dir / "metadata"
        metadata_dir.mkdir(exist_ok=True)

        # TASK-34000.19 (L-04): the Media row has no ``media_keywords`` column
        # (keywords live in Keywords/MediaKeywords), so reading that key off
        # the row wrote ``null`` into every metadata JSON. One batch read of
        # the active membership (the MODULE function: ordered, and it filters
        # deleted media as well as deleted keywords); the importer already
        # accepts a list here. An id that is not an integer is left to the
        # per-item loop below, which reports it as not found.
        requested_media_ids: list[int] = []
        for media_id in media_ids:
            try:
                requested_media_ids.append(int(media_id))
            except (TypeError, ValueError):
                continue
        keywords_by_media = self._read_keywords_in_slices(
            requested_media_ids,
            lambda chunk: fetch_keywords_for_media_batch(db, chunk),
        )

        total = len(media_ids)
        for idx, media_id in enumerate(media_ids):
            self._check_cancel()
            self._emit_progress("media", idx + 1, total)
            try:
                # Get media details from database
                media_item = db.get_media_by_id(int(media_id))
                if not media_item:
                    logger.warning(f"Media item not found: {media_id}")
                    continue
                provenance_json = media_item.get("transcription_provenance_json")
                transcription_provenance = (
                    load_transcription_provenance_document(provenance_json)
                    if provenance_json
                    else None
                )

                # Create media data structure.
                # NOTE: the Media table's real columns are ``type``,
                # ``ingestion_date``, and ``last_modified`` -- there is no
                # ``media_type``/``created_at``/``updated_at`` column, so
                # reading those keys off ``media_item`` always resolved to
                # ``None`` and silently dropped the media type and both
                # timestamps from every export.
                media_data = {
                    "id": media_item["id"],
                    "title": media_item.get("title", "Untitled"),
                    "media_type": media_item.get("type"),
                    "url": media_item.get("url"),
                    "author": media_item.get("author"),
                    "content": media_item.get("content", ""),
                    "created_at": media_item.get("ingestion_date"),
                    "updated_at": media_item.get("last_modified"),
                    "metadata": {
                        "ingestion_date": media_item.get("ingestion_date"),
                        "media_keywords": list(
                            keywords_by_media.get(int(media_item["id"]), [])
                        ),
                        "prompt": media_item.get("prompt"),
                        "summary": media_item.get("summary"),
                        "transcription_model": media_item.get("transcription_model"),
                        "transcription_provenance": transcription_provenance,
                    },
                }

                # Handle media file if it exists
                # Note: The current MediaDatabase doesn't store actual file paths,
                # so we'll store the textual content and metadata
                media_filename = f"media_{media_id}"

                # Save media metadata. ``media_item`` comes straight from
                # ``MediaDatabase.get_media_by_id`` -- ``DATETIME``-typed
                # columns (e.g. ``ingestion_date``) round-trip through
                # sqlite3's registered converter as real ``datetime``
                # objects (see ``DB/sqlite_datetime_fix.py``), which plain
                # ``json.dump`` cannot serialize. ``default=str`` renders
                # any such value as its ISO string instead of raising --
                # this previously failed silently (caught by this method's
                # own broad ``except Exception`` below), dropping every
                # media item from the export with no surfaced error.
                metadata_file = metadata_dir / f"{media_filename}.json"
                with open(metadata_file, "w", encoding="utf-8") as f:
                    json.dump(media_data, f, indent=2, ensure_ascii=False, default=str)

                # If media has content (transcription, text, etc.), save it
                if media_item.get("content"):
                    content_file = media_dir / f"{media_filename}.txt"
                    with open(content_file, "w", encoding="utf-8") as f:
                        f.write(media_item["content"])

                # Add to content
                content.media_items.append(media_data)

                # Add to manifest
                manifest.content_items.append(
                    ContentItem(
                        id=media_id,
                        type=ContentType.MEDIA,
                        title=media_item.get("title", "Untitled"),
                        description=media_item.get("summary"),
                        created_at=_coerce_media_timestamp(
                            media_item.get("ingestion_date")
                        )
                        or datetime.now(),
                        updated_at=_coerce_media_timestamp(
                            media_item.get("last_modified")
                        )
                        or datetime.now(),
                        tags=list(media_data["metadata"]["media_keywords"]),
                        metadata={
                            "media_type": media_item.get("type"),
                            "quality": quality,
                            "has_content": bool(media_item.get("content")),
                        },
                        file_path=f"content/media/metadata/{media_filename}.json",
                    )
                )

                logger.info(
                    f"Collected media item: {media_item.get('title', 'Untitled')}"
                )

            except Exception as e:
                logger.error(f"Error collecting media {media_id}: {e}")

    @content_call(_content_sources)
    def _collect_prompts(
        self,
        prompt_ids: List[str],
        work_dir: Path,
        manifest: ChatbookManifest,
        content: ChatbookContent,
    ) -> None:
        """Collect portable Prompt records or abort the whole archive."""
        if not prompt_ids:
            return
        db_path = self.db_paths.get("Prompts")
        if not db_path:
            raise PromptChatbookExportError("item-000001", "source")

        try:
            db = own_database(PromptsDatabase(db_path, "chatbook_creator"))
        except Exception:
            raise PromptChatbookExportError("item-000001", "source") from None
        prompts_dir = work_dir / "content" / "prompts"
        try:
            prompts_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            db.close_connection()
            raise PromptChatbookExportError("item-000001", "write") from None

        total = len(prompt_ids)
        try:
            for idx, selected_id in enumerate(prompt_ids):
                self._check_cancel()
                archive_item_id = f"item-{idx + 1:06d}"
                self._emit_progress("prompts", idx + 1, total)
                try:
                    source_id = int(selected_id)
                except (TypeError, ValueError, OverflowError):
                    raise PromptChatbookExportError(
                        archive_item_id, "selection"
                    ) from None
                try:
                    prompt = db.fetch_prompt_chatbook_snapshot(source_id)
                except Exception:
                    raise PromptChatbookExportError(archive_item_id, "source") from None
                if prompt is None:
                    raise PromptChatbookExportError(archive_item_id, "missing")
                try:
                    prompt_data = encode_chatbook_prompt_record(prompt)
                except Exception:
                    raise PromptChatbookExportError(archive_item_id, "record") from None

                prompt_file = prompts_dir / f"prompt_{archive_item_id}.json"
                try:
                    with open(prompt_file, "w", encoding="utf-8") as handle:
                        json.dump(
                            prompt_data,
                            handle,
                            indent=2,
                            ensure_ascii=False,
                        )
                except Exception:
                    raise PromptChatbookExportError(archive_item_id, "write") from None

                content.prompts.append(prompt_data)
                manifest.content_items.append(
                    ContentItem(
                        id=archive_item_id,
                        type=ContentType.PROMPT,
                        title=prompt_data["name"],
                        description=prompt_data["details"],
                        created_at=None,
                        updated_at=None,
                        file_path=(f"content/prompts/prompt_{archive_item_id}.json"),
                    )
                )
        finally:
            db.close_connection()

    # Kept scripts per briefing are denormalized, small text blobs (preset
    # name + two JSON strings). Export must never silently truncate a
    # briefing's cast history, so `_collect_kept_briefings` pages through
    # `list_kept_scripts` this many rows at a time (rather than a single
    # capped fetch) until a short page signals the end.
    _KEPT_SCRIPTS_EXPORT_PAGE_SIZE = 1000

    @staticmethod
    def _kept_datetime_to_iso(value: Any) -> Optional[str]:
        """Render a kept-row `DATETIME` column for JSON export.

        `covers_from_ts`/`original_created_at`/`kept_at` come back from
        `CharactersRAGDB` as real `datetime` objects (the connection's
        registered `DATETIME` converter -- see `DB/sqlite_datetime_fix.py`),
        which `json.dump` cannot serialize directly.
        """
        if value is None:
            return None
        if hasattr(value, "isoformat"):
            return value.isoformat()
        return str(value)

    @content_call(_content_sources)
    def _collect_kept_briefings(
        self,
        kept_briefing_ids: List[str],
        work_dir: Path,
        manifest: ChatbookManifest,
        content: ChatbookContent,
    ) -> None:
        """Collect kept briefings and their kept scripts.

        Kept scripts are not independently selectable -- they are nested
        inside their parent briefing's JSON payload (mirroring how a
        conversation's messages live inside the conversation's own JSON
        rather than as separate content items), and a second, purely
        human-readable Markdown rendition is written alongside it (the same
        machine-JSON + human-Markdown split conversations use via their
        citation report, and notes use via a single frontmatter+body file).
        """
        db_path = self.db_paths.get("ChaChaNotes")
        if not db_path:
            logger.warning(
                "ChatbookCreator._collect_kept_briefings: ChaChaNotes database path not configured"
            )
            return

        db = own_database(
            CharactersRAGDB(
                db_path,
                "chatbook_creator",
                console_library_migration_seed=load_console_library_migration_seed(),
            )
        )
        kept_dir = work_dir / "content" / "kept_briefings"
        kept_dir.mkdir(parents=True, exist_ok=True)

        total = len(kept_briefing_ids)
        for idx, kept_id_raw in enumerate(kept_briefing_ids):
            self._check_cancel()
            self._emit_progress("kept_briefings", idx + 1, total)
            try:
                kept_id = int(kept_id_raw)
                kept = db.get_kept_briefing(kept_id)
                if not kept:
                    logger.warning(
                        f"ChatbookCreator._collect_kept_briefings: Kept briefing {kept_id} not found"
                    )
                    continue

                scripts: List[Dict[str, Any]] = []
                page_offset = 0
                while True:
                    page = db.list_kept_scripts(
                        kept_id,
                        limit=self._KEPT_SCRIPTS_EXPORT_PAGE_SIZE,
                        offset=page_offset,
                    )
                    scripts.extend(page)
                    if len(page) < self._KEPT_SCRIPTS_EXPORT_PAGE_SIZE:
                        break
                    page_offset += self._KEPT_SCRIPTS_EXPORT_PAGE_SIZE

                script_payloads = [
                    {
                        "source_script_id": script.get("source_script_id"),
                        "preset_name": script.get("preset_name"),
                        "roster_snapshot_json": script.get("roster_snapshot_json"),
                        "turns_json": script.get("turns_json"),
                        "model_used": script.get("model_used"),
                        "original_created_at": self._kept_datetime_to_iso(
                            script.get("original_created_at")
                        ),
                        "kept_at": self._kept_datetime_to_iso(script.get("kept_at")),
                    }
                    for script in scripts
                ]

                kept_at_iso = self._kept_datetime_to_iso(kept.get("kept_at"))
                original_created_at_iso = self._kept_datetime_to_iso(
                    kept.get("original_created_at")
                )
                kept_data = {
                    "source_briefing_id": kept["source_briefing_id"],
                    "watchlist_name": kept.get("watchlist_name"),
                    "body_markdown": kept["body_markdown"],
                    "covers_through_item_id": kept.get("covers_through_item_id"),
                    "covers_from_ts": self._kept_datetime_to_iso(
                        kept.get("covers_from_ts")
                    ),
                    "selection_mode": kept.get("selection_mode"),
                    "model_used": kept.get("model_used"),
                    "item_count": kept.get("item_count", 0),
                    "featured_count": kept.get("featured_count", 0),
                    "overflow_count": kept.get("overflow_count", 0),
                    "origin": kept.get("origin"),
                    "original_created_at": original_created_at_iso,
                    "kept_at": kept_at_iso,
                    "scripts": script_payloads,
                }

                kept_file = kept_dir / f"kept_briefing_{kept_id}.json"
                with open(kept_file, "w", encoding="utf-8") as f:
                    json.dump(kept_data, f, indent=2, ensure_ascii=False)

                title = kept.get("watchlist_name") or f"Kept briefing {kept_id}"
                report_file = kept_dir / f"kept_briefing_{kept_id}.md"
                self._write_kept_briefing_report(report_file, kept_id, title, kept_data)

                content.kept_briefings.append(kept_data)

                manifest.content_items.append(
                    ContentItem(
                        id=str(kept_id),
                        type=ContentType.KEPT_BRIEFING,
                        title=title,
                        description=f"{kept_data['item_count']} items, "
                        f"{len(script_payloads)} kept script(s)",
                        created_at=datetime.fromisoformat(original_created_at_iso)
                        if original_created_at_iso
                        else datetime.now(),
                        updated_at=datetime.fromisoformat(kept_at_iso)
                        if kept_at_iso
                        else datetime.now(),
                        metadata={
                            "origin": kept_data["origin"],
                            "script_count": len(script_payloads),
                        },
                        file_path=f"content/kept_briefings/{kept_file.name}",
                    )
                )

            except Exception as e:
                logger.error(f"Error collecting kept briefing {kept_id_raw}: {e}")

    def _write_kept_briefing_report(
        self,
        report_file: Path,
        kept_id: int,
        title: str,
        kept_data: Dict[str, Any],
    ) -> None:
        """Write a human-readable rendition of a kept briefing + its scripts.

        Purely for human reading -- the importer reconstructs state from the
        JSON payload written alongside this file, never from this Markdown.
        """
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(f"# Kept Briefing: {self._markdown_report_text(title)}\n\n")
            f.write(f"- Kept briefing id (local): {kept_id}\n")
            f.write(f"- Source briefing id: {kept_data['source_briefing_id']}\n")
            f.write(f"- Origin: {self._markdown_report_text(kept_data['origin'])}\n")
            if kept_data.get("model_used"):
                f.write(
                    f"- Model used: {self._markdown_report_text(kept_data['model_used'])}\n"
                )
            f.write(
                f"- Items covered: {kept_data['item_count']} "
                f"(featured {kept_data['featured_count']}, "
                f"overflow {kept_data['overflow_count']})\n"
            )
            if kept_data.get("original_created_at"):
                f.write(f"- Originally created: {kept_data['original_created_at']}\n")
            f.write(f"- Kept at: {kept_data['kept_at']}\n\n")
            f.write("## Body\n\n")
            f.write(kept_data["body_markdown"])
            f.write("\n\n")

            scripts = kept_data.get("scripts") or []
            if scripts:
                f.write(f"## Kept Scripts ({len(scripts)})\n\n")
                for script in scripts:
                    preset_name = self._markdown_report_text(
                        script.get("preset_name", "unknown")
                    )
                    f.write(f"### {preset_name}\n\n")
                    if script.get("source_script_id") is not None:
                        f.write(f"- Source script id: {script['source_script_id']}\n")
                    if script.get("model_used"):
                        f.write(
                            f"- Model used: {self._markdown_report_text(script['model_used'])}\n"
                        )
                    f.write(f"- Kept at: {script.get('kept_at')}\n\n")

    @content_call(_content_sources)
    def _add_character_dependency(
        self,
        character_id: int,
        manifest: ChatbookManifest,
        content: ChatbookContent,
        work_dir: Path,
        auto_include: bool,
    ) -> None:
        """Add a character as a dependency if not already included."""
        # Check if character already in manifest
        for item in manifest.content_items:
            if item.type == ContentType.CHARACTER and item.id == str(character_id):
                return

        # Check if character is explicitly selected
        if str(character_id) in self._selected_characters:
            return  # Will be collected later in _collect_characters

        # Track missing dependency
        self.missing_dependencies.add(character_id)

        if auto_include:
            # Auto-include the character
            db_path = self.db_paths.get("ChaChaNotes")
            if not db_path:
                logger.error(
                    f"Cannot auto-include character {character_id}: Database path not configured"
                )
                return

            db = own_database(
                CharactersRAGDB(
                    db_path,
                    "chatbook_creator",
                    console_library_migration_seed=load_console_library_migration_seed(),
                )
            )

            try:
                # Get character card (which includes all details)
                char = db.get_character_card_by_id(character_id)
                if not char:
                    logger.error(f"Character {character_id} not found in database")
                    return

                chars_dir = work_dir / "content" / "characters"
                chars_dir.mkdir(parents=True, exist_ok=True)
                self._write_character_record(
                    char, chars_dir, manifest, content, auto_included=True
                )

                # Track auto-included character
                self.auto_included_characters.add(character_id)
                self.missing_dependencies.remove(character_id)

                logger.info(
                    f"Auto-included character dependency: {char['name']} (ID: {character_id})"
                )

            except Exception as e:
                logger.error(f"Error auto-including character {character_id}: {e}")
        else:
            logger.warning(
                f"Character {character_id} is referenced but not included in chatbook"
            )

    def _discover_relationships(
        self, manifest: ChatbookManifest, content: ChatbookContent
    ) -> None:
        """Discover relationships between content items."""
        self._check_cancel()
        self._emit_progress("relationships", 1, 1)
        # Find conversation-character relationships
        for conv in content.conversations:
            if conv.get("character_id"):
                # Find if character is in manifest
                char_id = str(conv["character_id"])
                for item in manifest.content_items:
                    if item.type == ContentType.CHARACTER and item.id == char_id:
                        manifest.relationships.append(
                            Relationship(
                                source_id=str(conv["id"]),
                                target_id=char_id,
                                relationship_type="uses_character",
                            )
                        )
                        break

        # TODO: Add more relationship discovery logic
        # - Notes mentioning conversations
        # - Media used in conversations
        # - etc.

    def _create_readme(self, work_dir: Path, manifest: ChatbookManifest) -> None:
        """Create a README file for the chatbook."""
        readme_path = work_dir / "README.md"

        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(f"# {manifest.name}\n\n")
            f.write(f"{manifest.description}\n\n")

            if manifest.author:
                f.write(f"**Author:** {manifest.author}\n\n")

            f.write(
                f"**Created:** {manifest.created_at.strftime('%Y-%m-%d %H:%M')}\n\n"
            )

            f.write("## Contents\n\n")

            if manifest.total_conversations > 0:
                f.write(f"- **Conversations:** {manifest.total_conversations}\n")
            if manifest.total_notes > 0:
                f.write(f"- **Notes:** {manifest.total_notes}\n")
            if manifest.total_characters > 0:
                f.write(f"- **Characters:** {manifest.total_characters}\n")
            if manifest.total_media_items > 0:
                f.write(f"- **Media Items:** {manifest.total_media_items}\n")
            if manifest.total_prompts > 0:
                f.write(f"- **Prompts:** {manifest.total_prompts}\n")
            if manifest.total_kept_briefings > 0:
                f.write(f"- **Kept Briefings:** {manifest.total_kept_briefings}\n")

            if manifest.tags:
                f.write("\n## Tags\n\n")
                f.write(", ".join(manifest.tags))
                f.write("\n")

            sensitive_items = [
                item
                for item in manifest.content_items
                if item.metadata.get("sensitive_data_warning")
            ]
            if sensitive_items:
                f.write("\n## Sensitive conversation data\n\n")
                f.write(f"{THINKING_EXPORT_WARNING}\n")
                if any(
                    item.metadata.get("contains_private_provider_continuation")
                    for item in sensitive_items
                ):
                    f.write(
                        "This chatbook contains private provider continuation data. "
                        "Share it only with trusted recipients.\n"
                    )
            elif any(
                item.metadata.get("contains_private_provider_continuation")
                for item in manifest.content_items
            ):
                f.write("\n## Private provider data\n\n")
                f.write(
                    "This chatbook contains private provider continuation data. "
                    "Share it only with trusted recipients.\n"
                )

            f.write("\n## Structure\n\n")
            f.write("```\n")
            f.write("chatbook/\n")
            f.write("├── manifest.json     # Chatbook metadata\n")
            f.write("├── README.md        # This file\n")
            f.write("└── content/         # Content files\n")
            if manifest.total_conversations > 0:
                f.write("    ├── conversations/   # Chat conversations\n")
            if manifest.total_notes > 0:
                f.write("    ├── notes/          # Markdown notes\n")
            if manifest.total_characters > 0:
                f.write("    ├── characters/     # Character cards\n")
            if manifest.total_media_items > 0:
                f.write("    ├── media/          # Media files and content\n")
                f.write("    │   └── metadata/   # Media metadata JSON files\n")
            if manifest.total_prompts > 0:
                f.write("    ├── prompts/        # Prompts\n")
            if manifest.total_kept_briefings > 0:
                f.write(
                    "    └── kept_briefings/ # Kept briefings (scripts nested inside)\n"
                )
            f.write("```\n")

            f.write("\n## License\n\n")
            if manifest.license:
                f.write(manifest.license)
            else:
                f.write("See individual content files for licensing information.")

    def _create_zip_archive(
        self,
        work_dir: Path,
        output_path: Path,
        partial_path: Path,
        *,
        deterministic: bool = False,
    ) -> None:
        """Zip work_dir into a sibling .partial, then atomically replace output_path."""
        files = [p for p in work_dir.rglob("*") if p.is_file()]
        if deterministic:
            files.sort(key=lambda path: path.relative_to(work_dir).as_posix())
        total = len(files)
        file_fd = -1
        partial_created = False
        try:
            flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
            flags |= getattr(os, "O_NOFOLLOW", 0)
            file_fd = os.open(partial_path, flags, 0o600)
            partial_created = True
            if hasattr(os, "fchmod"):
                os.fchmod(file_fd, 0o600)
            with os.fdopen(file_fd, "w+b") as archive_stream:
                file_fd = -1
                with zipfile.ZipFile(
                    archive_stream,
                    "w",
                    zipfile.ZIP_DEFLATED,
                ) as archive:
                    for idx, file_path in enumerate(files):
                        self._check_cancel()
                        arcname = file_path.relative_to(work_dir).as_posix()
                        if deterministic:
                            info = zipfile.ZipInfo(
                                arcname,
                                date_time=(1980, 1, 1, 0, 0, 0),
                            )
                            info.compress_type = zipfile.ZIP_DEFLATED
                            info.create_system = 3
                            info.external_attr = 0o100600 << 16
                            with (
                                file_path.open("rb") as source,
                                archive.open(info, "w") as destination,
                            ):
                                while chunk := source.read(64 * 1024):
                                    destination.write(chunk)
                        else:
                            archive.write(file_path, arcname)
                        self._emit_progress("packaging", idx + 1, total)
                archive_stream.flush()
                os.fsync(archive_stream.fileno())
            os.replace(partial_path, output_path)
            partial_created = False
        finally:
            if file_fd >= 0:
                os.close(file_fd)
            if partial_created:
                try:
                    if partial_path.is_file():
                        partial_path.unlink()
                except OSError:
                    logger.opt(exception=True).debug(
                        f"ChatbookCreator: could not remove partial {partial_path}"
                    )
