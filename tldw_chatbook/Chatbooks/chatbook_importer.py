# chatbook_importer.py
# Description: Service for importing chatbooks/knowledge packs
#
"""
Chatbook Importer
-----------------

Handles the import and validation of chatbooks into the application.
"""

from tldw_chatbook.Backup_Recovery.local_content_lifetime import call as content_call, own_database

import base64
import binascii
import codecs
import hashlib
import heapq
import json
import os
import re
import shutil
import stat
import tempfile
import unicodedata
import uuid
import zipfile
from contextlib import nullcontext
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Callable, Dict, List, Mapping, Optional, Tuple

import yaml
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from ..Canvas.archive import (
    CANVAS_ARCHIVE_IO_CHUNK_BYTES,
    MAX_DURABLE_SOURCE_BYTES_PER_REVISION,
    CanvasArchiveValidationError,
)
from ..Canvas.repository import (
    CanvasImportBatch,
    CanvasImportDocument,
    CanvasImportRevision,
    CanvasRepository,
)
from ..Character_Chat.character_card_formats import detect_and_parse_character_card
from ..DB.assistant_generation_state import (
    AssistantGenerationState,
    normalize_assistant_generation_state,
)
from ..Chat.chat_conversation_service import ChatConversationService
from ..Chat.citation_service_factory import (
    build_local_citation_conversation_service,
)
from ..Provider_Contract.provider_continuation import (
    ProviderContinuationCheckpoint,
    dump_provider_continuation_json,
    parse_provider_continuation_json,
    read_provider_continuation_json,
)
from ..Provider_Contract.thinking_blocks import (
    preflight_thinking_history_policy,
    thinking_exchange_to_json,
)
from ..config import load_console_library_migration_seed
from ..DB.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from ..DB.Client_Media_DB_v2 import MediaDatabase
from ..DB.Prompts_DB import PromptsDatabase
from ..model_capabilities import moonshot_model_returns_reasoning_content
from ..Notes.note_import_parsers import split_frontmatter
from ..Prompt_Management.prompt_chatbook_record import (
    PromptChatbookRecordError,
    decode_chatbook_prompt_record,
)
from ..Utils.path_validation import validate_filename, validate_path_simple
from ..Utils.paths import get_user_data_dir
from ..Utils.private_paths import secure_private_directory
from .archive_paths import has_unsafe_component, is_anchored_path
from .archive_paths import is_refused_member_component
from .archive_paths import is_past_member_limits, is_unwritable_member_component
from .archive_paths import bundle_text_for_warning, skipped_members_warning
from .bundle_names import (
    bounded_item_id,
    is_name_too_long,
    is_windows_device_name,
)
from .chatbook_models import ChatbookManifest, ChatbookVersion, ContentType
from .conflict_resolver import ConflictResolution, ConflictResolver
from tldw_chatbook.Utils.timestamps import utc_now_iso

#: Fixed-text import warning when a note's or conversation's keyword could
#: not be re-linked (TASK-34000.19 fix round 1, M-3). Never carries the
#: keyword: ADR-057's diagnostics boundary applies to the status too.
KEYWORD_RESTORE_WARNING = (
    "Some keywords could not be restored on an imported note/conversation."
)

_PROMPT_ARCHIVE_ITEM_ID = re.compile(r"(?:[1-9][0-9]*|item-[0-9]{6,})\Z")
_MAX_ARCHIVE_MEMBERS = 10_000
_MAX_ARCHIVE_MEMBER_BYTES = 128 * 1024 * 1024
_MAX_ARCHIVE_TOTAL_BYTES = 512 * 1024 * 1024
_MAX_ARCHIVE_TOTAL_COMPRESSED_BYTES = 512 * 1024 * 1024
_MAX_ARCHIVE_COMPRESSION_RATIO = 1_000
_MAX_ARCHIVE_CONTAINER_BYTES = _MAX_ARCHIVE_TOTAL_COMPRESSED_BYTES + 16 * 1024 * 1024
_MAX_ARCHIVE_PATH_BYTES = 1_024
_MAX_ARCHIVE_PATH_DEPTH = 32
_MAX_ARCHIVE_PATH_COMPONENT_BYTES = 255
#: Plain scalars YAML 1.1 reads as null; a legacy note file's ``id:`` line
#: holding one names no note (TASK-34000.81).
_YAML_NULL_SCALARS = frozenset({"null", "Null", "NULL", "~"})
_ARCHIVE_COPY_CHUNK_BYTES = 64 * 1024
_ARCHIVE_LIMIT_ERROR = "Chatbook archive exceeds safety limits."
_ARCHIVE_SOURCE_PATH_ERROR = "Invalid chatbook source path."
_MAX_V2_GRAPH_MESSAGES = 10_000
_MAX_V2_MESSAGE_ID_CHARS = 256
_MAX_V2_TOTAL_ID_CHARS = 1024 * 1024
_MAX_V2_MESSAGE_CONTENT_CHARS = 1024 * 1024
_MAX_V2_TOTAL_CONTENT_CHARS = 16 * 1024 * 1024
_MAX_V2_TOTAL_PRIVATE_BYTES = 16 * 1024 * 1024
_MAX_V2_TOTAL_THINKING_BYTES = 16 * 1024 * 1024
_MAX_V2_GRAPH_DEPTH = 2_048
_MAX_IMPORT_ERROR_CHARS = 512


class _SameIdentityConversationEnvelope(BaseModel):
    """Bound comparison shapes before graph validation and exact projection."""

    model_config = ConfigDict(strict=True, extra="allow")
    messages: list[dict[str, Any]] = Field(max_length=_MAX_V2_GRAPH_MESSAGES)


def _bounded_error_text(error: BaseException) -> str:
    """Return a log/status-safe exception summary without unbounded payloads."""

    value = str(error)
    if len(value) <= _MAX_IMPORT_ERROR_CHARS:
        return value
    return value[: _MAX_IMPORT_ERROR_CHARS - 3] + "..."


# Outcome vocabulary shared by ``ImportTypeResult`` and ``ImportStatus``
# (task-19734). These name what actually happened, so a caller can never read
# "the import ran" as "items were imported".
IMPORT_OUTCOME_NONE = "none"  # this type was not part of the import at all
IMPORT_OUTCOME_EXCLUDED = "excluded"  # present in the chatbook, not attempted
IMPORT_OUTCOME_EMPTY = "empty"  # nothing to import (an empty chatbook)
IMPORT_OUTCOME_IMPORTED = "imported"  # every attempted item landed
IMPORT_OUTCOME_PARTIAL = "partial"  # some landed, some did not
IMPORT_OUTCOME_SKIPPED = "skipped"  # nothing landed; everything already present
IMPORT_OUTCOME_FAILED = "failed"  # nothing landed and something went wrong
#
# ``empty`` is a claim about the FILE and ``excluded`` a claim about the RUN,
# and they must never be swapped (Qodo review of PR #1945): making
# ``total_items`` count only what the run attempts meant a chatbook whose
# items were all opted out of, or all of types this importer cannot write,
# reported "this chatbook contained no items" -- false, and contradicted by
# the per-type rows and warnings the same run produced.

# The two reasons an item present in a chatbook is never attempted. Defined
# once here so the importer's return message and the wizard's banner name them
# with the same words (task-19734).
LEFT_OUT_BY_OPTIONS_NOUN = "left out by your import options"
UNSUPPORTED_BY_IMPORTER_NOUN = "not supported by this importer"

# The content types this importer can actually write, in dispatch order.
# Anything else in a chatbook's selections is reported as unsupported rather
# than silently inflating the totals (task-19734).
_IMPORTABLE_CONTENT_TYPES: Tuple["ContentType", ...] = (
    ContentType.CHARACTER,
    ContentType.CONVERSATION,
    ContentType.NOTE,
    ContentType.PROMPT,
    ContentType.MEDIA,
    ContentType.KEPT_BRIEFING,
)


class ImportConflict:
    """One chatbook item whose collision key already exists at the destination.

    Produced by :meth:`ChatbookImporter.scan_conflicts` (task-19861): the
    wizard's conflict step shows exactly these findings, and only their
    absence -- after the scan ran -- may ever be phrased as "no conflicts".
    """

    def __init__(self, content_type: "ContentType", title: str, existing_name: str):
        #: The chatbook content type the colliding item belongs to.
        self.content_type = content_type
        #: The colliding item's own name in the chatbook.
        self.title = title
        #: The name (or URL, for media) already present at the destination.
        self.existing_name = existing_name

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"ImportConflict({self.content_type.value!r}, {self.title!r}, "
            f"{self.existing_name!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ImportConflict):
            return NotImplemented
        return (
            self.content_type == other.content_type
            and self.title == other.title
            and self.existing_name == other.existing_name
        )

    def __hash__(self) -> int:
        return hash((self.content_type, self.title, self.existing_name))


class ImportTypeResult:
    """Per-content-type outcome counters for a single import run.

    ``attempted`` is how many items of this type the import was asked to
    write; the other three are what actually happened to them. Nothing here
    is ever derived from a manifest's advertised totals -- that is the whole
    point (task-19734): the UI used to tick "✓ Imported conversations" off a
    manifest count, which stays true even when every item was skipped.
    """

    def __init__(self, content_type: "ContentType"):
        self.content_type = content_type
        self.attempted = 0
        self.excluded = 0
        self.unsupported = 0
        self.successful = 0
        self.skipped = 0
        self.failed = 0

    @property
    def accounted(self) -> int:
        """Items whose fate is known (some paths can bail before recording)."""
        return self.successful + self.skipped + self.failed

    @property
    def left_out(self) -> int:
        """Items present in the chatbook that this run never attempted.

        Two different reasons, deliberately counted apart: ``excluded`` is the
        user's own choice and ``unsupported`` is this importer's limit. They
        must not be reported with each other's words.
        """
        return self.excluded + self.unsupported

    @property
    def outcome(self) -> str:
        """What actually happened to this content type.

        An attempted type that recorded no successes and no skips is
        ``failed``, not ``imported``: an early return (a missing database
        path, say) leaves every counter at zero, and silence must not read
        as success.
        """
        if self.attempted <= 0:
            if self.left_out > 0:
                return IMPORT_OUTCOME_EXCLUDED
            return IMPORT_OUTCOME_NONE
        if self.successful <= 0:
            if self.failed > 0 or self.skipped <= 0:
                return IMPORT_OUTCOME_FAILED
            return IMPORT_OUTCOME_SKIPPED
        if self.successful >= self.attempted:
            return IMPORT_OUTCOME_IMPORTED
        return IMPORT_OUTCOME_PARTIAL

    def to_dict(self) -> dict:
        """Convert this type's result to a dictionary."""
        return {
            "content_type": self.content_type.value,
            "attempted": self.attempted,
            "excluded": self.excluded,
            "unsupported": self.unsupported,
            "successful": self.successful,
            "skipped": self.skipped,
            "failed": self.failed,
            "outcome": self.outcome,
        }


def _content_sources(values):
    owner = values["self"]
    if "db_paths" in values:
        return (get_user_data_dir() / "temp" / "imports",)
    return (*owner.db_paths.values(), owner.temp_dir, values.get("chatbook_path"))


class ImportStatus:
    """Track import progress and results."""

    def __init__(self):
        self.total_items = 0
        self.processed_items = 0
        self.successful_items = 0
        self.failed_items = 0
        self.skipped_items = 0
        self.errors: List[str] = []
        self.warnings: List[str] = []
        # Per-content-type results, keyed by ``ContentType`` (task-19734).
        self.by_type: Dict["ContentType", ImportTypeResult] = {}

    def result_for(self, content_type: "ContentType") -> ImportTypeResult:
        """Return (creating if needed) the result record for one content type."""
        result = self.by_type.get(content_type)
        if result is None:
            result = ImportTypeResult(content_type)
            self.by_type[content_type] = result
        return result

    def result_snapshot(self, content_type: "ContentType") -> ImportTypeResult:
        """Read one type's result without adding it to this run's records."""
        return self.by_type.get(content_type) or ImportTypeResult(content_type)

    def plan(self, content_type: "ContentType", attempted: int) -> ImportTypeResult:
        """Record how many items of ``content_type`` this run will attempt."""
        result = self.result_for(content_type)
        result.attempted += max(0, int(attempted))
        return result

    def exclude(self, content_type: "ContentType", count: int) -> ImportTypeResult:
        """Record items present in the chatbook that the user opted out of."""
        result = self.result_for(content_type)
        result.excluded += max(0, int(count))
        return result

    def mark_unsupported(
        self, content_type: "ContentType", count: int
    ) -> ImportTypeResult:
        """Record items of a type this importer cannot write.

        Counted, not just warned about: these items were in the chatbook and
        did not arrive, and a run that attempted nothing else must be able to
        say so rather than calling the chatbook empty (task-19734).
        """
        result = self.result_for(content_type)
        result.unsupported += max(0, int(count))
        return result

    def record_processed(self, content_type: "ContentType") -> None:
        """Count one item of ``content_type`` as having been reached."""
        self.processed_items += 1
        self.result_for(content_type)

    def record_success(self, content_type: "ContentType") -> None:
        """Count one successfully imported item of ``content_type``."""
        self.successful_items += 1
        self.result_for(content_type).successful += 1

    def record_skipped(self, content_type: "ContentType") -> None:
        """Count one skipped (already present) item of ``content_type``."""
        self.skipped_items += 1
        self.result_for(content_type).skipped += 1

    def record_failure(self, content_type: "ContentType") -> None:
        """Count one failed item of ``content_type``."""
        self.failed_items += 1
        self.result_for(content_type).failed += 1

    @property
    def planned_items(self) -> int:
        """Total items the run was asked to attempt, summed over types."""
        return sum(result.attempted for result in self.by_type.values())

    @property
    def excluded_items(self) -> int:
        """Items the user's own options kept out of this run."""
        return sum(result.excluded for result in self.by_type.values())

    @property
    def unsupported_items(self) -> int:
        """Items of a type this importer cannot write."""
        return sum(result.unsupported for result in self.by_type.values())

    @property
    def left_out_items(self) -> int:
        """Items the chatbook contained and this run never attempted."""
        return self.excluded_items + self.unsupported_items

    def left_out_detail(self) -> str:
        """Name why items were left out, in the words both surfaces use."""
        parts = [
            (self.excluded_items, LEFT_OUT_BY_OPTIONS_NOUN),
            (self.unsupported_items, UNSUPPORTED_BY_IMPORTER_NOUN),
        ]
        return ", ".join(f"{count} {noun}" for count, noun in parts if count > 0)

    @property
    def accounted_items(self) -> int:
        """Items whose fate this run actually recorded."""
        return self.successful_items + self.skipped_items + self.failed_items

    @property
    def attempted_items(self) -> int:
        """Items this run was asked to import, however it found out."""
        return max(self.planned_items, self.total_items, self.accounted_items)

    @property
    def unaccounted_items(self) -> int:
        """Attempted items whose fate was never recorded.

        Non-zero when a content type bails out before recording anything (a
        missing database path, say). The completion panel has to say so:
        otherwise Total silently exceeds Imported + Skipped + Failed and the
        summary reads "0 failed" for items that never landed (task-19734).
        """
        return self.attempted_items - self.accounted_items

    @property
    def outcome(self) -> str:
        """What actually happened across the whole import.

        Mirrors :attr:`ImportTypeResult.outcome`, so a run and each of its
        types are described in the same vocabulary.

        ``EMPTY`` is reserved for a chatbook that held nothing at all.  A
        chatbook that held items this run never attempted -- media the user
        opted out of, or types this importer cannot write -- is ``EXCLUDED``:
        "there was nothing" and "there was something and we attempted none of
        it" are different facts, and only one of them is about the file.
        """
        attempted = self.attempted_items
        if attempted <= 0:
            if self.left_out_items > 0:
                return IMPORT_OUTCOME_EXCLUDED
            return IMPORT_OUTCOME_EMPTY
        if self.successful_items <= 0:
            if self.failed_items > 0 or self.skipped_items <= 0:
                return IMPORT_OUTCOME_FAILED
            return IMPORT_OUTCOME_SKIPPED
        if self.successful_items >= attempted:
            return IMPORT_OUTCOME_IMPORTED
        return IMPORT_OUTCOME_PARTIAL

    def add_error(self, error: str):
        """Add an error message."""
        self.errors.append(error)

    def add_warning(self, warning: str):
        """Add a warning message."""
        self.warnings.append(warning)

    def to_dict(self) -> dict:
        """Convert status to dictionary."""
        return {
            "total_items": self.total_items,
            "processed_items": self.processed_items,
            "successful_items": self.successful_items,
            "failed_items": self.failed_items,
            "skipped_items": self.skipped_items,
            "excluded_items": self.excluded_items,
            "unsupported_items": self.unsupported_items,
            "outcome": self.outcome,
            "by_type": {
                content_type.value: result.to_dict()
                for content_type, result in self.by_type.items()
            },
            "errors": self.errors,
            "warnings": self.warnings,
        }


class ChatbookImporter:
    """Service for importing chatbooks into the application."""

    @content_call(_content_sources)
    def __init__(self, db_paths: Dict[str, str]):
        """
        Initialize the chatbook importer.

        Args:
            db_paths: Dictionary mapping database names to their paths
        """
        self.db_paths = db_paths
        self.temp_dir = secure_private_directory(
            get_user_data_dir() / "temp" / "imports",
            create=True,
            application_owned=True,
        ).lexical_path
        self.conflict_resolver = ConflictResolver()

    def _create_extract_dir(self, prefix: str) -> Path:
        """Create one collision-resistant owner-only extraction directory."""

        return Path(tempfile.mkdtemp(prefix=prefix, dir=self.temp_dir))

    @staticmethod
    def _validated_archive_parts(member: zipfile.ZipInfo) -> tuple[str, ...]:
        """Return safe relative path components for one archive member."""

        # ``\`` separates on every platform (TASK-46458): PowerShell's
        # Compress-Archive writes it, and ZipInfo reads it as ``/`` only on
        # Windows. ``orig_filename`` is the header name, NUL included.
        # ``filename`` is cut at NUL, and Python 3.12's zipfile takes it from
        # a 0x7075 Unicode Path extra field whose CRC matches the header
        # name. The cut ``filename`` is the name validated here and written;
        # opening a member checks its local header against ``orig_filename``.
        filename = member.filename.replace("\\", "/")
        if not filename or "\x00" in member.orig_filename:
            raise ValueError("Unsafe archive member path.")
        try:
            filename_bytes = filename.encode("utf-8", "strict")
        except UnicodeEncodeError:
            raise ValueError("Unsafe archive member path.") from None
        relative = PurePosixPath(filename)
        parts = relative.parts
        if (
            relative.is_absolute()
            or not parts
            or len(filename_bytes) > _MAX_ARCHIVE_PATH_BYTES
            or len(parts) > _MAX_ARCHIVE_PATH_DEPTH
            or any(
                len(part.encode("utf-8")) > _MAX_ARCHIVE_PATH_COMPONENT_BYTES
                for part in parts
            )
            or any(part in {"", ".", ".."} for part in parts)
            # Any component, not only the first: ``x/D:dir/f`` joined as a
            # drive and left the extraction directory (TASK-46458).
            or any(is_refused_member_component(part) for part in parts)
        ):
            raise ValueError("Unsafe archive member path.")

        archived_mode = member.external_attr >> 16
        archived_type = stat.S_IFMT(archived_mode)
        if archived_type not in {0, stat.S_IFREG, stat.S_IFDIR}:
            raise ValueError("Unsupported archive member type.")
        return parts

    @staticmethod
    def _archive_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
        """Return the members, each ``\\`` in a name read as ``/``.

        In place, as ZipInfo itself does on Windows, so every check, lookup
        and ``is_dir()`` after this sees one name on every platform; opening
        a member compares the stored ``orig_filename``, which is unchanged.
        """
        members = archive.infolist()
        for member in members:
            member.filename = member.filename.replace("\\", "/")
        return members

    def _preflight_archive(
        self, chatbook_source: Path | BinaryIO
    ) -> tuple[ChatbookManifest, dict[str, Any]]:
        """Validate all ZIP bytes and Canvas identities before extraction."""

        try:
            archive_context = (
                nullcontext(chatbook_source)
                if hasattr(chatbook_source, "infolist")
                else zipfile.ZipFile(chatbook_source, "r")
            )
            with archive_context as archive:
                members = self._archive_members(archive)
                if len(members) > _MAX_ARCHIVE_MEMBERS:
                    raise ValueError(_ARCHIVE_LIMIT_ERROR)
                by_name: dict[str, zipfile.ZipInfo] = {}
                normalized_names: set[str] = set()
                ambiguous_names: set[str] = set()
                declared_total = 0
                compressed_total = 0
                for member in members:
                    parts = self._validated_archive_parts(member)
                    canonical = "/".join(parts) + ("/" if member.is_dir() else "")
                    normalized = unicodedata.normalize("NFC", "/".join(parts))
                    ambiguous = normalized.casefold()
                    archived_type = stat.S_IFMT(member.external_attr >> 16)
                    if (
                        member.filename != canonical
                        or member.filename in by_name
                        or normalized in normalized_names
                        or ambiguous in ambiguous_names
                        or member.flag_bits & 0x1
                        or (archived_type == stat.S_IFDIR and not member.is_dir())
                        or (archived_type == stat.S_IFREG and member.is_dir())
                    ):
                        raise ValueError("Unsafe or duplicate archive member path.")
                    by_name[member.filename] = member
                    normalized_names.add(normalized)
                    ambiguous_names.add(ambiguous)
                    declared_total += member.file_size
                    compressed_total += member.compress_size
                    if (
                        member.file_size > _MAX_ARCHIVE_MEMBER_BYTES
                        or declared_total > _MAX_ARCHIVE_TOTAL_BYTES
                        or compressed_total > _MAX_ARCHIVE_TOTAL_COMPRESSED_BYTES
                        or member.file_size
                        > max(member.compress_size, 1) * _MAX_ARCHIVE_COMPRESSION_RATIO
                    ):
                        raise ValueError(_ARCHIVE_LIMIT_ERROR)

                path_kinds = {
                    unicodedata.normalize(
                        "NFC", "/".join(self._validated_archive_parts(member))
                    ).casefold(): member.is_dir()
                    for member in members
                }
                for normalized_path in path_kinds:
                    components = normalized_path.split("/")
                    for depth in range(1, len(components)):
                        parent = "/".join(components[:depth])
                        if parent in path_kinds and not path_kinds[parent]:
                            raise ValueError("Unsafe or duplicate archive member path.")

                manifest_member = by_name.get("manifest.json")
                if manifest_member is None or manifest_member.is_dir():
                    raise ValueError("Invalid chatbook: manifest.json not found")
                manifest_bytes = self._stream_member_bytes(
                    archive, manifest_member, maximum=_MAX_ARCHIVE_MEMBER_BYTES
                )
                try:
                    manifest_data = self._strict_archive_json(manifest_bytes)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    raise ValueError("Invalid chatbook manifest.") from None
                try:
                    manifest = ChatbookManifest.from_dict(manifest_data)
                except CanvasArchiveValidationError:
                    raise
                except (KeyError, TypeError, ValueError):
                    raise ValueError("Invalid chatbook manifest.") from None

                canvas_sources = {}
                if manifest.canvas_archive is not None:
                    canvas_sources = {
                        revision.source_path: revision
                        for document in manifest.canvas_archive.documents
                        for revision in document.revisions
                    }
                    present_canvas = {
                        name
                        for name, member in by_name.items()
                        if name.startswith("canvas/") and not member.is_dir()
                    }
                    if present_canvas != set(canvas_sources):
                        raise CanvasArchiveValidationError("source_entry_set_mismatch")

                actual_total = 0
                for member in members:
                    if member.is_dir():
                        continue
                    expected = canvas_sources.get(member.filename)
                    digest = hashlib.sha256() if expected is not None else None
                    decoder = (
                        codecs.getincrementaldecoder("utf-8")("strict")
                        if expected is not None
                        else None
                    )
                    actual = 0
                    with archive.open(member, "r") as source:
                        while chunk := source.read(_ARCHIVE_COPY_CHUNK_BYTES):
                            actual += len(chunk)
                            actual_total += len(chunk)
                            if (
                                actual > member.file_size
                                or actual > _MAX_ARCHIVE_MEMBER_BYTES
                                or actual_total > _MAX_ARCHIVE_TOTAL_BYTES
                                or actual
                                > max(member.compress_size, 1)
                                * _MAX_ARCHIVE_COMPRESSION_RATIO
                            ):
                                raise ValueError(_ARCHIVE_LIMIT_ERROR)
                            if digest is not None and decoder is not None:
                                digest.update(chunk)
                                try:
                                    decoder.decode(chunk, final=False)
                                except UnicodeDecodeError:
                                    raise CanvasArchiveValidationError(
                                        "invalid_source_utf8"
                                    ) from None
                    if actual != member.file_size:
                        raise ValueError(_ARCHIVE_LIMIT_ERROR)
                    if (
                        expected is not None
                        and digest is not None
                        and decoder is not None
                    ):
                        try:
                            decoder.decode(b"", final=True)
                        except UnicodeDecodeError:
                            raise CanvasArchiveValidationError(
                                "invalid_source_utf8"
                            ) from None
                        if (
                            actual != expected.source_bytes
                            or digest.hexdigest() != expected.content_sha256
                        ):
                            raise CanvasArchiveValidationError(
                                "source_identity_mismatch"
                            )

                self._preflight_canvas_origins(archive, by_name, manifest)
                return manifest, manifest_data
        except (zipfile.BadZipFile, RuntimeError, OSError):
            raise ValueError("Invalid ZIP chatbook archive.") from None

    @staticmethod
    def _strict_archive_json(payload: bytes) -> Any:
        """Decode bounded archive JSON while rejecting duplicate object keys."""

        def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Invalid chatbook JSON.")
                result[key] = value
            return result

        def reject_constant(_value: str) -> None:
            raise ValueError("Invalid chatbook JSON.")

        try:
            return json.loads(
                payload.decode("utf-8", "strict"),
                object_pairs_hook=unique_object,
                parse_constant=reject_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError("Invalid chatbook JSON.") from None

    @staticmethod
    def _stream_member_bytes(
        archive: zipfile.ZipFile,
        member: zipfile.ZipInfo,
        *,
        maximum: int,
    ) -> bytes:
        """Read a bounded metadata member without ``ZipFile.read``."""

        chunks: list[bytes] = []
        total = 0
        with archive.open(member, "r") as source:
            while chunk := source.read(_ARCHIVE_COPY_CHUNK_BYTES):
                total += len(chunk)
                if total > maximum or total > member.file_size:
                    raise ValueError(_ARCHIVE_LIMIT_ERROR)
                chunks.append(chunk)
        if total != member.file_size:
            raise ValueError(_ARCHIVE_LIMIT_ERROR)
        return b"".join(chunks)

    def _preflight_canvas_origins(
        self,
        archive: zipfile.ZipFile,
        by_name: Mapping[str, zipfile.ZipInfo],
        manifest: ChatbookManifest,
    ) -> None:
        """Validate every Canvas origin against its owning archived graph."""

        canvas = manifest.canvas_archive
        if canvas is None:
            return
        owner_ids = {document.conversation_id for document in canvas.documents}
        items = {}
        for item in manifest.content_items:
            if item.type is not ContentType.CONVERSATION or item.id not in owner_ids:
                continue
            if item.id in items:
                raise CanvasArchiveValidationError(
                    "duplicate_conversation_content_item"
                )
            items[item.id] = item
        for conversation_id in sorted(owner_ids):
            item = items.get(conversation_id)
            if item is None or not item.file_path:
                raise CanvasArchiveValidationError("conversation_not_found")
            member = by_name.get(item.file_path)
            if member is None or member.is_dir():
                raise CanvasArchiveValidationError("conversation_not_found")
            payload = self._stream_member_bytes(
                archive, member, maximum=_MAX_V2_TOTAL_CONTENT_CHARS
            )
            try:
                conversation = self._strict_archive_json(payload)
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise CanvasArchiveValidationError("invalid_conversation") from None
            if (
                not isinstance(conversation, dict)
                or conversation.get("id") != conversation_id
            ):
                raise CanvasArchiveValidationError("conversation_owner_mismatch")
            graph = self._validate_v2_conversation_graph(conversation)
            message_ids = {str(message["id"]) for message in graph}
            for document in canvas.documents:
                if document.conversation_id != conversation_id:
                    continue
                for revision in document.revisions:
                    if revision.origin_message_id not in message_ids:
                        raise CanvasArchiveValidationError("origin_message_not_found")

    def _extract_private_archive(
        self,
        chatbook_source: Path | BinaryIO,
        extract_dir: Path,
    ) -> list[str]:
        """Extract regular ZIP members with owner-only permissions.

        Returns the members left unwritten, a device name or a control
        character (``Aux.md`` from an older export); every bundle-path reader
        refuses them by name (TASK-46458).
        """

        archive_context = (
            nullcontext(chatbook_source)
            if hasattr(chatbook_source, "infolist")
            else zipfile.ZipFile(chatbook_source, "r")
        )
        with archive_context as archive:
            members = self._archive_members(archive)
            if len(members) > _MAX_ARCHIVE_MEMBERS:
                raise ValueError(_ARCHIVE_LIMIT_ERROR)
            total_bytes = 0
            validated: list[tuple[zipfile.ZipInfo, Path]] = []
            skipped: list[str] = []
            for member in members:
                parts = self._validated_archive_parts(member)
                target = extract_dir.joinpath(*parts)
                # By name, before any member is written: a part that parses
                # as a drive or root replaces what was joined before it.
                if target.parts != extract_dir.parts + parts:
                    raise ValueError("Unsafe archive member path.")
                total_bytes += member.file_size
                if (
                    member.file_size > _MAX_ARCHIVE_MEMBER_BYTES
                    or total_bytes > _MAX_ARCHIVE_TOTAL_BYTES
                    or member.file_size
                    > max(member.compress_size, 1) * _MAX_ARCHIVE_COMPRESSION_RATIO
                ):
                    raise ValueError(_ARCHIVE_LIMIT_ERROR)
                if any(is_unwritable_member_component(part) for part in parts):
                    skipped.append(member.filename)
                    continue
                validated.append((member, target))

            for member, target in validated:
                if member.is_dir():
                    secure_private_directory(
                        target,
                        create=True,
                        application_owned=True,
                    )
                    continue

                secure_private_directory(
                    target.parent,
                    create=True,
                    application_owned=True,
                )
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
                flags |= getattr(os, "O_NOFOLLOW", 0)
                file_fd = os.open(target, flags, 0o600)
                try:
                    if hasattr(os, "fchmod"):
                        os.fchmod(file_fd, 0o600)
                    with os.fdopen(file_fd, "wb") as destination:
                        file_fd = -1
                        with archive.open(member, "r") as source:
                            written = 0
                            while chunk := source.read(_ARCHIVE_COPY_CHUNK_BYTES):
                                written += len(chunk)
                                if (
                                    written > member.file_size
                                    or written > _MAX_ARCHIVE_MEMBER_BYTES
                                ):
                                    raise ValueError(_ARCHIVE_LIMIT_ERROR)
                                destination.write(chunk)
                            if written != member.file_size:
                                raise ValueError(_ARCHIVE_LIMIT_ERROR)
                        destination.flush()
                        os.fsync(destination.fileno())
                finally:
                    if file_fd >= 0:
                        os.close(file_fd)
            return skipped

    @content_call(_content_sources)
    def preview_chatbook(
        self, chatbook_path: Path, warnings: Optional[List[str]] = None
    ) -> Tuple[Optional[ChatbookManifest], Optional[str]]:
        """
        Preview a chatbook without importing it.

        Args:
            chatbook_path: Path to the chatbook file
            warnings: Receives the warnings an import would report before
                reading any item: today, the files extraction leaves out.

        Returns:
            Tuple of (manifest, error_message)
        """
        extract_dir: Optional[Path] = None
        try:
            try:
                chatbook_path = validate_path_simple(
                    chatbook_path, probe_existing=False
                )
            except ValueError:
                return None, _ARCHIVE_SOURCE_PATH_ERROR
            if chatbook_path.suffix != ".zip":
                return (
                    None,
                    "Unsupported chatbook format. Only ZIP files are supported.",
                )
            with chatbook_path.open("rb") as archive_source:
                if (
                    os.fstat(archive_source.fileno()).st_size
                    > _MAX_ARCHIVE_CONTAINER_BYTES
                ):
                    raise ValueError(_ARCHIVE_LIMIT_ERROR)
                with zipfile.ZipFile(archive_source, "r") as archive:
                    self._preflight_archive(archive)
                    extract_dir = self._create_extract_dir("preview_")
                    skipped = self._extract_private_archive(archive, extract_dir)
            if skipped and warnings is not None:
                warnings.append(skipped_members_warning(skipped))
            with (extract_dir / "manifest.json").open("r", encoding="utf-8") as handle:
                manifest_data = json.load(handle)
            return ChatbookManifest.from_dict(manifest_data), None

        except Exception as e:
            error_text = _bounded_error_text(e)
            logger.error(f"Error previewing chatbook: {error_text}")
            return None, f"Error previewing chatbook: {error_text}"
        finally:
            if extract_dir is not None:
                shutil.rmtree(extract_dir, ignore_errors=True)

    # --- Pre-import conflict scan (task-19861) ----------------------------
    #
    # The wizard's conflict-resolution step used to ship an unconditional
    # "✅ No conflicts detected - all content is new" with no check behind it.
    # This scan is what that claim is now earned with: it answers, from the
    # destination databases, "would any of this chatbook's items collide with
    # something that is already there?" -- using the same lookup keys the
    # import path itself uses when it decides to skip, rename, replace or
    # merge. Every answer the step shows is one of these findings (or the
    # absence of them, after the scan actually ran).

    @staticmethod
    def _import_prefix_variants(name: str) -> Tuple[str, str]:
        """The two names an item can be imported under, by the rename option.

        ``prefix_imported`` is chosen on the options step, which runs AFTER the
        conflict step, so the scan cannot know which name will be used. Both
        are therefore checked and a match on either is a potential conflict --
        the honest answer to "could this collide?".
        """
        return name, f"[Imported] {name}"

    def _scan_conflict_keys(
        self, archive: zipfile.ZipFile, manifest: ChatbookManifest
    ) -> Dict[ContentType, List[Tuple[str, str]]]:
        """Read every item's collision key out of the validated archive.

        Returns, per content type this scan covers, a list of
        ``(display_title, lookup_key)`` pairs. For name-keyed types the lookup
        key is the item's import name; for media it is the URL, which is what
        the import path itself conflicts on (a media item's title is never
        consulted).

        The keys are read from the same files the importer reads at import
        time -- the conversation file's ``name`` field, the note's manifest
        title, the parsed character card's name, the media metadata's ``url``
        -- so the scan cannot quietly disagree with the import about what a
        conflict is. A member that is missing or unreadable simply produces
        no key for that item: the scan declines to guess rather than
        fabricating one.
        """
        by_name = {
            member.filename: member
            for member in self._archive_members(archive)
            if not member.is_dir()
        }
        keys: Dict[ContentType, List[Tuple[str, str]]] = {
            ContentType.CONVERSATION: [],
            ContentType.NOTE: [],
            ContentType.CHARACTER: [],
            ContentType.MEDIA: [],
        }

        def _read_member_json(name: str) -> Optional[Any]:
            member = by_name.get(name)
            if member is None:
                return None
            try:
                payload = self._stream_member_bytes(
                    archive, member, maximum=_MAX_ARCHIVE_MEMBER_BYTES
                )
                return json.loads(payload.decode("utf-8"))
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
                return None

        for item in manifest.content_items:
            if item.type == ContentType.CONVERSATION:
                file_name = item.file_path
                if file_name:
                    for part in Path(file_name).parts:
                        validate_filename(part)
                else:
                    fallback = f"conversation_{item.id}.json"
                    validate_filename(fallback)
                    file_name = f"content/conversations/{fallback}"
                data = _read_member_json(file_name)
                if isinstance(data, dict) and isinstance(data.get("name"), str):
                    keys[ContentType.CONVERSATION].append(
                        (data["name"], data["name"])
                    )
            elif item.type == ContentType.NOTE:
                # The import path conflicts notes on the manifest title.
                keys[ContentType.NOTE].append((item.title, item.title))
            elif item.type == ContentType.CHARACTER:
                fallback = f"character_{item.id}.json"
                validate_filename(fallback)
                data = _read_member_json(
                    f"content/characters/{fallback}"
                )
                if isinstance(data, dict):
                    try:
                        parsed_card, _format = detect_and_parse_character_card(data)
                    except Exception:
                        parsed_card = None
                    if parsed_card:
                        char_data = parsed_card.get("data", parsed_card)
                        name = char_data.get("name")
                        if isinstance(name, str) and name:
                            keys[ContentType.CHARACTER].append((name, name))
            elif item.type == ContentType.MEDIA:
                fallback = f"media_{item.id}.json"
                validate_filename(fallback)
                data = _read_member_json(
                    f"content/media/metadata/{fallback}"
                )
                if isinstance(data, dict) and isinstance(data.get("url"), str):
                    url = data["url"]
                    if url:
                        keys[ContentType.MEDIA].append((item.title, url))
        return keys

    @content_call(_content_sources)
    def scan_conflicts(
        self, chatbook_path: Path
    ) -> Tuple[Optional[List["ImportConflict"]], Optional[str]]:
        """Report items in this chatbook that already exist at the destination.

        A pre-import read-only check that mirrors the import path's own
        conflict decisions: conversations, notes and characters conflict when
        the destination already holds an item with the same name (either the
        plain name or the ``[Imported] ``-prefixed one, since the rename
        option is chosen after this scan runs), and media conflicts when the
        destination already holds the same URL. Only those four types are
        covered, because they are the only ones the conflict-resolution
        strategy applies to; prompts do not go through the strategy at all.

        Args:
            chatbook_path: The chatbook archive to scan.

        Returns:
            ``(findings, None)`` with one :class:`ImportConflict` per
            chatbook item whose key already exists at the destination, or
            ``(None, error)`` when the archive could not be read. An empty
            list means the check ran and found nothing -- the only state in
            which a caller may tell the user "no conflicts detected".
        """
        try:
            try:
                chatbook_path = validate_path_simple(
                    chatbook_path, probe_existing=False
                )
            except ValueError:
                return None, _ARCHIVE_SOURCE_PATH_ERROR
            if chatbook_path.suffix != ".zip":
                return None, "Unsupported chatbook format. Only ZIP files are supported."
            with chatbook_path.open("rb") as archive_source:
                if (
                    os.fstat(archive_source.fileno()).st_size
                    > _MAX_ARCHIVE_CONTAINER_BYTES
                ):
                    return None, _ARCHIVE_LIMIT_ERROR
                with zipfile.ZipFile(archive_source, "r") as archive:
                    manifest, _manifest_data = self._preflight_archive(archive)
                    keys = self._scan_conflict_keys(archive, manifest)
        except Exception as e:
            error_text = _bounded_error_text(e)
            logger.error(f"Error scanning chatbook for conflicts: {error_text}")
            return None, f"Error scanning chatbook for conflicts: {error_text}"

        findings: List[ImportConflict] = []
        chacha_path = self.db_paths.get("ChaChaNotes")
        if chacha_path and any(keys[content_type] for content_type in (
            ContentType.CONVERSATION,
            ContentType.NOTE,
            ContentType.CHARACTER,
        )):
            db = own_database(CharactersRAGDB(
                chacha_path,
                "chatbook_importer",
                console_library_migration_seed=load_console_library_migration_seed(),
            ))
            try:
                for title, key in keys[ContentType.CONVERSATION]:
                    for variant in self._import_prefix_variants(key):
                        if db.get_conversation_by_name(
                            variant, archive_scope="all"
                        ):
                            findings.append(
                                ImportConflict(
                                    ContentType.CONVERSATION, title, variant
                                )
                            )
                            break
                for title, key in keys[ContentType.NOTE]:
                    for variant in self._import_prefix_variants(key):
                        if db.get_note_by_title(variant):
                            findings.append(ImportConflict(ContentType.NOTE, title, variant))
                            break
                for title, key in keys[ContentType.CHARACTER]:
                    for variant in self._import_prefix_variants(key):
                        if db.get_character_card_by_name(variant):
                            findings.append(
                                ImportConflict(ContentType.CHARACTER, title, variant)
                            )
                            break
            finally:
                db.close_connection()

        media_path = self.db_paths.get("Media")
        if media_path and keys[ContentType.MEDIA]:
            db = own_database(MediaDatabase(media_path, "chatbook_importer"))
            try:
                for title, url in keys[ContentType.MEDIA]:
                    if db.get_media_by_url(url):
                        findings.append(ImportConflict(ContentType.MEDIA, title, url))
            finally:
                db.close_connection()

        return findings, None

    @content_call(_content_sources)
    def import_chatbook(
        self,
        chatbook_path: Path,
        content_selections: Optional[Dict[ContentType, List[str]]] = None,
        conflict_resolution: ConflictResolution = ConflictResolution.ASK,
        prefix_imported: bool = False,
        import_media: bool = True,
        import_status: Optional[ImportStatus] = None,
    ) -> Tuple[bool, str]:
        """
        Import a chatbook into the application.

        There is deliberately no ``import_embeddings`` parameter: this
        importer cannot write embeddings (it reports ``ContentType.EMBEDDING``
        items as unsupported), and chatbooks contain no embedding data even in
        principle -- the exporter never writes any (task-19868). An option
        that nothing can honour is a claim, not a feature.

        Args:
            chatbook_path: Path to the chatbook file
            content_selections: Optional dict of content types to specific IDs to import
            conflict_resolution: How to handle conflicts
            prefix_imported: Whether to prefix imported content titles
            import_media: Whether to import media files
            import_status: Optional status object populated with item-level results

        Returns:
            Tuple of (success, message)
        """
        status = import_status if import_status else ImportStatus()
        extract_dir: Optional[Path] = None

        try:
            try:
                chatbook_path = validate_path_simple(
                    chatbook_path, probe_existing=False
                )
            except ValueError:
                status.add_error(_ARCHIVE_SOURCE_PATH_ERROR)
                return False, _ARCHIVE_SOURCE_PATH_ERROR

            logger.info(
                f"ChatbookImporter.import_chatbook: Starting import of {chatbook_path}"
            )
            logger.info(
                f"ChatbookImporter.import_chatbook: Options - conflict_resolution={conflict_resolution}, prefix_imported={prefix_imported}, import_media={import_media}"
            )
            logger.info(f"Importing chatbook from {chatbook_path}")

            # 'merge' has no implementation for any content type; it must
            # be refused up front, before any item is written, rather than
            # silently falling through to create (or being rewritten to
            # rename, as the resolver used to do) -- TASK-38594.
            if conflict_resolution == ConflictResolution.MERGE:
                error_msg = (
                    "Conflict resolution strategy 'merge' is not supported by "
                    "this importer; re-import with skip, rename or replace."
                )
                status.add_error(error_msg)
                logger.error(
                    "ChatbookImporter.import_chatbook: {}", error_msg
                )
                return False, error_msg

            if chatbook_path.suffix != ".zip":
                error_msg = "Unsupported chatbook format. Only ZIP files are supported."
                status.add_error(error_msg)
                return False, error_msg
            with chatbook_path.open("rb") as archive_source:
                if (
                    os.fstat(archive_source.fileno()).st_size
                    > _MAX_ARCHIVE_CONTAINER_BYTES
                ):
                    raise ValueError(_ARCHIVE_LIMIT_ERROR)
                with zipfile.ZipFile(archive_source, "r") as archive:
                    manifest, manifest_data = self._preflight_archive(archive)
                    extract_dir = self._create_extract_dir("import_")
                    skipped = self._extract_private_archive(archive, extract_dir)
            if skipped:
                status.add_warning(skipped_members_warning(skipped))

            # Load manifest
            manifest_path = extract_dir / "manifest.json"
            logger.info(
                f"ChatbookImporter.import_chatbook: Looking for manifest at {manifest_path}"
            )
            if not manifest_path.exists():
                logger.error(
                    "ChatbookImporter.import_chatbook: manifest.json not found"
                )
                error_msg = "Invalid chatbook: manifest.json not found"
                status.add_error(error_msg)
                return False, error_msg

            logger.info(
                f"ChatbookImporter.import_chatbook: Loaded manifest with {len(manifest_data.get('content', {}))} content types"
            )

            logger.info(
                f"ChatbookImporter.import_chatbook: Manifest - version {manifest.version}, {manifest.total_conversations} conversations, {manifest.total_notes} notes, {manifest.total_characters} characters, {manifest.total_media_items} media"
            )

            # Check version compatibility
            if manifest.version not in {
                ChatbookVersion.V1,
                ChatbookVersion.V2,
                ChatbookVersion.V3,
                ChatbookVersion.V4,
            }:
                status.add_warning(
                    f"Chatbook version {manifest.version.value} may not be fully compatible"
                )

            # Set up content selections
            if content_selections is None:
                # Import everything by default
                content_selections = {}
                for item in manifest.content_items:
                    if item.type not in content_selections:
                        content_selections[item.type] = []
                    content_selections[item.type].append(item.id)

            # Record what each content type was asked to do BEFORE any of it
            # runs, so a type that dies before recording a single item still
            # reads as "attempted and produced nothing" rather than as absent
            # (task-19734). Media only counts as attempted when it is actually
            # going to be imported, and a content type this importer cannot
            # write is never counted as attempted -- otherwise the totals
            # carry a permanent unexplained shortfall.
            for planned_type in _IMPORTABLE_CONTENT_TYPES:
                if planned_type not in content_selections:
                    continue
                if planned_type is ContentType.MEDIA and not import_media:
                    status.exclude(
                        ContentType.MEDIA, len(content_selections[ContentType.MEDIA])
                    )
                    continue
                status.plan(planned_type, len(content_selections[planned_type]))

            for unsupported_type, unsupported_ids in content_selections.items():
                if unsupported_type in _IMPORTABLE_CONTENT_TYPES or not unsupported_ids:
                    continue
                status.mark_unsupported(unsupported_type, len(unsupported_ids))
                status.add_warning(
                    f"{len(unsupported_ids)} {unsupported_type.value} item(s) in this "
                    "chatbook are not supported by the importer and were not imported"
                )

            # Total items to import: what the run will actually attempt.
            status.total_items = status.planned_items

            idempotent_canvas_conversations: frozenset[str] = frozenset()
            if (
                manifest.canvas_archive is not None
                and ContentType.CONVERSATION in content_selections
            ):
                idempotent_canvas_conversations = (
                    self._preflight_canvas_target_conflicts(
                        extract_dir,
                        manifest,
                        content_selections[ContentType.CONVERSATION],
                    )
                )

            character_id_map: dict[str, int] = {}
            # Import each content type
            if ContentType.CHARACTER in content_selections:
                # Import characters first as they may be dependencies
                character_id_map = self._import_characters(
                    extract_dir,
                    manifest,
                    content_selections[ContentType.CHARACTER],
                    conflict_resolution,
                    prefix_imported,
                    status,
                )

            if ContentType.CONVERSATION in content_selections:
                self._import_conversations(
                    extract_dir,
                    manifest,
                    content_selections[ContentType.CONVERSATION],
                    conflict_resolution,
                    prefix_imported,
                    status,
                    character_id_map=character_id_map,
                    idempotent_canvas_conversations=idempotent_canvas_conversations,
                )

            if ContentType.NOTE in content_selections:
                self._import_notes(
                    extract_dir,
                    manifest,
                    content_selections[ContentType.NOTE],
                    conflict_resolution,
                    prefix_imported,
                    status,
                )

            if ContentType.PROMPT in content_selections:
                self._import_prompts(
                    extract_dir,
                    manifest,
                    content_selections[ContentType.PROMPT],
                    conflict_resolution,
                    prefix_imported,
                    status,
                )

            if import_media and ContentType.MEDIA in content_selections:
                self._import_media(
                    extract_dir,
                    manifest,
                    content_selections[ContentType.MEDIA],
                    conflict_resolution,
                    status,
                )

            if ContentType.KEPT_BRIEFING in content_selections:
                self._import_kept_briefings(
                    extract_dir,
                    manifest,
                    content_selections[ContentType.KEPT_BRIEFING],
                    status,
                )

            # The run succeeded unless nothing landed and something went wrong
            # (task-19734). A skip is not a success: an all-skipped re-import
            # returns True here because it is not an *error*, but its message
            # says in words that nothing was imported, and callers that need
            # to branch on what happened read ``status.outcome`` rather than
            # inferring an import from this boolean.
            outcome = status.outcome
            success = outcome != IMPORT_OUTCOME_FAILED

            # Items this importer cannot write are named in every message, not
            # only logged into ``warnings`` -- otherwise a chatbook of 8 items
            # of which 2 are importable reports "Successfully imported 2/2"
            # and the other 6 vanish without a word (task-19734).
            unsupported_note = (
                f"{status.unsupported_items} {UNSUPPORTED_BY_IMPORTER_NOUN}"
                if status.unsupported_items > 0
                else ""
            )

            if outcome == IMPORT_OUTCOME_EMPTY:
                message = "No items to import"
            elif outcome == IMPORT_OUTCOME_EXCLUDED:
                # Not "no items": the chatbook had items and this run
                # attempted none of them.
                message = (
                    "No items were imported: none of the "
                    f"{status.left_out_items} item(s) in this chatbook were "
                    f"attempted ({status.left_out_detail()})"
                )
            elif outcome in (IMPORT_OUTCOME_IMPORTED, IMPORT_OUTCOME_PARTIAL):
                details = []
                if status.skipped_items > 0:
                    details.append(f"{status.skipped_items} skipped")
                if status.failed_items > 0:
                    details.append(f"{status.failed_items} failed")
                if unsupported_note:
                    details.append(unsupported_note)

                message = f"Successfully imported {status.successful_items}/{status.total_items} items"
                if details:
                    message += f" ({', '.join(details)})"
            elif outcome == IMPORT_OUTCOME_SKIPPED:
                message = (
                    "No items were imported: "
                    f"{status.skipped_items}/{status.total_items} items were already "
                    "present and were skipped"
                )
                if unsupported_note:
                    message += f" ({unsupported_note})"
            else:
                message = "Failed to import any items from chatbook"
                if unsupported_note:
                    message += f" ({unsupported_note})"

            if success:
                logger.info(message)
            else:
                logger.error(message)

            return success, message

        except Exception as e:
            error_text = _bounded_error_text(e)
            error_msg = f"Fatal error: {error_text}"
            logger.error(f"Error importing chatbook: {error_text}")
            status.add_error(error_msg)
            return False, error_msg
        finally:
            if extract_dir is not None:
                shutil.rmtree(extract_dir, ignore_errors=True)

    @content_call(_content_sources)
    def _import_conversations(
        self,
        extract_dir: Path,
        manifest: ChatbookManifest,
        conversation_ids: List[str],
        conflict_resolution: ConflictResolution,
        prefix_imported: bool,
        status: ImportStatus,
        *,
        character_id_map: dict[str, int] | None = None,
        idempotent_canvas_conversations: frozenset[str] = frozenset(),
    ) -> None:
        """Import conversations."""
        logger.info(
            f"ChatbookImporter._import_conversations: Starting import of {len(conversation_ids)} conversations"
        )
        db_path = self.db_paths.get("ChaChaNotes")
        if not db_path:
            logger.error(
                "ChatbookImporter._import_conversations: ChaChaNotes database path not configured"
            )
            status.add_error("ChaChaNotes database path not configured")
            return

        db = CharactersRAGDB(
            db_path,
            "chatbook_importer",
            console_library_migration_seed=load_console_library_migration_seed(),
        )
        try:
            self._import_conversations_with_database(
                extract_dir,
                manifest,
                conversation_ids,
                conflict_resolution,
                prefix_imported,
                status,
                idempotent_canvas_conversations=idempotent_canvas_conversations,
                character_id_map=character_id_map or {},
                db=db,
            )
        finally:
            db.close_connection()

    def _import_conversations_with_database(
        self,
        extract_dir: Path,
        manifest: ChatbookManifest,
        conversation_ids: list[str],
        conflict_resolution: ConflictResolution,
        prefix_imported: bool,
        status: ImportStatus,
        *,
        idempotent_canvas_conversations: frozenset[str],
        db: CharactersRAGDB,
        character_id_map: dict[str, int],
    ) -> None:
        """Import conversations through one caller-owned database handle."""

        conversation_service = None
        conv_dir = extract_dir / "content" / "conversations"
        logger.info(
            f"ChatbookImporter._import_conversations: Looking for conversations in {conv_dir}"
        )

        # One flush of the legacy RAG-context store per import, in a
        # finally so records staged before a mid-import failure still
        # land in the store -- the per-message writer they replace also
        # left every record persisted before an error persisted.
        try:
            for conv_id in conversation_ids:
                status.record_processed(ContentType.CONVERSATION)
                logger.debug(
                    f"ChatbookImporter._import_conversations: Processing conversation {conv_id} ({status.processed_items}/{len(conversation_ids)})"
                )

                try:
                    if conv_id in idempotent_canvas_conversations:
                        with db.transaction(immediate=True):
                            confirmed = self._preflight_canvas_target_conflicts(
                                extract_dir,
                                manifest,
                                [conv_id],
                                target_db=db,
                            )
                        if conv_id not in confirmed:
                            raise CanvasArchiveValidationError("same_identity_conflict")
                        status.record_skipped(ContentType.CONVERSATION)
                        continue
                    if conversation_service is None:
                        conversation_service, _, _ = (
                            build_local_citation_conversation_service(
                                db,
                                sidecar_path=get_user_data_dir()
                                / "tldw_chatbook_chat_rag_context.json",
                            )
                        )
                    # Find conversation file
                    conv_file = self._conversation_file_path(
                        extract_dir, conv_dir, manifest, conv_id
                    )
                    # ``is_file()``, not ``exists()``: a Windows device name
                    # the manifest path may give (``CONIN$``) exists inside
                    # the bundle, and reading it waits on the console.
                    if not conv_file.is_file():
                        logger.warning(
                            f"ChatbookImporter._import_conversations: Conversation file not found: {conv_file.name}"
                        )
                        status.add_warning(
                            "Conversation file not found: "
                            f"{bounded_item_id(conv_file.name)}"
                        )
                        status.record_failure(ContentType.CONVERSATION)
                        continue

                    from tldw_chatbook.Chat.reasoning_prefill_persistence import (
                        load_prefill_exchange_document,
                        validate_persisted_prefill_exchange,
                    )

                    with open(conv_file, "r", encoding="utf-8") as f:
                        conv_data = load_prefill_exchange_document(f.read())
                    validate_persisted_prefill_exchange(conv_data.get("metadata"))

                    graph_messages = None
                    if manifest.version in {
                        ChatbookVersion.V2,
                        ChatbookVersion.V3,
                        ChatbookVersion.V4,
                    }:
                        if (
                            not isinstance(conv_data, dict)
                            or type(conv_id) is not str
                            or not conv_id.strip()
                            or type(conv_data.get("id")) is not str
                            or not conv_data["id"].strip()
                            or conv_data["id"] != conv_id
                        ):
                            raise ValueError("Invalid V2 conversation identity.")
                        graph_messages = self._validate_v2_conversation_graph(conv_data)
                        thinking_policy, policy_warning = preflight_thinking_history_policy(
                            conv_data.get("thinking_history_policy")
                        )
                        if policy_warning is not None:
                            status.add_warning(policy_warning)
                    else:
                        thinking_policy = "auto"

                    # Check for existing conversation with same name
                    conv_name = conv_data["name"]
                    if prefix_imported:
                        conv_name = f"[Imported] {conv_name}"

                    # Check for existing conversations with same name
                    existing_conversations = db.get_conversation_by_name(
                        conv_name, archive_scope="all"
                    )
                    logger.debug(
                        f"ChatbookImporter._import_conversations: Found {len(existing_conversations) if existing_conversations else 0} existing conversations with name '{conv_name}'"
                    )

                    if existing_conversations:
                        # Handle conflict - use the first (most recent) conversation
                        existing = existing_conversations[0]
                        resolution = self.conflict_resolver.resolve_conversation_conflict(
                            existing, conv_data, conflict_resolution
                        )

                        if resolution == ConflictResolution.SKIP:
                            logger.debug(
                                "ChatbookImporter._import_conversations: Skipping conversation due to conflict resolution"
                            )
                            status.record_skipped(ContentType.CONVERSATION)
                            continue
                        elif resolution == ConflictResolution.RENAME:
                            old_name = conv_name
                            conv_name = self._generate_unique_name(conv_name, db)
                            logger.debug(
                                f"ChatbookImporter._import_conversations: Renamed conversation from '{old_name}' to '{conv_name}'"
                            )
                        elif resolution == ConflictResolution.REPLACE:
                            # Replace = retire the conflicting conversation and
                            # let the import below create its own. Soft delete
                            # keeps the old conversation recoverable in the
                            # trash (this DB layer has no hard deletes) while
                            # guaranteeing exactly one ACTIVE conversation
                            # holds the title afterwards (TASK-38594; the old
                            # fall-through created a duplicate-titled one).
                            db.soft_delete_conversation(
                                str(existing["id"]),
                                int(existing["version"]),
                            )
                            logger.debug(
                                "ChatbookImporter._import_conversations: "
                                f"Soft-deleted conversation {existing['id']} for replacement"
                            )

                    # Create conversation
                    source_character = conv_data.get("character_id")
                    character_id = (
                        character_id_map.get(str(source_character))
                        if source_character is not None
                        else None
                    )
                    if source_character is not None and character_id is None:
                        status.add_warning(
                            f"Conversation {bounded_item_id(conv_id)} imported "
                            "without its character "
                            "because the associated card was not imported."
                        )
                    conv_dict = {
                        "id": str(uuid.uuid4()),
                        "title": conv_name,
                        "created_at": conv_data.get(
                            "created_at", utc_now_iso()
                        ),
                        "updated_at": conv_data.get(
                            "updated_at", utc_now_iso()
                        ),
                        "character_id": character_id,
                        "assistant_authority_id": None,
                        "root_id": f"imported_{conv_data.get('id', 'unknown')}",
                        "thinking_history_policy": thinking_policy,
                        "metadata": conv_data.get("metadata"),
                    }
                    # Stage all filesystem work FIRST (attachment byte loads),
                    # so the transaction below holds the write lock only for
                    # pure DB writes — no disk I/O inside the transaction.
                    staged_messages = []
                    source_messages = (
                        graph_messages
                        if graph_messages is not None
                        else conv_data.get("messages", [])
                    )
                    for msg in source_messages:
                        image_kwargs, attachment_rows = self._load_message_attachments(
                            extract_dir, msg, status
                        )
                        staged_messages.append((msg, image_kwargs, attachment_rows))

                    # One outer transaction per conversation — per conversation,
                    # not per chatbook, to preserve error-isolation semantics
                    # (one bad conversation fails alone; others still import).
                    # TransactionContextManager is depth-tracked/reentrant, so
                    # add_conversation/add_message/set_message_attachments'
                    # own `with self.transaction():` calls become nested and
                    # only this outer block commits, once, per conversation
                    # (task-250 / performance audit finding A5). A failure
                    # partway through the message loop rolls back the whole
                    # conversation (an isolation improvement — the except below
                    # already counted that case as failed). Success accounting
                    # happens AFTER the block so a failed COMMIT can never be
                    # double-counted as both success and failure. Citation
                    # context (a JSON side-store, not this DB) also persists
                    # after commit, so it neither extends the transaction nor
                    # records context for rows that get rolled back.
                    imported_message_context: list[tuple[str, str, dict]] = []
                    new_conv_id = str(conv_dict["id"])
                    message_id_map: dict[str, str] = {}
                    if graph_messages is not None:
                        message_id_map = {
                            str(msg["id"]): str(
                                uuid.uuid5(
                                    uuid.NAMESPACE_URL,
                                    f"chatbook:{new_conv_id}:{msg['id']}",
                                )
                            )
                            for msg in graph_messages
                        }
                    canvas_batch = self._load_canvas_import_batch(
                        extract_dir=extract_dir,
                        manifest=manifest,
                        source_conversation_id=conv_id,
                        target_conversation_id=new_conv_id,
                        message_id_map=message_id_map,
                    )
                    with db.transaction(immediate=True) as connection:
                        new_conv_id = db.add_conversation(conv_dict)
                        logger.debug(
                            f"ChatbookImporter._import_conversations: Created conversation with ID {new_conv_id}"
                        )

                        if new_conv_id:
                            logger.debug(
                                f"ChatbookImporter._import_conversations: Importing {len(staged_messages)} messages"
                            )
                            for ordinal, (
                                msg,
                                image_kwargs,
                                attachment_rows,
                            ) in enumerate(staged_messages, start=1):
                                msg_dict = {
                                    "conversation_id": new_conv_id,
                                    "sender": msg["role"],
                                    "content": msg["content"],
                                    "timestamp": msg.get(
                                        "timestamp", utc_now_iso()
                                    ),
                                }
                                if graph_messages is not None:
                                    old_id = str(msg["id"])
                                    parent_id = msg.get("parent_id")
                                    msg_dict.update(
                                        {
                                            "id": message_id_map[old_id],
                                            "parent_message_id": message_id_map.get(
                                                str(parent_id)
                                                if parent_id is not None
                                                else ""
                                            ),
                                            "role": msg["role"],
                                        }
                                    )
                                    continuation = self._imported_continuation_json(
                                        msg,
                                        ordinal=ordinal,
                                        status=status,
                                    )
                                    if continuation is not None:
                                        msg_dict["provider_continuation_json"] = (
                                            continuation
                                        )
                                    thinking_json = msg.get("_thinking_canonical_json")
                                    if thinking_json is not None:
                                        msg_dict["thinking_blocks_json"] = thinking_json
                                    continuation_checkpoint = (
                                        parse_provider_continuation_json(continuation)
                                        if continuation is not None
                                        else None
                                    )
                                    raw_state = msg.get("assistant_generation_state")
                                    try:
                                        generation_state = (
                                            normalize_assistant_generation_state(
                                                role=msg["role"],
                                                raw_state=raw_state,
                                                has_valid_active_continuation=(
                                                    continuation_checkpoint is not None
                                                    and continuation_checkpoint.state
                                                    == "active"
                                                ),
                                            )
                                        )
                                    except ValueError:
                                        raise ValueError(
                                            "Invalid V2 conversation graph."
                                        ) from None
                                    if (
                                        generation_state
                                        is AssistantGenerationState.CONTINUATION_ACTIVE
                                        and (
                                            continuation_checkpoint is None
                                            or continuation_checkpoint.state != "active"
                                        )
                                    ):
                                        raise ValueError("Invalid V2 conversation graph.")
                                    msg_dict["assistant_generation_state"] = (
                                        generation_state.value
                                        if generation_state is not None
                                        else None
                                    )
                                elif msg.get("_private") is not None:
                                    status.add_warning(
                                        "Exact tool continuation was discarded for "
                                        f"message {ordinal}."
                                    )
                                msg_dict.update(image_kwargs)
                                if attachment_rows:
                                    new_message_id = db.add_message_with_semantic_sidecars(
                                        msg_dict,
                                        attachments=attachment_rows,
                                    )
                                else:
                                    new_message_id = db.add_message(msg_dict)
                                if new_message_id:
                                    if graph_messages is not None:
                                        variant_of = msg.get("variant_of")
                                        connection.execute(
                                            # task-19566 F9: graph fields ride a
                                            # versioned write (version bump,
                                            # last_modified, client_id) so the
                                            # imported rows stay consistent with
                                            # the sync log instead of silently
                                            # desynchronising from it.
                                            "UPDATE messages SET variant_of = ?, "
                                            "variant_number = ?, is_selected_variant = ?, "
                                            "total_variants = ?, deleted = ?, "
                                            "version = version + 1, "
                                            "last_modified = ?, client_id = ? "
                                            "WHERE id = ?",
                                            (
                                                message_id_map.get(
                                                    str(variant_of)
                                                    if variant_of is not None
                                                    else ""
                                                ),
                                                msg["variant_number"],
                                                int(msg["is_selected_variant"]),
                                                msg["total_variants"],
                                                int(msg["deleted"]),
                                                utc_now_iso(),
                                                db.client_id,
                                                new_message_id,
                                            ),
                                        )
                                    imported_message_context.append(
                                        (str(new_conv_id), str(new_message_id), msg)
                                    )
                            if graph_messages is not None:
                                active_leaf = conv_data.get("active_leaf_message_id")
                                connection.execute(
                                    # task-19566 F9: same versioned-write contract
                                    # as the message graph patch above.
                                    "UPDATE conversations SET active_leaf_message_id = ?, "
                                    "version = version + 1, "
                                    "last_modified = ?, client_id = ? "
                                    "WHERE id = ?",
                                    (
                                        message_id_map.get(active_leaf),
                                        utc_now_iso(),
                                        db.client_id,
                                        new_conv_id,
                                    ),
                                )
                            if canvas_batch is not None:
                                CanvasRepository.import_batch_in_transaction(
                                    connection, canvas_batch
                                )

                    if new_conv_id:
                        for (
                            context_conv_id,
                            context_message_id,
                            msg,
                        ) in imported_message_context:
                            # Stage only: the whole legacy RAG-context store is
                            # serialized+written once per import (the finally
                            # below), not once per cited message. The canonical
                            # migration path ignores `stage` and is unchanged.
                            self._persist_imported_message_citation_context(
                                conversation_service,
                                context_conv_id,
                                context_message_id,
                                msg,
                                stage=True,
                            )
                        # TASK-34000.19: the conversation JSON's ``keywords``
                        # is the record; the manifest item's ``tags`` is the
                        # fallback. Linked after the commit above, so a
                        # refused keyword can never roll the conversation back.
                        conversation_keywords = conv_data.get("keywords")
                        if (
                            not isinstance(conversation_keywords, list)
                            or not conversation_keywords
                        ):
                            conv_item = next(
                                (
                                    item
                                    for item in manifest.content_items
                                    if item.id == conv_id
                                    and item.type == ContentType.CONVERSATION
                                ),
                                None,
                            )
                            conversation_keywords = (
                                list(conv_item.tags or []) if conv_item else []
                            )
                        self._restore_chachanotes_keywords(
                            db,
                            db.link_conversation_to_keyword,
                            str(new_conv_id),
                            conversation_keywords,
                            content_type=ContentType.CONVERSATION,
                            status=status,
                        )
                        status.record_success(ContentType.CONVERSATION)
                        logger.debug(
                            f"ChatbookImporter._import_conversations: Successfully imported conversation: {conv_name}"
                        )
                    else:
                        status.record_failure(ContentType.CONVERSATION)
                        status.add_error(f"Failed to create conversation: {conv_name}")
                        logger.error(
                            f"ChatbookImporter._import_conversations: Failed to create conversation: {conv_name}"
                        )

                except Exception as e:
                    status.record_failure(ContentType.CONVERSATION)
                    status.add_error(
                        f"Error importing conversation {bounded_item_id(conv_id)}: "
                        f"{_bounded_error_text(e)}"
                    )
                    logger.opt(exception=True).error(
                        "ChatbookImporter._import_conversations: Error importing conversation {}",
                        conv_id,
                    )
        finally:
            if conversation_service is not None:
                conversation_service.flush_rag_context_store()

    def _preflight_canvas_target_conflicts(
        self,
        extract_dir: Path,
        manifest: ChatbookManifest,
        conversation_ids: list[str],
        *,
        target_db: CharactersRAGDB | None = None,
    ) -> frozenset[str]:
        """Refuse conflicting same-owner graphs before any archive mutation."""

        db_path = self.db_paths.get("ChaChaNotes")
        if not db_path or manifest.canvas_archive is None:
            return frozenset()
        owns_db = target_db is None
        db = target_db or CharactersRAGDB(
            db_path,
            "chatbook_canvas_conflict_preflight",
            console_library_migration_seed=load_console_library_migration_seed(),
        )
        if owns_db:
            try:
                with db.transaction(immediate=True):
                    return ChatbookImporter._preflight_canvas_target_conflicts(
                        self,
                        extract_dir,
                        manifest,
                        conversation_ids,
                        target_db=db,
                    )
            finally:
                db.close_connection()
        connection = db.get_connection()
        idempotent: set[str] = set()
        try:
            for conversation_id in conversation_ids:
                documents = tuple(
                    document
                    for document in manifest.canvas_archive.documents
                    if document.conversation_id == conversation_id
                )
                if not documents:
                    continue
                exists = connection.execute(
                    "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
                ).fetchone()
                if exists is None:
                    continue
                self._validate_same_identity_conversation(
                    db,
                    extract_dir,
                    manifest,
                    conversation_id,
                )
                expected_documents = {
                    document.canvas_id: document for document in documents
                }
                stored_documents = connection.execute(
                    "SELECT id, created_at, deleted_at FROM canvas_documents "
                    "WHERE conversation_id = ? ORDER BY id",
                    (conversation_id,),
                ).fetchall()
                if set(expected_documents) != {str(row[0]) for row in stored_documents}:
                    raise CanvasArchiveValidationError("same_identity_conflict")
                for row in stored_documents:
                    document = expected_documents[str(row[0])]
                    if (str(row[1]), row[2]) != (
                        document.created_at,
                        document.deleted_at,
                    ):
                        raise CanvasArchiveValidationError("same_identity_conflict")
                    stored_revisions = connection.execute(
                        "SELECT id, parent_revision_id, sequence, title, runtime_profile, "
                        "html, content_sha256, html_bytes, actor_kind, origin_message_id, "
                        "origin_turn_id, created_at, deleted_at FROM canvas_revisions "
                        "WHERE canvas_id = ? ORDER BY sequence, id",
                        (document.canvas_id,),
                    ).fetchall()
                    if len(stored_revisions) != len(document.revisions):
                        raise CanvasArchiveValidationError("same_identity_conflict")
                    expected_revisions = sorted(
                        document.revisions,
                        key=lambda revision: (revision.sequence, revision.revision_id),
                    )
                    for stored, revision in zip(
                        stored_revisions, expected_revisions, strict=True
                    ):
                        source = self._read_canvas_source(
                            extract_dir / revision.source_path,
                            expected_bytes=revision.source_bytes,
                            expected_digest=revision.content_sha256,
                        )
                        expected = (
                            revision.revision_id,
                            revision.parent_revision_id,
                            revision.sequence,
                            revision.title,
                            revision.runtime_profile,
                            source,
                            revision.content_sha256,
                            revision.source_bytes,
                            revision.actor_kind,
                            revision.origin_message_id,
                            revision.origin_turn_id,
                            revision.created_at,
                            revision.deleted_at,
                        )
                        if tuple(stored) != expected:
                            raise CanvasArchiveValidationError("same_identity_conflict")
                stored_hint = connection.execute(
                    "SELECT last_canvas_id FROM canvas_conversation_hints "
                    "WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()
                expected_hints = [
                    hint.canvas_id
                    for hint in manifest.canvas_archive.reopen_hints
                    if hint.conversation_id == conversation_id
                ]
                if (str(stored_hint[0]) if stored_hint is not None else None) != (
                    expected_hints[0] if expected_hints else None
                ):
                    raise CanvasArchiveValidationError("same_identity_conflict")
                idempotent.add(conversation_id)
        finally:
            if owns_db:
                db.close_connection()
        return frozenset(idempotent)

    def _validate_same_identity_conversation(
        self,
        db: CharactersRAGDB,
        extract_dir: Path,
        manifest: ChatbookManifest,
        conversation_id: str,
    ) -> None:
        """Compare the canonical archive projection using the locked target DB."""
        from ..Chat.citation_provenance_runtime import CitationProvenanceRuntimePolicy
        from ..Chat.citation_trace_identity import KeyringCitationFingerprintKeyProvider
        from ..Chat.citation_trace_repository import (
            CitationPersistenceUnavailable,
            CitationTraceRepository,
            load_local_citation_identity_context,
        )
        from ..Provider_Contract.thinking_blocks import normalize_thinking_history_policy
        from .chatbook_creator import ChatbookCreator

        path = self._conversation_file_path(
            extract_dir,
            extract_dir / "content" / "conversations",
            manifest,
            conversation_id,
        )
        if not path.is_file():
            # A directory or a Windows device name is no archived file.
            raise CanvasArchiveValidationError("same_identity_conflict")
        from tldw_chatbook.Chat.reasoning_prefill_persistence import (
            load_prefill_exchange_document,
            prefill_exchange_metadata,
        )

        expected = load_prefill_exchange_document(path.read_text(encoding="utf-8"))
        prefill_exchange_metadata(expected.get("metadata"))
        try:
            _SameIdentityConversationEnvelope.model_validate(expected)
            self._validate_v2_conversation_graph(expected)
        except (TypeError, ValueError):
            raise CanvasArchiveValidationError("same_identity_conflict") from None
        conversation = db.get_conversation_by_id(conversation_id)
        if not conversation:
            raise CanvasArchiveValidationError("same_identity_conflict")
        actual = {
            "id": str(conversation["id"]),
            "name": conversation.get(
                "title", conversation.get("conversation_name", "Untitled")
            ),
            "created_at": conversation["created_at"],
            "updated_at": conversation.get("last_modified", conversation["created_at"]),
            "character_id": conversation.get("character_id"),
            "thinking_history_policy": normalize_thinking_history_policy(
                conversation.get("thinking_history_policy")
            ),
            "active_leaf_message_id": db.get_conversation_active_leaf(conversation_id),
            "metadata": prefill_exchange_metadata(conversation.get("metadata")),
        }
        for key, value in actual.items():
            if hasattr(value, "isoformat"):
                value = value.isoformat()
            if expected.get(key) != value:
                raise CanvasArchiveValidationError("same_identity_conflict")
        rows = ChatbookCreator._conversation_graph_messages(
            db, conversation_id, limit=_MAX_V2_GRAPH_MESSAGES + 1
        )
        if len(rows) > _MAX_V2_GRAPH_MESSAGES:
            raise CanvasArchiveValidationError("same_identity_conflict")
        expected_messages = expected.get("messages", [])
        if len(rows) != len(expected_messages):
            raise CanvasArchiveValidationError("same_identity_conflict")
        # Inject a read-existing-key repository so comparison cannot provision
        # credentials or update identity state through the writable factory.
        repository = CitationTraceRepository.from_key_provider(
            db,
            policy=CitationProvenanceRuntimePolicy.from_config(),
            identity_context=load_local_citation_identity_context(db),
            key_provider=KeyringCitationFingerprintKeyProvider(),
        )
        conversation_service, _, _ = build_local_citation_conversation_service(
            db,
            sidecar_path=get_user_data_dir() / "tldw_chatbook_chat_rag_context.json",
            repository=repository,
        )
        try:
            # Preserve the exporter's default first-100 visible-message context
            # projection; its graph rows remain the SQL-bounded rows above.
            context = conversation_service.get_messages_with_context(
                conversation_id,
                read_only=True,
            )
        except CitationPersistenceUnavailable:
            raise CanvasArchiveValidationError("same_identity_conflict") from None
        rows = ChatbookCreator._merge_message_context(rows, context)
        projected: list[dict[str, Any]] = []
        # Reuse export normalization over the caller-owned rows and attachments.
        with tempfile.TemporaryDirectory(prefix="canvas-restore-compare-") as temporary:
            root = Path(temporary)
            conv_dir = root / "content" / "conversations"
            conv_dir.mkdir(parents=True)
            for start in range(0, len(rows), ChatbookCreator._ATTACHMENT_FETCH_CHUNK):
                chunk = rows[start : start + ChatbookCreator._ATTACHMENT_FETCH_CHUNK]
                attachments = db.get_attachments_for_messages(
                    [str(row["id"]) for row in chunk]
                )
                ChatbookCreator._export_message_chunk(
                    chunk, attachments, conv_dir, projected, []
                )
                for index in range(start, len(projected)):
                    message = projected[index]
                    archived = expected_messages[index]
                    if message != archived:
                        raise CanvasArchiveValidationError("same_identity_conflict")
                    for attachment in message.get("attachments", []):
                        relative = attachment["file"]
                        incoming_path = extract_dir / relative
                        if not incoming_path.is_file():
                            # Missing, a directory or a device: no archived
                            # attachment to compare, and no error that
                            # names the extraction path.
                            raise CanvasArchiveValidationError("same_identity_conflict")
                        with (
                            (root / relative).open("rb") as stored,
                            incoming_path.open("rb") as incoming,
                        ):
                            while True:
                                block = stored.read(_ARCHIVE_COPY_CHUNK_BYTES)
                                if block != incoming.read(_ARCHIVE_COPY_CHUNK_BYTES):
                                    raise CanvasArchiveValidationError(
                                        "same_identity_conflict"
                                    )
                                if not block:
                                    break
            if expected.get(
                "selected_path_message_ids"
            ) != ChatbookCreator._selected_path_ids(
                projected,
                actual["active_leaf_message_id"],
            ):
                raise CanvasArchiveValidationError("same_identity_conflict")

    @staticmethod
    def _load_canvas_import_batch(
        *,
        extract_dir: Path,
        manifest: ChatbookManifest,
        source_conversation_id: str,
        target_conversation_id: str,
        message_id_map: Mapping[str, str],
    ) -> CanvasImportBatch | None:
        """Precompute and validate one complete remapped Canvas graph."""

        archive = manifest.canvas_archive
        if archive is None:
            return None
        documents = tuple(
            document
            for document in archive.documents
            if document.conversation_id == source_conversation_id
        )
        if not documents:
            return None

        canvas_id_map = {
            document.canvas_id: str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"chatbook:{target_conversation_id}:canvas:{document.canvas_id}",
                )
            )
            for document in documents
        }
        revision_id_map = {
            revision.revision_id: str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"chatbook:{target_conversation_id}:revision:{revision.revision_id}",
                )
            )
            for document in documents
            for revision in document.revisions
        }
        origin_turn_id_map = {
            revision.origin_turn_id: str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"chatbook:{target_conversation_id}:turn:{revision.origin_turn_id}",
                )
            )
            for document in documents
            for revision in document.revisions
        }
        imported_documents = tuple(
            CanvasImportDocument(
                canvas_id=canvas_id_map[document.canvas_id],
                conversation_id=target_conversation_id,
                created_at=document.created_at,
                deleted_at=document.deleted_at,
            )
            for document in documents
        )
        imported_revisions: list[CanvasImportRevision] = []
        for document in documents:
            for revision in document.revisions:
                mapped_origin = message_id_map.get(revision.origin_message_id)
                if mapped_origin is None:
                    raise CanvasArchiveValidationError("origin_message_not_found")
                source = ChatbookImporter._read_canvas_source(
                    extract_dir / revision.source_path,
                    expected_bytes=revision.source_bytes,
                    expected_digest=revision.content_sha256,
                )
                imported_revisions.append(
                    CanvasImportRevision(
                        revision_id=revision_id_map[revision.revision_id],
                        canvas_id=canvas_id_map[document.canvas_id],
                        parent_revision_id=(
                            revision_id_map[revision.parent_revision_id]
                            if revision.parent_revision_id is not None
                            else None
                        ),
                        sequence=revision.sequence,
                        title=revision.title,
                        runtime_profile=revision.runtime_profile,
                        source=source,
                        content_sha256=revision.content_sha256,
                        source_bytes=revision.source_bytes,
                        actor_kind=revision.actor_kind,
                        origin_message_id=mapped_origin,
                        origin_turn_id=origin_turn_id_map[revision.origin_turn_id],
                        created_at=revision.created_at,
                        deleted_at=revision.deleted_at,
                    )
                )
        reopen_ids = {
            hint.canvas_id
            for hint in archive.reopen_hints
            if hint.conversation_id == source_conversation_id
        }
        if len(reopen_ids) > 1:
            raise CanvasArchiveValidationError("duplicate_reopen_hint")
        reopen_canvas_id = canvas_id_map[next(iter(reopen_ids))] if reopen_ids else None
        return CanvasImportBatch(
            conversation_id=target_conversation_id,
            documents=imported_documents,
            revisions=tuple(imported_revisions),
            reopen_canvas_id=reopen_canvas_id,
        )

    @staticmethod
    def _read_canvas_source(
        path: Path, *, expected_bytes: int, expected_digest: str
    ) -> str:
        """Read one inert source entry with bounded streaming identity checks."""

        decoder = codecs.getincrementaldecoder("utf-8")("strict")
        digest = hashlib.sha256()
        parts: list[str] = []
        total = 0
        try:
            with path.open("rb") as source:
                while chunk := source.read(CANVAS_ARCHIVE_IO_CHUNK_BYTES):
                    total += len(chunk)
                    if (
                        total > expected_bytes
                        or total > MAX_DURABLE_SOURCE_BYTES_PER_REVISION
                    ):
                        raise CanvasArchiveValidationError("source_byte_count_mismatch")
                    digest.update(chunk)
                    parts.append(decoder.decode(chunk, final=False))
                parts.append(decoder.decode(b"", final=True))
        except (OSError, UnicodeDecodeError):
            raise CanvasArchiveValidationError("invalid_source_entry") from None
        if total != expected_bytes or digest.hexdigest() != expected_digest:
            raise CanvasArchiveValidationError("source_identity_mismatch")
        return "".join(parts)

    @staticmethod
    def _validate_v2_conversation_graph(
        conversation: object,
    ) -> list[dict[str, Any]]:
        """Validate a complete V2 graph before allocating any local owner IDs."""
        if not isinstance(conversation, dict):
            raise ValueError("Invalid V2 conversation graph.")
        raw_messages = conversation.get("messages")
        if (
            not isinstance(raw_messages, list)
            or len(raw_messages) > _MAX_V2_GRAPH_MESSAGES
        ):
            raise ValueError("Invalid V2 conversation graph.")
        messages: list[dict[str, Any]] = []
        by_id: dict[str, dict[str, Any]] = {}
        orders: set[int] = set()
        total_id_chars = 0
        total_content_chars = 0
        total_private_bytes = 0
        total_thinking_bytes = 0
        for raw in raw_messages:
            if not isinstance(raw, dict):
                raise ValueError("Invalid V2 conversation graph.")
            message_id = raw.get("id")
            order = raw.get("order")
            role = raw.get("role")
            content = raw.get("content")
            if (
                not isinstance(message_id, str)
                or not message_id
                or len(message_id) > _MAX_V2_MESSAGE_ID_CHARS
                or message_id in by_id
                or type(order) is not int
                or order < 0
                or order in orders
                or role not in {"user", "assistant", "system", "tool"}
                or not isinstance(content, str)
                or len(content) > _MAX_V2_MESSAGE_CONTENT_CHARS
                or type(raw.get("deleted")) is not bool
                or type(raw.get("variant_number")) is not int
                or raw["variant_number"] < 1
                or type(raw.get("is_selected_variant")) is not bool
                or type(raw.get("total_variants")) is not int
                or raw["total_variants"] < 1
            ):
                raise ValueError("Invalid V2 conversation graph.")
            total_id_chars += len(message_id)
            total_content_chars += len(content)
            for link in ("parent_id", "variant_of"):
                target = raw.get(link)
                if target is not None and (
                    not isinstance(target, str)
                    or len(target) > _MAX_V2_MESSAGE_ID_CHARS
                ):
                    raise ValueError("Invalid V2 conversation graph.")
                total_id_chars += len(target or "")
            if (
                total_id_chars > _MAX_V2_TOTAL_ID_CHARS
                or total_content_chars > _MAX_V2_TOTAL_CONTENT_CHARS
            ):
                raise ValueError("Invalid V2 conversation graph.")
            item = dict(raw)
            if "_thinking" in raw:
                thinking = raw["_thinking"]
                if role != "assistant" or raw["deleted"]:
                    raise ValueError("Invalid V2 conversation graph.")
                try:
                    canonical_thinking = thinking_exchange_to_json(thinking)
                except ValueError:
                    raise ValueError("Invalid V2 conversation graph.") from None
                total_thinking_bytes += len(canonical_thinking.encode("utf-8"))
                if total_thinking_bytes > _MAX_V2_TOTAL_THINKING_BYTES:
                    raise ValueError("Invalid V2 conversation graph.")
                item["_thinking_canonical_json"] = canonical_thinking
            private = raw.get("_private")
            checkpoint = None
            if (
                isinstance(private, dict)
                and set(private) == {"provider_continuation"}
                and role == "assistant"
            ):
                checkpoint = read_provider_continuation_json(
                    private.get("provider_continuation")
                ).checkpoint
                if checkpoint is not None:
                    canonical = dump_provider_continuation_json(checkpoint)
                    private_bytes = len(
                        (f'{{"provider_continuation":{canonical}}}').encode("utf-8")
                    )
                    if (
                        total_private_bytes + private_bytes
                        > _MAX_V2_TOTAL_PRIVATE_BYTES
                    ):
                        item["_private"] = {"provider_continuation": None}
                        checkpoint = None
                    else:
                        total_private_bytes += private_bytes
            raw_state = raw.get("assistant_generation_state")
            if raw_state is not None and role != "assistant":
                raise ValueError("Invalid V2 conversation graph.")
            try:
                generation_state = normalize_assistant_generation_state(
                    role=role,
                    raw_state=raw_state,
                    has_valid_active_continuation=(
                        checkpoint is not None and checkpoint.state == "active"
                    ),
                )
            except ValueError:
                raise ValueError("Invalid V2 conversation graph.") from None
            if generation_state is AssistantGenerationState.CONTINUATION_ACTIVE and (
                checkpoint is None or checkpoint.state != "active"
            ):
                raise ValueError("Invalid V2 conversation graph.")
            item["assistant_generation_state"] = (
                generation_state.value if generation_state is not None else None
            )
            messages.append(item)
            by_id[message_id] = item
            orders.add(order)
        if orders != set(range(len(messages))):
            raise ValueError("Invalid V2 conversation graph.")
        for message in messages:
            for link in ("parent_id", "variant_of"):
                target = message.get(link)
                if target is not None and (
                    target not in by_id or target == message["id"]
                ):
                    raise ValueError("Invalid V2 conversation graph.")

        # Resolve each parent chain once. Completed paths memoize both cycle
        # state and depth, so a long chain remains linear rather than quadratic.
        states: dict[str, int] = {}
        depths: dict[str, int] = {}
        for message in messages:
            current: str | None = str(message["id"])
            path: list[str] = []
            while current is not None and states.get(current, 0) == 0:
                states[current] = 1
                path.append(current)
                parent = by_id[current].get("parent_id")
                current = str(parent) if parent is not None else None
            if current is not None and states.get(current) == 1:
                raise ValueError("Invalid V2 conversation graph.")
            depth = depths.get(current, 0) if current is not None else 0
            for message_id in reversed(path):
                depth += 1
                if depth > _MAX_V2_GRAPH_DEPTH:
                    raise ValueError("Invalid V2 conversation graph.")
                depths[message_id] = depth
                states[message_id] = 2

        groups: dict[str, list[dict[str, Any]]] = {}
        for message in messages:
            root_id = str(message.get("variant_of") or message["id"])
            root = by_id[root_id]
            if root.get("variant_of") is not None:
                raise ValueError("Invalid V2 conversation graph.")
            if (
                message.get("parent_id") != root.get("parent_id")
                or message["role"] != root["role"]
            ):
                raise ValueError("Invalid V2 conversation graph.")
            groups.setdefault(root_id, []).append(message)
        for variants in groups.values():
            count = len(variants)
            if (
                {variant["variant_number"] for variant in variants}
                != set(range(1, count + 1))
                or sum(bool(variant["is_selected_variant"]) for variant in variants)
                != 1
                or any(variant["total_variants"] != count for variant in variants)
            ):
                raise ValueError("Invalid V2 conversation graph.")

        active_leaf = conversation.get("active_leaf_message_id")
        if active_leaf is not None and (
            not isinstance(active_leaf, str)
            or active_leaf not in by_id
            or by_id[active_leaf]["deleted"]
        ):
            raise ValueError("Invalid V2 conversation graph.")
        selected_path = conversation.get("selected_path_message_ids")
        if (
            not isinstance(selected_path, list)
            or len(selected_path) > _MAX_V2_GRAPH_DEPTH
            or any(
                not isinstance(message_id, str)
                or len(message_id) > _MAX_V2_MESSAGE_ID_CHARS
                for message_id in selected_path
            )
        ):
            raise ValueError("Invalid V2 conversation graph.")
        expected_path: list[str] = []
        current = active_leaf
        while current is not None:
            if by_id[current]["deleted"]:
                raise ValueError("Invalid V2 conversation graph.")
            expected_path.append(current)
            current = by_id[current].get("parent_id")
        expected_path.reverse()
        if selected_path != expected_path:
            raise ValueError("Invalid V2 conversation graph.")

        # Kahn ordering respects both parent and variant ownership without
        # repeatedly scanning the remaining graph.
        indegrees = {str(message["id"]): 0 for message in messages}
        dependents: dict[str, list[str]] = {
            str(message["id"]): [] for message in messages
        }
        for message in messages:
            message_id = str(message["id"])
            dependencies = {
                str(target)
                for target in (message.get("parent_id"), message.get("variant_of"))
                if target is not None
            }
            indegrees[message_id] = len(dependencies)
            for dependency in dependencies:
                dependents[dependency].append(message_id)
        ready = [
            (int(message["order"]), str(message["id"]))
            for message in messages
            if indegrees[str(message["id"])] == 0
        ]
        heapq.heapify(ready)
        ordered: list[dict[str, Any]] = []
        while ready:
            _, message_id = heapq.heappop(ready)
            ordered.append(by_id[message_id])
            for dependent in dependents[message_id]:
                indegrees[dependent] -= 1
                if indegrees[dependent] == 0:
                    heapq.heappush(ready, (int(by_id[dependent]["order"]), dependent))
        if len(ordered) != len(messages):
            raise ValueError("Invalid V2 conversation graph.")
        return ordered

    @staticmethod
    def _imported_continuation_json(
        message: Mapping[str, Any],
        *,
        ordinal: int,
        status: ImportStatus,
    ) -> str | None:
        """Return validated private continuation or add one redacted warning."""
        private = message.get("_private")
        if private is None:
            return None
        checkpoint: ProviderContinuationCheckpoint | None = None
        if (
            isinstance(private, dict)
            and set(private) == {"provider_continuation"}
            and message.get("role") == "assistant"
        ):
            result = read_provider_continuation_json(
                private.get("provider_continuation")
            )
            checkpoint = result.checkpoint
        # TASK-19170: the exact-owner rule for complete preserved-thinking
        # checkpoints follows the versioned kimi reasoning family; pre-19170
        # family checkpoints ending with a tool round are kept (shape guard).
        if checkpoint is not None and (
            checkpoint.provider != "moonshot"
            or not moonshot_model_returns_reasoning_content(checkpoint.model)
            or checkpoint.state != "complete"
            or bool(checkpoint.rounds[-1].calls)
            or checkpoint.rounds[-1].assistant_content == message.get("content")
        ):
            return dump_provider_continuation_json(checkpoint)
        status.add_warning(
            f"Exact tool continuation was discarded for message {ordinal}."
        )
        return None

    @staticmethod
    def _load_message_attachments(
        extract_dir: Path,
        msg: Dict[str, Any],
        status: ImportStatus,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Load a message's image attachments from the extracted chatbook.

        Position 0 restores through the legacy ``image_data``/
        ``image_mime_type`` message columns; positions >= 1 become
        ``message_attachments`` rows — matching the app's live read contract.
        Entries whose resolved path escapes the extraction root (a hostile
        chatbook) or whose file is missing are skipped with a warning; the
        message itself still imports.

        Args:
            extract_dir: Root the chatbook archive was extracted into.
            msg: The message payload from the conversation JSON.
            status: Import status collector for warnings.

        Returns:
            Tuple of (legacy image kwargs for ``add_message``,
            attachment rows for ``set_message_attachments``).
        """
        image_kwargs: Dict[str, Any] = {}
        rows: List[Dict[str, Any]] = []
        raw_entries = msg.get("attachments")
        if not isinstance(raw_entries, list):
            return image_kwargs, rows
        root = extract_dir.resolve()
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            # ``\`` as ``/``, as the members were extracted (TASK-46458): no
            # extracted file holds a ``\``. The limits measure the stored text
            # under both readings, deliberately conservative: any reading of
            # it past the member limits is skipped. The warnings echo it.
            stored = str(entry.get("file") or "")
            relative = stored.replace("\\", "/")
            shown = bundle_text_for_warning(stored)
            try:
                position = int(entry.get("position"))
            except (TypeError, ValueError):
                continue
            if position < 0:
                status.add_warning(f"Skipped attachment with invalid position: {shown}")
                continue
            if not relative:
                continue
            # NOTE: path_validation.validate_path cannot bound this read — it
            # rejects ANY resolved path containing a dot component, and the
            # importer's own extraction root lives under ~/.local/share/….
            # Same posture, expressed locally: no anchor, device name, reserved
            # character or over-long path (by name, as resolve() opens a UNC
            # host or a device and Linux is_file() raises ENAMETOOLONG,
            # TASK-46458), no dot components (covers ../ and hidden files),
            # plus a resolve()-based containment check as backstop.
            if (
                is_anchored_path(relative)
                or has_unsafe_component(relative)
                or is_past_member_limits(
                    stored,
                    _MAX_ARCHIVE_PATH_BYTES,
                    _MAX_ARCHIVE_PATH_DEPTH,
                    _MAX_ARCHIVE_PATH_COMPONENT_BYTES,
                )
                or any(part.startswith(".") for part in Path(relative).parts)
            ):
                status.add_warning(
                    f"Skipped attachment outside chatbook archive: {shown}"
                )
                continue
            resolved = (extract_dir / relative).resolve()
            if root != resolved and root not in resolved.parents:
                status.add_warning(
                    f"Skipped attachment outside chatbook archive: {shown}"
                )
                continue
            if not resolved.is_file():
                status.add_warning(f"Attachment file missing from chatbook: {shown}")
                continue
            try:
                data = resolved.read_bytes()
            except OSError:
                # Fixed text: the OSError names the resolved profile path.
                status.add_warning(f"Failed to read attachment file: {shown}")
                continue
            mime_type = str(entry.get("mime_type") or "image/png")
            display_name = str(entry.get("display_name") or "")
            if position == 0:
                image_kwargs = {"image_data": data, "image_mime_type": mime_type}
            else:
                rows.append(
                    {
                        "position": position,
                        "data": data,
                        "mime_type": mime_type,
                        "display_name": display_name,
                    }
                )
        rows.sort(key=lambda row: row["position"])
        return image_kwargs, rows

    @staticmethod
    def _conversation_file_path(
        extract_dir: Path,
        conv_dir: Path,
        manifest: ChatbookManifest,
        conv_id: str,
    ) -> Path:
        for item in manifest.content_items:
            if (
                item.id == conv_id
                and item.type == ContentType.CONVERSATION
                and item.file_path
            ):
                return ChatbookImporter._safe_manifest_relative_path(
                    extract_dir, item.file_path
                )
        return ChatbookImporter._bundle_item_file_path(
            extract_dir, conv_dir, f"conversation_{conv_id}.json"
        )

    @staticmethod
    def _safe_manifest_relative_path(
        base_dir: Path, relative_path: str, *, strict_names: bool = True
    ) -> Path:
        """Resolve a manifest ``file_path`` inside the extracted bundle.

        Args:
            base_dir: The bundle's extraction directory.
            relative_path: The manifest's ``file_path`` (untrusted bundle text).
            strict_names: Run every component through ``validate_filename``.
                Conversation and kept-briefing files are named from ids, so
                that costs nothing there. A note file is named from its title
                and that check refuses any ``..`` substring
                (``Ideas... for later.md``), so notes pass ``False`` and keep
                the ``..``-component and containment checks (TASK-46240).

        Returns:
            The resolved path, inside ``base_dir``.

        Raises:
            ValueError: The path has an anchor (a root, a drive, a UNC or
                device prefix), is over 1,024 bytes or 32 components, has a
                component over 255 bytes or a ``..`` component (or, with
                ``strict_names``, an unsafe name or a Windows device name),
                or resolves outside ``base_dir``. The containment message
                names neither the base nor the resolved path; in strict mode,
                ``validate_filename``'s reserved-name message quotes the
                offending component.
        """
        path = Path(relative_path)
        # Any anchor, by name (both Windows and POSIX rules): ``D:x`` and
        # ``//host/share`` passed ``is_absolute()`` and reached resolve()
        # (TASK-46240 / TASK-46458).
        if is_anchored_path(relative_path):
            raise ValueError("Chatbook manifest file paths must be relative")
        # The archive preflight's member limits, so no member is longer. On
        # Linux a longer path made ``is_file()`` raise ENAMETOOLONG.
        size = len(relative_path.encode("utf-8", "surrogatepass"))
        if size > _MAX_ARCHIVE_PATH_BYTES or len(path.parts) > _MAX_ARCHIVE_PATH_DEPTH:
            raise ValueError("Chatbook manifest file path is too long")
        # ``validate_filename`` misses ``CONIN$``, ``COM1 .json`` and ``COM¹``.
        if has_unsafe_component(relative_path):
            raise ValueError(
                "Chatbook manifest file paths cannot name a device or a reserved name"
            )
        for part in path.parts:
            # Linux: ``is_file()`` raised ``ENAMETOOLONG`` with the full path.
            if is_name_too_long(part):
                raise ValueError("Chatbook manifest file path component is too long")
            if strict_names:
                validate_filename(part)
                # By name, before ``resolve()`` opens a handle to it. Strict
                # names come from ids, so no real export names a device.
                if is_windows_device_name(part):
                    raise ValueError(
                        "Chatbook manifest file paths cannot name a device"
                    )
            elif part == "..":
                raise ValueError(
                    "Chatbook manifest file paths cannot contain parent "
                    "directory references"
                )
        resolved_base = base_dir.resolve()
        resolved_path = (resolved_base / path).resolve()
        try:
            resolved_path.relative_to(resolved_base)
        except ValueError:
            # Fixed text: the default message names the profile path and the
            # bundle-chosen target, and it lands in the import's errors.
            raise ValueError(
                "Chatbook manifest file path resolves outside the chatbook"
            ) from None
        return resolved_path

    @staticmethod
    def _bundle_item_file_path(
        extract_dir: Path, item_dir: Path, file_name: str
    ) -> Path:
        """Resolve a file named from a manifest item id inside the bundle.

        The id is bundle text (TASK-46457). ``validate_filename`` refuses a
        separator or ``..``, so the name is one component. The strict
        containment check then refuses a name over 255 bytes, an anchor or a
        device name before anything touches the filesystem, and resolves the
        rest inside ``extract_dir``.

        Args:
            extract_dir: The bundle's extraction directory.
            item_dir: The item type's directory under ``extract_dir``.
            file_name: The id-built name, such as ``character_<id>.json``.

        Returns:
            The resolved path, inside ``extract_dir``. A caller reads it only
            after ``is_file()``: a directory there exists but is no file.

        Raises:
            ValueError: The name is too long, is not one safe path component,
                names a device, or the path resolves outside ``extract_dir``.
        """
        validate_filename(file_name)
        relative = (item_dir / file_name).relative_to(extract_dir)
        return ChatbookImporter._safe_manifest_relative_path(
            extract_dir, relative.as_posix()
        )

    @staticmethod
    def _persist_imported_message_citation_context(
        conversation_service: ChatConversationService,
        conversation_id: str,
        message_id: str,
        message_payload: Mapping[str, Any],
        *,
        stage: bool = False,
    ) -> None:
        rag_context = {}
        exported_rag_context = message_payload.get("rag_context")
        if isinstance(exported_rag_context, Mapping):
            rag_context.update(dict(exported_rag_context))
        for key in ("citation_validation", "evidence_bundle"):
            value = message_payload.get(key)
            if value is not None:
                rag_context[key] = value

        citations = message_payload.get("citations")
        citation_items = citations if isinstance(citations, list) else []
        if not rag_context and not citation_items:
            return

        conversation_service.record_imported_legacy_citation_context(
            conversation_id,
            message_id,
            rag_context=rag_context,
            citations=[item for item in citation_items if isinstance(item, Mapping)],
            stage=stage,
        )

    @content_call(_content_sources)
    def _import_notes(
        self,
        extract_dir: Path,
        manifest: ChatbookManifest,
        note_ids: List[str],
        conflict_resolution: ConflictResolution,
        prefix_imported: bool,
        status: ImportStatus,
    ) -> None:
        """Import notes."""
        logger.info(
            f"ChatbookImporter._import_notes: Starting import of {len(note_ids)} notes"
        )
        db_path = self.db_paths.get("ChaChaNotes")
        if not db_path:
            logger.error(
                "ChatbookImporter._import_notes: ChaChaNotes database path not configured"
            )
            status.add_error("ChaChaNotes database path not configured")
            return

        db = own_database(CharactersRAGDB(
            db_path,
            "chatbook_importer",
            console_library_migration_seed=load_console_library_migration_seed(),
        ))
        notes_dir = extract_dir / "content" / "notes"
        logger.info(f"ChatbookImporter._import_notes: Looking for notes in {notes_dir}")
        casefolded_note_files: Optional[Dict[str, Path]] = None

        for note_id in note_ids:
            status.record_processed(ContentType.NOTE)
            logger.debug(
                f"ChatbookImporter._import_notes: Processing note {note_id} ({status.processed_items}/{len(note_ids)})"
            )

            try:
                # Find note item in manifest
                note_item = None
                for item in manifest.content_items:
                    if item.id == note_id and item.type == ContentType.NOTE:
                        note_item = item
                        break

                if not note_item or not note_item.file_path:
                    logger.warning(
                        f"ChatbookImporter._import_notes: Note metadata not found for ID: {note_id}"
                    )
                    status.add_warning(f"Note metadata not found for ID: {note_id}")
                    status.record_failure(ContentType.NOTE)
                    continue

                # By name, before resolve() or is_file() opens a UNC host or a
                # device (TASK-46240 / TASK-46458); a device-named note was
                # never extracted, so report it as missing rather than failing
                # the import. Otherwise contain the path inside extract_dir.
                if is_anchored_path(note_item.file_path):
                    raise ValueError("Chatbook manifest file paths must be relative")
                if has_unsafe_component(note_item.file_path):
                    shown_path = bundle_text_for_warning(note_item.file_path)
                    status.add_warning(f"Note file not found: {shown_path}")
                    status.record_failure(ContentType.NOTE)
                    continue
                note_file = self._safe_manifest_relative_path(
                    extract_dir, note_item.file_path, strict_names=False
                )
                logger.debug(
                    f"ChatbookImporter._import_notes: Loading note file from {note_file}"
                )
                if not note_file.is_file():
                    # TASK-34000.81: a bundle the old creator wrote on Windows
                    # or macOS holds ONE member for two titles differing only
                    # in case (or NFC/NFD form): the first note's path, the
                    # second note's file. On a case-sensitive filesystem the
                    # second item's path is then missing, so take the member
                    # whose path matches it NFC-normalized and casefolded (the
                    # preflight admits at most one); the id check below decides
                    # whose file it is.
                    if casefolded_note_files is None:
                        casefolded_note_files = self._casefolded_note_files(
                            extract_dir, notes_dir
                        )
                    note_file = casefolded_note_files.get(
                        self._casefolded_member_path(note_item.file_path), note_file
                    )
                if not note_file.is_file():
                    logger.warning(
                        f"ChatbookImporter._import_notes: Note file not found: {note_file}"
                    )
                    # The bundle's own path (neutralized and bounded), as the
                    # conversation import names only the file: the resolved
                    # one holds the profile directory.
                    shown_path = bundle_text_for_warning(note_item.file_path)
                    status.add_warning(f"Note file not found: {shown_path}")
                    status.record_failure(ContentType.NOTE)
                    continue

                # Parse markdown with frontmatter
                with open(note_file, "r", encoding="utf-8") as f:
                    content = f.read()

                # Extract frontmatter if present
                frontmatter_tags, note_content, file_note_id = (
                    self._split_note_frontmatter(content)
                )
                # TASK-34000.81: a bundle whose note files collided (two titles
                # that sanitize to one name) holds ANOTHER note's file at this
                # item's path. Attaching it would give this note that note's
                # body, so the item is refused. A file without an ``id`` (old
                # and hand-made bundles) is taken as before.
                if file_note_id is not None and file_note_id != str(note_item.id):
                    # The warning names the member actually read: after the
                    # fallback, or a case-insensitive filesystem's match, the
                    # item's own path is not in the bundle.
                    if casefolded_note_files is None:
                        casefolded_note_files = self._casefolded_note_files(
                            extract_dir, notes_dir
                        )
                    read_member = casefolded_note_files.get(
                        self._casefolded_member_path(note_item.file_path)
                    )
                    read_member_path = (
                        note_item.file_path
                        if read_member is None
                        else read_member.relative_to(extract_dir).as_posix()
                    )
                    # Ids only in the log (the file path carries a note title),
                    # repr'd: the file's id is bundle text, not a trusted UUID.
                    logger.warning(
                        "ChatbookImporter._import_notes: note {!r} refused; its "
                        "bundle file holds note {!r}",
                        note_item.id,
                        file_note_id,
                    )
                    status.add_warning(
                        f"Note {note_item.id} not imported: its file "
                        f"{read_member_path} holds note {file_note_id}"
                    )
                    status.record_failure(ContentType.NOTE)
                    continue
                # TASK-34000.19: the manifest item's ``tags`` is the record
                # (ADR-057's canonical membership); the frontmatter ``tags:``
                # line is the fallback for a hand-edited bundle whose
                # manifest gives none.
                note_keywords = list(note_item.tags or []) or frontmatter_tags

                # Check for existing note with same title
                note_title = note_item.title
                if prefix_imported:
                    note_title = f"[Imported] {note_title}"

                # Check for existing note
                existing = db.get_note_by_title(note_title)

                if existing:
                    # Handle conflict
                    resolution = self.conflict_resolver.resolve_note_conflict(
                        existing,
                        {"title": note_title, "content": note_content},
                        conflict_resolution,
                    )

                    if resolution == ConflictResolution.SKIP:
                        status.record_skipped(ContentType.NOTE)
                        continue
                    elif resolution == ConflictResolution.RENAME:
                        note_title = self._generate_unique_note_title(note_title, db)
                    elif resolution == ConflictResolution.REPLACE:
                        # Update-in-place through the versioned update API:
                        # the existing note keeps its id and versioning
                        # semantics, and no duplicate-titled row is created
                        # (TASK-38594 -- add_note has no title uniqueness,
                        # so the old fall-through duplicated the note).
                        db.update_note(
                            str(existing["id"]),
                            {"title": note_title, "content": note_content},
                            expected_version=int(existing["version"]),
                        )
                        self._restore_chachanotes_keywords(
                            db,
                            db.link_note_to_keyword,
                            str(existing["id"]),
                            note_keywords,
                            content_type=ContentType.NOTE,
                            status=status,
                        )
                        status.record_success(ContentType.NOTE)
                        logger.debug("Replaced note {} in place", existing["id"])
                        continue

                # Create note. Keywords are not a notes-table column: they
                # are re-linked through the ordinary note keyword write path
                # once the row exists (TASK-34000.19).
                new_note_id = db.add_note(title=note_title, content=note_content)

                if new_note_id:
                    self._restore_chachanotes_keywords(
                        db,
                        db.link_note_to_keyword,
                        str(new_note_id),
                        note_keywords,
                        content_type=ContentType.NOTE,
                        status=status,
                    )
                    status.record_success(ContentType.NOTE)
                    logger.debug(f"Imported note: {note_title}")
                else:
                    status.record_failure(ContentType.NOTE)
                    status.add_error(f"Failed to create note: {note_title}")

            except Exception as e:
                status.record_failure(ContentType.NOTE)
                status.add_error(
                    f"Error importing note {note_id}: {_bounded_error_text(e)}"
                )
                logger.opt(exception=True).error(
                    "ChatbookImporter._import_notes: Error importing note {}",
                    note_id,
                )

    @staticmethod
    def _split_note_frontmatter(
        content: str,
    ) -> tuple[list[str], str, Optional[str]]:
        """Return a bundle note file's frontmatter tags, its body and its ``id``.

        TASK-34000.31: the creator renders the block with a real YAML dumper,
        so it is read with the same ``split_frontmatter`` **Add from files…**
        uses -- a quoted title may legitimately hold ``---``, which the old
        ``content.split("---", 2)`` cut the body on. A bundle written BEFORE
        that fix may carry a block no parser reads (an unquoted
        ``title: Trip planning: Lisbon``): for those the old fence split is
        kept so the body still comes back without the raw block, and its
        legacy ``tags: a, b`` line is read as before (its ``id:`` line too,
        since TASK-34000.81).

        Args:
            content: The note file's text.

        Returns:
            ``(tags, body, note_id)``; ``tags`` is ``[]`` and ``note_id`` is
            ``None`` when the file carries none (``id: ""``, ``id: null`` and
            ``id: ~`` included, on the YAML and the legacy path alike).
            ``note_id`` is the text as written, never a YAML-typed value: see
            ``_frontmatter_note_id``.
        """
        metadata, body = split_frontmatter(content)
        if metadata is not None:
            return (
                ChatbookImporter._tags_from_metadata(metadata),
                body.strip(),
                ChatbookImporter._frontmatter_note_id(metadata, content),
            )
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                legacy_tags: Optional[list[str]] = None
                legacy_id: Optional[str] = None
                for line in parts[1].splitlines():
                    if line.startswith("tags:") and legacy_tags is None:
                        legacy_tags = ChatbookImporter._tags_from_metadata(
                            {"tags": line[len("tags:") :]}
                        )
                    elif line.startswith("id:") and legacy_id is None:
                        raw = line[len("id:") :].strip()
                        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
                            raw = raw[1:-1]
                        elif raw in _YAML_NULL_SCALARS:
                            # What YAML reads as null, on a block it cannot
                            # parse: no id, as on the YAML path.
                            raw = ""
                        legacy_id = raw or None
                return legacy_tags or [], parts[2].strip(), legacy_id
        return [], content, None

    @staticmethod
    def _frontmatter_note_id(
        metadata: Mapping[Any, Any], content: str
    ) -> Optional[str]:
        """Return a parsed block's ``id`` as the author wrote it, or ``None``.

        YAML 1.1 types an unquoted ``010`` as 8, ``0755`` as 493, ``12:30``
        as 750 and ``true`` as True, and comparing ``str()`` of those with
        the manifest id would refuse the file (TASK-34000.81 review). An id
        is a name, so a typed value is re-read with ``yaml.BaseLoader``
        (every scalar a string), as ``_with_raw_scalar_title`` does for
        ``title``. ``null`` and ``""`` mean no id.
        """
        value = metadata.get("id")
        if value is None:
            return None
        if not isinstance(value, str):
            lines = content.split("\n")
            end = next(
                (
                    index
                    for index, line in enumerate(lines[1:], start=1)
                    if line.rstrip() in {"---", "..."}
                ),
                None,
            )
            raw = None
            if end is not None:
                try:
                    raw = yaml.load("\n".join(lines[1:end]), Loader=yaml.BaseLoader)
                except (yaml.YAMLError, RecursionError, ValueError, TypeError):
                    raw = None
            raw_id = raw.get("id") if isinstance(raw, Mapping) else None
            value = raw_id if isinstance(raw_id, str) else str(value)
        return value or None

    @staticmethod
    def _casefolded_member_path(path: str) -> str:
        """Return ``path`` NFC-normalized and casefolded: the preflight's member key."""
        return unicodedata.normalize("NFC", str(path)).casefold()

    @staticmethod
    def _casefolded_note_files(extract_dir: Path, notes_dir: Path) -> Dict[str, Path]:
        """Map each extracted note file's casefolded bundle path to the file."""
        if not notes_dir.is_dir():
            return {}
        return {
            ChatbookImporter._casefolded_member_path(
                path.relative_to(extract_dir).as_posix()
            ): path
            for path in notes_dir.rglob("*")
            if path.is_file()
        }

    @staticmethod
    def _tags_from_metadata(metadata: Mapping[Any, Any] | None) -> list[str]:
        """Return the ``tags`` of a parsed frontmatter mapping as a list.

        Accepts the YAML list this creator writes AND the comma string the
        old creator wrote (``tags: a, b``), so bundles already in the wild
        keep their fallback. Anything else -- no key, ``null``, a number --
        yields ``[]``; the manifest item's tags are the record anyway.
        """
        if not metadata:
            return []
        value = metadata.get("tags")
        if isinstance(value, str):
            raw = value.split(",")
        elif isinstance(value, list):
            raw = [item for item in value if isinstance(item, str)]
        else:
            return []
        return [tag.strip() for tag in raw if tag.strip()]

    @staticmethod
    def _ensure_chachanotes_keyword(db: CharactersRAGDB, text: str) -> Optional[int]:
        """Return the id of the active keyword ``text``, creating it if needed.

        Get-or-create against the ChaChaNotes ``keywords`` table, which has no
        such method of its own. ``get_keyword_by_text`` is case-insensitive
        and active-only (the table's ``COLLATE NOCASE`` uniqueness rule), so a
        destination that already holds ``meeting`` is linked, never
        duplicated as ``Meeting``. ``add_keyword`` undeletes a soft-deleted
        row (its documented behaviour) but raises ``ConflictError`` for an
        active one -- the shape of two importers racing -- so a conflict is
        answered with one more lookup.

        Args:
            db: The destination ChaChaNotes database.
            text: The keyword as the bundle carries it.

        Returns:
            The keyword's integer id, or ``None`` for a blank (nothing to
            link).
        """
        cleaned = text.strip() if isinstance(text, str) else ""
        if not cleaned:
            return None
        row = db.get_keyword_by_text(cleaned)
        if row:
            return int(row["id"])
        try:
            keyword_id = db.add_keyword(cleaned)
        except ConflictError:
            row = db.get_keyword_by_text(cleaned)
            return int(row["id"]) if row else None
        return int(keyword_id) if keyword_id is not None else None

    @staticmethod
    def _restore_chachanotes_keywords(
        db: CharactersRAGDB,
        link: Callable[[str, int], bool],
        item_id: str,
        keywords: Any,
        *,
        content_type: ContentType,
        status: ImportStatus,
    ) -> None:
        """Re-link an imported note's or conversation's keyword membership.

        ADR-057's rule, applied to notes and conversations (TASK-34000.19):
        membership comes back through the ordinary keyword write path
        (``link_note_to_keyword`` / ``link_conversation_to_keyword``, both
        ``INSERT OR IGNORE``). Blanks are skipped; repeats of the exact
        stripped text are linked once. De-duplication is on the exact text,
        never a casefold: the table's ``COLLATE NOCASE`` folds ASCII only, so
        ``Café``/``CAFÉ`` are two source rows and must arrive as two (fix
        round 1, M-1). The item's content is the thing being restored, so a
        keyword that cannot be created or linked is logged with the item id
        and skipped, and the import carries ONE fixed-text warning for the
        item (``KEYWORD_RESTORE_WARNING``); it never fails the item. Neither
        the log nor the warning names the keyword (ADR-057's diagnostics
        boundary).

        Args:
            db: The destination ChaChaNotes database.
            link: The DB's own linker for this content type.
            item_id: The NEW local id the destination assigned.
            keywords: The bundle's list of keyword strings; anything that is
                not a list is treated as no keywords.
            content_type: Named in the diagnostic.
            status: The import's status; receives the fixed warning.
        """
        if not isinstance(keywords, (list, tuple)):
            return
        seen: set[str] = set()
        failed = False
        for raw in keywords:
            if not isinstance(raw, str) or not raw.strip():
                continue
            cleaned = raw.strip()
            if cleaned in seen:
                continue
            seen.add(cleaned)
            try:
                keyword_id = ChatbookImporter._ensure_chachanotes_keyword(db, cleaned)
                if keyword_id is not None:
                    link(item_id, keyword_id)
            except Exception as exc:
                failed = True
                logger.warning(
                    "ChatbookImporter: could not restore a keyword on imported "
                    "{} {} ({})",
                    content_type.value,
                    item_id,
                    type(exc).__name__,
                )
        if failed:
            status.add_warning(KEYWORD_RESTORE_WARNING)

    @content_call(_content_sources)
    def _import_characters(
        self,
        extract_dir: Path,
        manifest: ChatbookManifest,
        character_ids: List[str],
        conflict_resolution: ConflictResolution,
        prefix_imported: bool,
        status: ImportStatus,
    ) -> dict[str, int]:
        """Return the destination ID for each selected or created archive character."""
        resolved: dict[str, int] = {}
        logger.info(
            f"ChatbookImporter._import_characters: Starting import of {len(character_ids)} characters"
        )
        db_path = self.db_paths.get("ChaChaNotes")
        if not db_path:
            logger.error(
                "ChatbookImporter._import_characters: ChaChaNotes database path not configured"
            )
            status.add_error("ChaChaNotes database path not configured")
            return resolved

        db = own_database(CharactersRAGDB(
            db_path,
            "chatbook_importer",
            console_library_migration_seed=load_console_library_migration_seed(),
        ))
        chars_dir = extract_dir / "content" / "characters"
        logger.info(
            f"ChatbookImporter._import_characters: Looking for characters in {chars_dir}"
        )

        for char_id in character_ids:
            status.record_processed(ContentType.CHARACTER)
            logger.debug(
                f"ChatbookImporter._import_characters: Processing character {char_id} ({status.processed_items}/{len(character_ids)})"
            )

            try:
                # Find character file (the id is bundle text; TASK-46457)
                char_file = self._bundle_item_file_path(
                    extract_dir, chars_dir, f"character_{char_id}.json"
                )
                if not char_file.is_file():
                    logger.warning(
                        f"ChatbookImporter._import_characters: Character file not found: {char_file.name}"
                    )
                    status.add_warning(f"Character file not found: {char_file.name}")
                    status.record_failure(ContentType.CHARACTER)
                    continue

                # Load character data
                with open(char_file, "r", encoding="utf-8") as f:
                    raw_char_data = json.load(f)

                # Detect and parse character card format
                parsed_card, format_name = detect_and_parse_character_card(
                    raw_char_data
                )
                logger.debug(
                    f"ChatbookImporter._import_characters: Detected format '{format_name}' for character {char_id}"
                )
                if not parsed_card:
                    logger.error(
                        f"ChatbookImporter._import_characters: Failed to parse character card for {char_id} (format: {format_name})"
                    )
                    status.add_error(
                        f"Failed to parse character card for {bounded_item_id(char_id)} (format: {format_name})"
                    )
                    status.record_failure(ContentType.CHARACTER)
                    continue

                # Log the detected format
                logger.debug(
                    f"ChatbookImporter._import_characters: Successfully parsed character {char_id} from {format_name} format"
                )

                # Extract character data from parsed V2 format
                char_data = parsed_card.get("data", parsed_card)

                # Check for existing character with same name
                char_name = char_data.get("name", "Unknown")
                if prefix_imported:
                    char_name = f"[Imported] {char_name}"

                # Check for existing character
                existing = db.get_character_card_by_name(char_name)
                logger.debug(
                    f"ChatbookImporter._import_characters: Found existing character: {True if existing else False}"
                )

                if existing:
                    # Handle conflict
                    resolution = self.conflict_resolver.resolve_character_conflict(
                        existing, char_data, conflict_resolution
                    )

                    if resolution == ConflictResolution.SKIP:
                        logger.debug(
                            "ChatbookImporter._import_characters: Skipping character due to conflict resolution"
                        )
                        resolved[str(char_id)] = int(existing["id"])
                        status.record_skipped(ContentType.CHARACTER)
                        continue
                    elif resolution == ConflictResolution.RENAME:
                        old_name = char_name
                        char_name = self._generate_unique_character_name(char_name, db)
                        logger.debug(
                            f"ChatbookImporter._import_characters: Renamed character from '{old_name}' to '{char_name}'"
                        )
                else:
                    resolution = None

                # Create character with V2 formatted data
                # Map V2 fields to database fields
                card_data = {
                    "name": char_name,
                    "description": char_data.get("description", ""),
                    "personality": char_data.get("personality", ""),
                    "scenario": char_data.get("scenario", ""),
                    "first_message": char_data.get("first_mes", ""),
                    "message_example": char_data.get("mes_example", ""),
                    "creator_notes": char_data.get("creator_notes", ""),
                    "system_prompt": char_data.get("system_prompt", ""),
                    "post_history_instructions": char_data.get(
                        "post_history_instructions", ""
                    ),
                    "alternate_greetings": char_data.get("alternate_greetings", []),
                    "tags": char_data.get("tags", []),
                    "creator": char_data.get("creator", ""),
                    "character_version": char_data.get("character_version", ""),
                    "extensions": char_data.get("extensions", {}),
                    "character_book": char_data.get("character_book"),
                    "version": 1,  # DB schema version
                    "format": format_name,  # Store original format for reference
                }

                # If the raw data had a 'card' field with additional data, preserve it
                if "card" in raw_char_data and isinstance(raw_char_data["card"], dict):
                    # Merge any additional fields from original card
                    for key, value in raw_char_data["card"].items():
                        if key not in card_data and value is not None:
                            card_data[key] = value

                # Server archives mark binary portraits explicitly; the card
                # format parser omits these transport fields.
                if "image_encoding" in raw_char_data:
                    image = raw_char_data.get("image")
                    if raw_char_data["image_encoding"] != "base64" or not isinstance(
                        image, str
                    ):
                        raise ValueError("Invalid character image encoding")
                    try:
                        card_data["image"] = base64.b64decode(image, validate=True)
                    except (binascii.Error, ValueError):
                        raise ValueError("Invalid base64 character image") from None

                if existing and resolution == ConflictResolution.REPLACE:
                    # Replace the existing card through the versioned update
                    # API. The plain create path used to be reached here and
                    # died on the unique name constraint (ConflictError ->
                    # item recorded as failed); update-in-place keeps the
                    # card's id and bumps its version instead (TASK-38594).
                    db.update_character_card(
                        int(existing["id"]),
                        card_data,
                        expected_version=int(existing["version"]),
                    )
                    resolved[str(char_id)] = int(existing["id"])
                    status.record_success(ContentType.CHARACTER)
                    logger.debug(
                        "ChatbookImporter._import_characters: Replaced character {} in place",
                        existing["id"],
                    )
                    continue

                new_char_id = db.add_character_card(card_data)
                logger.debug(
                    f"ChatbookImporter._import_characters: Created character with ID {new_char_id}"
                )

                if new_char_id:
                    resolved[str(char_id)] = new_char_id
                    status.record_success(ContentType.CHARACTER)
                    logger.debug(
                        f"ChatbookImporter._import_characters: Successfully imported character: {char_name}"
                    )
                else:
                    status.record_failure(ContentType.CHARACTER)
                    status.add_error(f"Failed to create character: {char_name}")
                    logger.error(
                        f"ChatbookImporter._import_characters: Failed to create character: {char_name}"
                    )

            except Exception as e:
                status.record_failure(ContentType.CHARACTER)
                status.add_error(
                    f"Error importing character {bounded_item_id(char_id)}: "
                    f"{_bounded_error_text(e)}"
                )
                logger.opt(exception=True).error(
                    "ChatbookImporter._import_characters: Error importing character {}",
                    char_id,
                )

        return resolved

    @content_call(_content_sources)
    def _import_prompts(
        self,
        extract_dir: Path,
        manifest: ChatbookManifest,
        prompt_ids: List[str],
        conflict_resolution: ConflictResolution,
        prefix_imported: bool,
        status: ImportStatus,
    ) -> None:
        """Import versioned or historical portable Prompt records."""
        db_path = self.db_paths.get("Prompts")
        if not db_path:
            status.add_error("Prompts database path not configured")
            return

        valid_prompt_ids: list[str] = []
        for prompt_id in prompt_ids:
            if (
                not isinstance(prompt_id, str)
                or _PROMPT_ARCHIVE_ITEM_ID.fullmatch(prompt_id) is None
            ):
                status.record_processed(ContentType.PROMPT)
                status.record_failure(ContentType.PROMPT)
                status.add_error("Unable to import Prompt item.")
                logger.error(
                    "ChatbookImporter._import_prompts: Prompt import failed "
                    "item=invalid category=shape"
                )
            else:
                valid_prompt_ids.append(prompt_id)
        if not valid_prompt_ids:
            return

        try:
            db = own_database(PromptsDatabase(db_path, "chatbook_importer"))
        except Exception:
            for prompt_id in valid_prompt_ids:
                status.record_processed(ContentType.PROMPT)
                status.record_failure(ContentType.PROMPT)
                status.add_error("Unable to import Prompt item.")
                logger.error(
                    "ChatbookImporter._import_prompts: Prompt import failed "
                    "item={} category=database",
                    prompt_id,
                )
            return
        prompts_dir = extract_dir / "content" / "prompts"

        for prompt_id in valid_prompt_ids:
            status.record_processed(ContentType.PROMPT)

            try:
                # Find prompt file
                prompt_file = prompts_dir / f"prompt_{prompt_id}.json"
                if not prompt_file.exists():
                    status.add_error("Unable to import Prompt item.")
                    status.record_failure(ContentType.PROMPT)
                    logger.error(
                        "ChatbookImporter._import_prompts: Prompt import failed "
                        "item={} category=missing",
                        prompt_id,
                    )
                    continue

                with open(prompt_file, "r", encoding="utf-8") as f:
                    prompt_data = json.load(f)
                decoded = decode_chatbook_prompt_record(prompt_data)

                prompt_name = decoded["name"]
                if prefix_imported:
                    prompt_name = f"[Imported] {prompt_name}"

                result = db.add_prompt(
                    name=prompt_name,
                    author=decoded["author"],
                    details=decoded["details"],
                    system_prompt=decoded["system_prompt"],
                    user_prompt=decoded["user_prompt"],
                    keywords=decoded["keywords"],
                    # REPLACE updates a same-named prompt in place (TASK-38594).
                    overwrite=conflict_resolution == ConflictResolution.REPLACE,
                    prompt_format=decoded["prompt_format"],
                    prompt_schema_version=decoded["prompt_schema_version"],
                    prompt_definition=decoded["prompt_definition"],
                    artifact_type=decoded["artifact_type"],
                )
                new_prompt_id = result[0] if result else None

                if new_prompt_id:
                    status.record_success(ContentType.PROMPT)
                    logger.debug(
                        "ChatbookImporter._import_prompts: Prompt imported "
                        "item={} category=success",
                        prompt_id,
                    )
                else:
                    status.record_failure(ContentType.PROMPT)
                    status.add_error("Unable to import Prompt item.")
                    logger.error(
                        "ChatbookImporter._import_prompts: Prompt import failed "
                        "item={} category=database",
                        prompt_id,
                    )

            except Exception as exc:
                status.record_failure(ContentType.PROMPT)
                status.add_error("Unable to import Prompt item.")
                category = (
                    exc.category
                    if isinstance(exc, PromptChatbookRecordError)
                    else "read"
                    if isinstance(exc, (OSError, json.JSONDecodeError))
                    else "database"
                )
                logger.error(
                    "ChatbookImporter._import_prompts: Prompt import failed "
                    "item={} category={}",
                    prompt_id,
                    category,
                )
        db.close_connection()

    @content_call(_content_sources)
    def _import_media(
        self,
        extract_dir: Path,
        manifest: ChatbookManifest,
        media_ids: List[str],
        conflict_resolution: ConflictResolution,
        status: ImportStatus,
    ) -> None:
        """Import media items."""
        db_path = self.db_paths.get("Media")
        if not db_path:
            status.add_error("Media database path not configured")
            return

        db = own_database(MediaDatabase(db_path, "chatbook_importer"))
        media_dir = extract_dir / "content" / "media"
        metadata_dir = media_dir / "metadata"

        for media_id in media_ids:
            status.record_processed(ContentType.MEDIA)

            try:
                # Find media metadata file (the id is bundle text; TASK-46457)
                metadata_file = self._bundle_item_file_path(
                    extract_dir, metadata_dir, f"media_{media_id}.json"
                )
                if not metadata_file.is_file():
                    status.add_warning(
                        f"Media metadata file not found: {metadata_file.name}"
                    )
                    status.record_failure(ContentType.MEDIA)
                    continue

                # Load media metadata
                with open(metadata_file, "r", encoding="utf-8") as f:
                    media_data = json.load(f)

                # Check for existing media with same title and URL
                title = media_data.get("title", "Untitled")
                url = media_data.get("url")

                # Check if media already exists by URL
                existing = None
                if url:
                    existing = db.get_media_by_url(url)

                if existing:
                    # Handle conflict
                    if conflict_resolution == ConflictResolution.SKIP:
                        status.record_skipped(ContentType.MEDIA)
                        logger.debug(f"Skipped existing media: {title}")
                        continue
                    elif conflict_resolution == ConflictResolution.RENAME:
                        title = self._generate_unique_media_title(title, db)

                # Load content if available
                content = ""
                content_file = self._bundle_item_file_path(
                    extract_dir, media_dir, f"media_{media_id}.txt"
                )
                if content_file.is_file():
                    with open(content_file, "r", encoding="utf-8") as f:
                        content = f.read()

                # Prepare media data for import
                keywords_raw = media_data.get("metadata", {}).get("media_keywords", "")
                if isinstance(keywords_raw, str):
                    keywords = [
                        word.strip() for word in keywords_raw.split(",") if word.strip()
                    ]
                elif isinstance(keywords_raw, (list, tuple)):
                    keywords = [
                        str(word).strip() for word in keywords_raw if str(word).strip()
                    ]
                else:
                    # Any other (non-str, non-sequence) shape -- e.g. a stray
                    # int/dict from a malformed manifest -- yields no keywords
                    # rather than crashing the whole import.
                    keywords = []

                # Add media to database. NOTE: this call previously used
                # three parameter names that do not exist on
                # ``MediaDatabase.add_media_with_keywords`` (``media_keywords``
                # instead of ``keywords``, ``summary`` instead of
                # ``analysis_content``) -- both raised ``TypeError`` for
                # every media import -- and treated its return value as a
                # bare id when it is actually a
                # ``(media_id, message, status)`` tuple, so even a fixed
                # call would have miscounted every import as successful.
                try:
                    new_media_id, _add_message, _add_status = (
                        db.add_media_with_keywords(
                            url=url,
                            title=title,
                            media_type=media_data.get("media_type"),
                            content=content or media_data.get("content", ""),
                            keywords=keywords,
                            prompt=media_data.get("metadata", {}).get("prompt"),
                            analysis_content=media_data.get("metadata", {}).get(
                                "summary"
                            ),
                            transcription_model=media_data.get("metadata", {}).get(
                                "transcription_model"
                            ),
                            transcription_provenance=media_data.get("metadata", {}).get(
                                "transcription_provenance"
                            ),
                            author=media_data.get("author"),
                            ingestion_date=media_data.get("metadata", {}).get(
                                "ingestion_date"
                            ),
                            # REPLACE updates the media row with this URL in
                            # place (TASK-38594).
                            overwrite=conflict_resolution
                            == ConflictResolution.REPLACE,
                        )
                    )

                    if new_media_id:
                        status.record_success(ContentType.MEDIA)
                        logger.debug(f"Imported media: {title}")
                    else:
                        status.record_failure(ContentType.MEDIA)
                        status.add_error(f"Failed to create media: {title}")

                except Exception as e:
                    status.record_failure(ContentType.MEDIA)
                    status.add_error(
                        f"Database error importing media '{title}': {str(e)}"
                    )

            except Exception as e:
                status.record_failure(ContentType.MEDIA)
                status.add_error(
                    f"Error importing media {bounded_item_id(media_id)}: "
                    f"{_bounded_error_text(e)}"
                )
                logger.error(f"Error importing media {media_id}: {e}")

    # Mirrors ChatbookCreator._KEPT_SCRIPTS_EXPORT_PAGE_SIZE, but this read is
    # only used to de-duplicate scripts with no `source_script_id` against
    # rows already present in the *target* DB (see the match loop below), not
    # to enumerate every script for export -- a single page is intentional
    # here, unlike the paginated export path.
    _KEPT_SCRIPTS_IMPORT_LIMIT = 1000

    @staticmethod
    def _kept_dt_key(value: Any) -> Any:
        """Normalize a kept-row datetime-ish value for equality comparison.

        The importer's `payload` values are always ISO strings (JSON has no
        datetime type); a freshly-queried `existing` row's `DATETIME`
        columns come back as real `datetime` objects (the connection's
        registered converter). Rendering both sides through `.isoformat()`
        (when present) lets the two representations compare equal.
        """
        if value is None:
            return None
        if hasattr(value, "isoformat"):
            return value.isoformat()
        return value

    @classmethod
    def _kept_briefing_content_matches(
        cls, existing: Mapping[str, Any], payload: Mapping[str, Any]
    ) -> bool:
        """True if a locally-existing kept briefing is byte-identical to an
        incoming one sharing the same `source_briefing_id` (already-present,
        safe to skip silently) vs. genuinely different content (a conflict
        that must never be silently overwritten).

        `kept_at` is deliberately excluded from this comparison: it is
        provenance of *when* the briefing was kept, not part of the
        briefing's content, so the same artifact kept at different moments
        (e.g. re-exported from a second device) must still compare equal
        and skip as already-present rather than spuriously conflict.
        """
        plain_fields = (
            "watchlist_name",
            "body_markdown",
            "covers_through_item_id",
            "selection_mode",
            "model_used",
            "item_count",
            "featured_count",
            "overflow_count",
            "origin",
        )
        if any(existing.get(f) != payload.get(f) for f in plain_fields):
            return False
        dt_fields = ("covers_from_ts", "original_created_at")
        return all(
            cls._kept_dt_key(existing.get(f)) == cls._kept_dt_key(payload.get(f))
            for f in dt_fields
        )

    @classmethod
    def _kept_script_content_matches(
        cls, existing: Mapping[str, Any], payload: Mapping[str, Any]
    ) -> bool:
        """Same byte-identity check as `_kept_briefing_content_matches`, for
        one kept script.

        `kept_at` is deliberately excluded here too, for the same reason:
        it is provenance of the keeping, not content, so a script kept at
        different moments must still skip as already-present rather than
        spam a conflict.
        """
        plain_fields = (
            "preset_name",
            "roster_snapshot_json",
            "turns_json",
            "model_used",
        )
        if any(existing.get(f) != payload.get(f) for f in plain_fields):
            return False
        return cls._kept_dt_key(
            existing.get("original_created_at")
        ) == cls._kept_dt_key(payload.get("original_created_at"))

    @staticmethod
    def _kept_briefing_file_path(
        extract_dir: Path,
        kept_dir: Path,
        manifest: ChatbookManifest,
        kept_id: str,
    ) -> Path:
        for item in manifest.content_items:
            if (
                item.id == kept_id
                and item.type == ContentType.KEPT_BRIEFING
                and item.file_path
            ):
                return ChatbookImporter._safe_manifest_relative_path(
                    extract_dir, item.file_path
                )
        return ChatbookImporter._bundle_item_file_path(
            extract_dir, kept_dir, f"kept_briefing_{kept_id}.json"
        )

    @content_call(_content_sources)
    def _import_kept_briefings(
        self,
        extract_dir: Path,
        manifest: ChatbookManifest,
        kept_briefing_ids: List[str],
        status: ImportStatus,
    ) -> None:
        """Import kept briefings and their kept scripts (task-1870).

        Policy: `source_briefing_id` is a device-local Subscriptions_DB id,
        so a cross-device import can collide with a *different* local kept
        briefing that happens to share the same source id. Rather than
        force this through the display-name-keyed ask/skip/rename/replace
        machinery in `ConflictResolver` (built for conversations/notes/
        characters, not a UNIQUE-source-id-keyed idempotent artifact), this
        mirrors the "raced keep" handling the keep service itself already
        uses (`Subscriptions/briefing_keep.py` -- see the kept-briefings
        design doc's delivery notes): try the insert; if `create_kept_
        briefing` raises `ConflictError` because a row for this source id
        already exists, fall back to the existing row -- silently if its
        content is byte-identical (an ordinary idempotent re-import), with
        an honest warning if it differs (a genuine conflict; the existing
        row is never overwritten). Kept scripts ride under the (possibly
        pre-existing) parent under the same policy, except NULL-source
        scripts (cast directly from a kept briefing, no subscriptions-side
        source) are deduped by content match within the parent instead,
        since NULL carries no identity of its own.
        """
        db_path = self.db_paths.get("ChaChaNotes")
        if not db_path:
            logger.error(
                "ChatbookImporter._import_kept_briefings: ChaChaNotes database path not configured"
            )
            status.add_error("ChaChaNotes database path not configured")
            return

        db = own_database(CharactersRAGDB(
            db_path,
            "chatbook_importer",
            console_library_migration_seed=load_console_library_migration_seed(),
        ))
        kept_dir = extract_dir / "content" / "kept_briefings"

        for kept_id in kept_briefing_ids:
            status.record_processed(ContentType.KEPT_BRIEFING)
            try:
                kept_file = self._kept_briefing_file_path(
                    extract_dir, kept_dir, manifest, kept_id
                )
                if not kept_file.is_file():
                    status.add_warning(
                        "Kept briefing file not found: "
                        f"{bounded_item_id(kept_file.name)}"
                    )
                    status.record_failure(ContentType.KEPT_BRIEFING)
                    continue

                with open(kept_file, "r", encoding="utf-8") as f:
                    payload = json.load(f)

                source_briefing_id = payload["source_briefing_id"]

                newly_inserted = False
                conflict = False
                target_kept_id: Optional[int] = None
                try:
                    target_kept_id = db.create_kept_briefing(
                        source_briefing_id=source_briefing_id,
                        watchlist_name=payload.get("watchlist_name"),
                        body_markdown=payload["body_markdown"],
                        covers_through_item_id=payload.get("covers_through_item_id"),
                        covers_from_ts=payload.get("covers_from_ts"),
                        selection_mode=payload.get("selection_mode"),
                        model_used=payload.get("model_used"),
                        item_count=payload.get("item_count", 0),
                        featured_count=payload.get("featured_count", 0),
                        overflow_count=payload.get("overflow_count", 0),
                        origin=payload.get("origin", "manual"),
                        original_created_at=payload.get("original_created_at"),
                        kept_at=payload.get("kept_at"),
                    )
                    newly_inserted = True
                except ConflictError:
                    existing = db.get_kept_briefing_by_source(source_briefing_id)
                    if existing is None:
                        # Lost a race with another writer between the
                        # failed insert and this read -- a hard failure
                        # rather than a guess.
                        status.record_failure(ContentType.KEPT_BRIEFING)
                        status.add_error(
                            "Kept briefing conflict for "
                            f"source_briefing_id={source_briefing_id} could not "
                            "be resolved (row vanished mid-import)."
                        )
                        continue
                    target_kept_id = existing["id"]
                    if not self._kept_briefing_content_matches(existing, payload):
                        conflict = True

                # Count the briefing's own outcome now, before touching its
                # kept scripts: the row is already durably present (either
                # freshly inserted, or an existing row we deliberately left
                # alone), so a script-level failure below must not turn an
                # already-successful briefing insert into a false "failed"
                # count (task-1870 fix-wave F5 -- see the per-item try
                # around `_import_kept_scripts`).
                if newly_inserted:
                    status.record_success(ContentType.KEPT_BRIEFING)
                else:
                    status.record_skipped(ContentType.KEPT_BRIEFING)
                    if conflict:
                        status.add_warning(
                            "Kept briefing conflict: source_briefing_id="
                            f"{source_briefing_id} already exists locally with "
                            "different content; the existing kept briefing "
                            "and its kept script(s) were not modified."
                        )

                if conflict:
                    # Refuse the whole incoming item as a unit -- parent AND
                    # children. `target_kept_id` here is the *unrelated*
                    # local briefing that merely happens to share the same
                    # source id, so importing the incoming scripts under it
                    # would graft someone else's cast history onto the
                    # user's own briefing while the warning above claims
                    # nothing was touched (task-1870 fix-wave F1). The
                    # byte-identical (non-conflict) branch above is
                    # unaffected -- scripts still import additively there,
                    # which is the ordinary re-keep/idempotent-import path.
                    logger.debug(
                        "ChatbookImporter._import_kept_briefings: kept briefing "
                        f"source_briefing_id={source_briefing_id} conflicts with "
                        "an existing local row; its kept scripts were not imported."
                    )
                    continue

                try:
                    scripts_inserted, scripts_present, scripts_conflicted = (
                        self._import_kept_scripts(
                            db, target_kept_id, payload.get("scripts") or []
                        )
                    )
                except Exception as script_exc:
                    # The briefing itself is already counted above and is
                    # durably in the DB -- an honest report says so, and
                    # names the script failure as a warning instead of
                    # reporting the whole item as failed (task-1870
                    # fix-wave F5).
                    status.add_warning(
                        f"Kept briefing (source_briefing_id={source_briefing_id}): "
                        f"kept scripts could not be imported: {script_exc}"
                    )
                    logger.opt(exception=True).error(
                        "ChatbookImporter._import_kept_briefings: Error importing "
                        "kept scripts for source_briefing_id={}",
                        source_briefing_id,
                    )
                    continue

                if scripts_conflicted:
                    status.add_warning(
                        f"Kept briefing (source_briefing_id={source_briefing_id}): "
                        f"{scripts_conflicted} kept script(s) already present "
                        "locally with different content and were not modified."
                    )
                logger.debug(
                    "ChatbookImporter._import_kept_briefings: kept briefing "
                    f"source_briefing_id={source_briefing_id} "
                    f"({'inserted' if newly_inserted else 'already present'}); "
                    f"scripts inserted={scripts_inserted} present={scripts_present} "
                    f"conflicted={scripts_conflicted}"
                )

            except Exception as e:
                status.record_failure(ContentType.KEPT_BRIEFING)
                status.add_error(
                    f"Error importing kept briefing {bounded_item_id(kept_id)}: "
                    f"{_bounded_error_text(e)}"
                )
                logger.opt(exception=True).error(
                    "ChatbookImporter._import_kept_briefings: Error importing kept briefing {}",
                    kept_id,
                )

    def _import_kept_scripts(
        self,
        db: CharactersRAGDB,
        kept_briefing_id: int,
        script_payloads: List[Dict[str, Any]],
    ) -> Tuple[int, int, int]:
        """Import one kept briefing's kept scripts under its (possibly
        pre-existing) parent.

        Returns (inserted, already_present, conflicted) counts. These are
        deliberately kept out of `ImportStatus`'s top-level counters --
        scripts are not independently selectable content items, so they
        would inflate the "X/Y items" accounting beyond the selected kept
        briefing count; the caller surfaces conflicts via a warning and logs
        the full breakdown instead.
        """
        inserted = 0
        already_present = 0
        conflicted = 0
        # Lazily fetched, and only for NULL-source scripts: the DB state for
        # this kept briefing *before* this call touches it. A matched
        # candidate is popped out of this pool (not merely flagged) so each
        # pre-existing row can satisfy at most one incoming script -- two
        # incoming scripts with genuinely identical content (legal: NULLs
        # are mutually distinct) still both insert if only one matching row
        # pre-existed, while re-importing the same chatbook twice matches
        # one-for-one and adds nothing. Rows inserted earlier in *this same*
        # loop are deliberately never added to the pool, so a source export
        # that legitimately contains two distinct byte-identical scripts
        # still round-trips as two rows, not one.
        existing_scripts: Optional[List[Dict[str, Any]]] = None

        for script_payload in script_payloads:
            source_script_id = script_payload.get("source_script_id")
            preset_name = script_payload.get("preset_name", "")
            roster_snapshot_json = script_payload.get("roster_snapshot_json", "{}")
            turns_json = script_payload.get("turns_json", "[]")
            model_used = script_payload.get("model_used")
            original_created_at = script_payload.get("original_created_at")
            kept_at = script_payload.get("kept_at")

            if source_script_id is not None:
                try:
                    db.create_kept_script(
                        kept_briefing_id,
                        source_script_id=source_script_id,
                        preset_name=preset_name,
                        roster_snapshot_json=roster_snapshot_json,
                        turns_json=turns_json,
                        model_used=model_used,
                        original_created_at=original_created_at,
                        kept_at=kept_at,
                    )
                    inserted += 1
                except ConflictError:
                    existing = db.get_kept_script_by_source(source_script_id)
                    if existing is not None and self._kept_script_content_matches(
                        existing, script_payload
                    ):
                        already_present += 1
                    else:
                        conflicted += 1
                continue

            if existing_scripts is None:
                existing_scripts = db.list_kept_scripts(
                    kept_briefing_id, limit=self._KEPT_SCRIPTS_IMPORT_LIMIT
                )
            match_index = next(
                (
                    idx
                    for idx, row in enumerate(existing_scripts)
                    if row.get("source_script_id") is None
                    and self._kept_script_content_matches(row, script_payload)
                ),
                None,
            )
            if match_index is not None:
                existing_scripts.pop(match_index)
                already_present += 1
                continue

            db.create_kept_script(
                kept_briefing_id,
                source_script_id=None,
                preset_name=preset_name,
                roster_snapshot_json=roster_snapshot_json,
                turns_json=turns_json,
                model_used=model_used,
                original_created_at=original_created_at,
                kept_at=kept_at,
            )
            inserted += 1

        return inserted, already_present, conflicted

    def _generate_unique_media_title(self, base_title: str, db: MediaDatabase) -> str:
        """Generate a unique media title."""
        counter = 1
        new_title = f"{base_title} ({counter})"
        # MediaDatabase doesn't have a get_by_title method, so we'll just append a counter
        # This is fine since media is primarily identified by URL
        return new_title

    def _generate_unique_name(self, base_name: str, db: CharactersRAGDB) -> str:
        """Generate a unique conversation name."""
        counter = 1
        while True:
            new_name = f"{base_name} ({counter})"
            # Check if any conversations exist with this name
            if not db.get_conversation_by_name(new_name, archive_scope="all"):
                return new_name
            counter += 1

    def _generate_unique_note_title(self, base_title: str, db: CharactersRAGDB) -> str:
        """Generate a unique note title."""
        counter = 1
        while True:
            new_title = f"{base_title} ({counter})"
            if not db.get_note_by_title(new_title):
                return new_title
            counter += 1

    def _generate_unique_character_name(
        self, base_name: str, db: CharactersRAGDB
    ) -> str:
        """Generate a unique character name."""
        counter = 1
        while True:
            new_name = f"{base_name} ({counter})"
            if not db.get_character_card_by_name(new_name):
                return new_name
            counter += 1
