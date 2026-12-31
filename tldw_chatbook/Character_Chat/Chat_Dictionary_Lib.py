# Chat_Dictionary_Lib.py
# Description: Library for managing Chat Dictionaries - keyword/pattern-based text replacement system
#
# Imports
import json
import logging
import random
import re
import sqlite3
import threading
import warnings
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Tuple, Set, Sequence
from loguru import logger

# Local Imports
from ..Backup_Recovery import dictionary_file_participants as _dictionary_files
from .world_info_regex import validate_regex_pattern
from .world_book_manager import (
    _bump_store_generation,
    _cache_store_generation,
    _store_generation,
)
from ..Utils.input_validation import validate_text_input
from ..Utils.path_validation import validate_path
from ..DB.ChaChaNotes_DB import CharactersRAGDB, InputError, ConflictError
from ..Metrics.metrics import log_counter

#
#######################################################################################################################
#
# Chat Dictionary Classes and Functions

# Attribute name for the per-db store-generation cell (ADR-221, dictionary
# half). The cell lives on the CharactersRAGDB instance — not on any service —
# because the send path (``_resolve_active_dictionaries``) holds only the raw
# db handle and constructs no service; a per-service counter would be
# invisible across sends and could never invalidate anything.
_CHAT_DICTIONARY_GENERATION_ATTR = "_chat_dictionary_store_generation_cell"
_CHAT_DICTIONARY_PENDING_NATIVE_ATTR = "_chat_dictionary_pending_native_generations"


def dictionary_store_generation(db: Any) -> int:
    """Monotonic dictionary-store generation for ``db``; 0 until the first
    committed write (ADR-221). Every dictionary mutation — row writes in
    this module, conversation attachments and character embedded-snapshot
    writes in ``LocalChatDictionaryService`` — bumps the shared counter
    after managed commit; borrowed native completion conservatively ages it."""
    return _store_generation(
        db, _CHAT_DICTIONARY_GENERATION_ATTR, _CHAT_DICTIONARY_PENDING_NATIVE_ATTR
    )


def _bump_generation(db: Any) -> None:
    """Record that this store's chat-dictionary content or attachments changed."""
    _bump_store_generation(
        db, _CHAT_DICTIONARY_GENERATION_ATTR, _CHAT_DICTIONARY_PENDING_NATIVE_ATTR
    )


# --- Resolved-bundle cache (ADR-221, dictionary half) -----------------------
#
# Bounded LRU: at most this many conversations keep a cached resolved bundle
# (ADR-221). Memory is bounded by 8 x the active dictionary set. The cache
# stores ONLY the resolved rows -- the two consumers (the send-path collect
# and the summarize read model) read exactly those, nothing else.

_DICTIONARY_BUNDLE_CACHE_MAX_CONVERSATIONS = 8


class _DictionaryBundleCacheEntry:
    """One cached cold start (ADR-221). Never holds the db object itself --
    only a weakref, so a re-opened database never inherits another
    connection's bundle."""

    __slots__ = ("generation", "db_ref", "rows")

    def __init__(
        self, generation: int, db_ref: weakref.ref, rows: List[Dict[str, Any]]
    ) -> None:
        self.generation = generation
        self.db_ref = db_ref
        self.rows = rows


# Module-level because the send path reaches this library as free functions
# from asyncio.to_thread workers (Console) and Textual workers -- lock-guarded,
# with the lock held only for dict access, never during the DB fetch or build.
_dictionary_bundle_cache: "OrderedDict[Tuple[Any, ...], _DictionaryBundleCacheEntry]" = (
    OrderedDict()
)
_dictionary_bundle_cache_lock = threading.Lock()


def _clear_dictionary_bundle_cache() -> None:
    """Drop every cached bundle (test seam; the cache is otherwise
    self-invalidating via the store generation)."""
    with _dictionary_bundle_cache_lock:
        _dictionary_bundle_cache.clear()


def _bundle_cache_key(conversation_id: Any, char_data: Any) -> Optional[Tuple[Any, ...]]:
    character_id = char_data.get("id") if isinstance(char_data, dict) else None
    version = char_data.get("version") if isinstance(char_data, dict) else None
    if not isinstance(version, int):
        version = None
    if isinstance(char_data, dict) and char_data.get("extensions") and version is None:
        # Imported/ad-hoc cards without a revision have no safe reuse token.
        return None
    return (str(conversation_id), character_id, version)


def _bundle_cache_get(
    db: Any, key: Tuple[Any, ...], generation: int
) -> Optional[List[Dict[str, Any]]]:
    try:
        with _dictionary_bundle_cache_lock:
            entry = _dictionary_bundle_cache.get(key)
            if entry is None:
                return None
            if entry.generation != generation or entry.db_ref() is not db:
                # Store mutated (or the db object changed): stale by contract.
                del _dictionary_bundle_cache[key]
                return None
            _dictionary_bundle_cache.move_to_end(key)  # LRU touch
            return entry.rows
    except Exception:
        return None


def _bundle_cache_put(
    db: Any, key: Tuple[Any, ...], generation: int, rows: List[Dict[str, Any]]
) -> None:
    try:
        entry = _DictionaryBundleCacheEntry(generation, weakref.ref(db), rows)
    except TypeError:  # db does not support weak references
        return
    with _dictionary_bundle_cache_lock:
        _dictionary_bundle_cache[key] = entry
        _dictionary_bundle_cache.move_to_end(key)
        while (
            len(_dictionary_bundle_cache) > _DICTIONARY_BUNDLE_CACHE_MAX_CONVERSATIONS
        ):
            _dictionary_bundle_cache.popitem(last=False)


def _default_dictionary_import_directory() -> Path:
    """Return the active profile directory for default dictionary imports."""
    from ..config import get_cli_config_path

    return get_cli_config_path().parent


def _clean_dictionary_text(
    value: Optional[str],
    *,
    field_name: str,
    max_length: int,
    required: bool = False,
) -> str:
    text = "" if value is None else str(value).strip()
    if required and not text:
        raise InputError(f"{field_name} cannot be empty")
    if not validate_text_input(text, max_length=max_length):
        raise InputError(f"{field_name} is invalid or too long")
    return text


def _ensure_chat_dictionaries_fts_update_trigger(conn) -> None:
    conn.execute("DROP TRIGGER IF EXISTS chat_dictionaries_au")
    conn.execute(
        """
        CREATE TRIGGER chat_dictionaries_au
        AFTER UPDATE ON chat_dictionaries BEGIN
          INSERT INTO chat_dictionaries_fts(chat_dictionaries_fts, rowid, name, description, content)
          SELECT 'delete', OLD.id, OLD.name, OLD.description, OLD.content
          WHERE OLD.deleted = 0;

          INSERT INTO chat_dictionaries_fts(rowid, name, description, content)
          SELECT NEW.id, NEW.name, NEW.description, NEW.content
          WHERE NEW.deleted = 0;
        END;
        """
    )


class TokenBudgetExceededWarning(Warning):
    """Custom warning for token budget issues"""

    pass


def _coerce_int(value: Any, default: int = 0) -> int:
    """Best-effort int coercion for loosely-typed entry fields.

    Args:
        value: Raw value from a payload or persisted JSON.
        default: Fallback when the value is missing or malformed.

    Returns:
        The coerced int, or ``default`` on None/non-numeric input.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


_FALSY_STRINGS = {"false", "0", "no", "off", ""}
_TRUTHY_STRINGS = {"true", "1", "yes", "on"}


def _coerce_bool(value: Any, default: bool) -> bool:
    """Best-effort bool coercion that treats quoted booleans honestly.

    Args:
        value: Raw value from a payload or persisted JSON.
        default: Fallback for None or unrecognized strings.

    Returns:
        ``value`` itself for real bools; a case-insensitive allowlist parse
        for strings ("false"/"0"/"no"/"off" are False); ``default`` for None
        or unrecognized strings; ``bool(value)`` otherwise.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUTHY_STRINGS:
            return True
        if lowered in _FALSY_STRINGS:
            return False
        return default
    return bool(value)


@lru_cache(maxsize=4096)
def _compiled_whole_word(key: str, flags: int) -> re.Pattern:
    """Compile the whole-word literal pattern ``\\b<key>\\b`` once (ADR-221).

    Shared by :func:`match_whole_words` and :func:`apply_replacement_once` --
    previously both rebuilt this pattern per entry per send (and per
    replacement iteration), thrashing ``re``'s 512-slot internal cache on
    dictionaries with many distinct literal keys. Module-level LRU bound of
    4096 distinct ``(key, flags)`` pairs, mirroring the world-info key cache.
    """
    return re.compile(rf"\b{re.escape(key)}\b", flags)


class ChatDictionary:
    def __init__(
        self,
        key: str,
        content: str,
        probability: int = 100,
        group: Optional[str] = None,
        timed_effects: Optional[Dict[str, int]] = None,
        max_replacements: int = 1,
        enabled: bool = True,
        case_sensitive: bool = False,
        priority: int = 0,
    ):
        """Initialize a single chat-dictionary entry.

        Args:
            key: The raw match key. A ``/pattern/flags`` form is compiled as
                a regex; any other string is treated as a literal match key.
            content: The replacement text substituted in for a match.
            probability: Percent chance (0-100) that a match actually fires.
            group: Optional group name used for mutually-exclusive
                group-scoring between entries.
            timed_effects: Optional ``{"sticky": int, "cooldown": int,
                "delay": int}`` mapping; defaults to all-zero effects.
            max_replacements: Maximum number of replacements to apply per
                invocation.
            enabled: Whether the entry participates in matching. Loosely
                typed values (e.g. ``"false"``) are coerced honestly instead
                of via truthy-string ``bool()``.
            case_sensitive: Whether literal-key matching is case sensitive.
                Ignored for regex keys, whose case handling comes from the
                pattern's own flags. Loosely typed values are coerced the
                same way as ``enabled``.
            priority: Tie-breaker used for group scoring, token-budget
                survival, and application order (higher wins). Malformed
                values fall back to ``0`` instead of raising.
        """
        self.raw_key = key  # Store the original key string
        self.content = content
        self._is_regex = False
        self.key_pattern_str = ""  # Store pattern string for regex for debugging
        self.key_flags = 0  # Store flags for regex for debugging
        # Compiled match key (re.Pattern) or literal string -- built lazily on
        # first access (ADR-221): constructing entries for save/round-trip
        # paths never pays the regex-validation + compile cost; with the
        # bundle cache keeping instances alive across sends, it is paid once
        # per entry per generation, not per send.
        self._compiled_key: Optional[Union[re.Pattern, str]] = None
        # Cheap slash-form classification runs eagerly: key_flags/
        # key_pattern_str are read without matching (debugging, round-trips).
        # Whether the key is *successfully* a regex stays lazy (see the
        # ``is_regex`` property) because it is only knowable after the
        # validation+compile that ``key`` defers.
        self._classify_key(key)

        self.probability = probability
        self.group = group
        self.timed_effects = timed_effects or {"sticky": 0, "cooldown": 0, "delay": 0}
        self.last_triggered: Optional[datetime] = None
        self.max_replacements = max_replacements
        self.enabled = _coerce_bool(enabled, True)
        self.case_sensitive = _coerce_bool(case_sensitive, False)
        self.priority = _coerce_int(priority, 0)

    @property
    def is_regex(self) -> bool:
        """Whether the key is (successfully) a compiled regex.

        Reflects the POST-validation state, exactly as the eager build did:
        reading it materializes :attr:`key`, so a ``/regex/`` key that fails
        the ReDoS/syntax screen reads ``False`` (downgraded to a literal).
        The send path never reads this attribute (it dispatches on
        ``isinstance(key, re.Pattern)``), so its laziness never costs a send.
        """
        _ = self.key  # materialize the compiled state (idempotent)
        return self._is_regex

    @property
    def key(self) -> Union[re.Pattern, str]:
        """The match key: a compiled ``re.Pattern`` for ``/regex/`` keys, the
        raw string for literal keys.

        Lazily compiled exactly once per entry instance via
        :meth:`_compile_key_internal` (ADR-221): regex validation and
        ``re.compile`` run on first use, then the result is stored on this
        instance and reused -- across sends while the bundle cache keeps the
        instance alive, and for every ``max_replacements`` iteration.
        """
        if self._compiled_key is None:
            self._compiled_key = self._compile_key_internal(self.raw_key)
        return self._compiled_key

    def _classify_key(self, key_str: str) -> None:
        """Detect the ``/pattern/flags`` form (cheap string operations only).

        Sets ``_is_regex`` / ``key_flags`` / ``key_pattern_str``; idempotent,
        so the lazy compile path can safely re-run it.
        """
        self._is_regex = False  # Reset for this compilation
        self.key_flags = 0
        pattern_to_compile = key_str

        # Check for /pattern/flags format
        # Regex to capture pattern and flags: r^/(.+)/([ismx]*)$
        # Using string methods for simplicity here:
        if key_str.startswith("/") and len(key_str) > 1:
            last_slash_idx = key_str.rfind("/")
            if last_slash_idx > 0:  # Found a second slash, potential flags
                pattern_to_compile = key_str[1:last_slash_idx]
                flag_chars = key_str[last_slash_idx + 1 :]
                if "i" in flag_chars:
                    self.key_flags |= re.IGNORECASE
                if "m" in flag_chars:
                    self.key_flags |= re.MULTILINE
                if "s" in flag_chars:
                    self.key_flags |= re.DOTALL
                # Add other common flags if needed (e.g., 'x' for VERBOSE, 'u' for UNICODE automatically on in Py3)
                self._is_regex = True
            elif (
                key_str.endswith("/") and len(key_str) > 2
            ):  # Only /pattern/, no flags after last /
                pattern_to_compile = key_str[1:-1]
                self._is_regex = True
            # else: it's like "/foo" or just "/" which are not valid regex delimiters here

        self.key_pattern_str = pattern_to_compile  # Store for debugging

    def _compile_key_internal(self, key_str: str) -> Union[re.Pattern, str]:
        self._classify_key(key_str)

        if self._is_regex:
            try:
                # If key_pattern_str is empty after stripping slashes (e.g. "//i"), it's an error
                if not self.key_pattern_str:
                    logging.warning(
                        f"Empty regex pattern from raw key '{self.raw_key}'. Treating as literal."
                    )
                    self._is_regex = False
                    return self.raw_key
                # ReDoS screen -- best-effort, NOT a backstop. A dictionary
                # key is user-supplied (editor, imported file, or DB row) and
                # the compiled pattern is later run with .search()/.subn()
                # against message text on the send path, so a catastrophic
                # pattern hangs the app. This rejects the shapes
                # world_info_regex's module docstring enumerates and lets the
                # residual ones through; Python ``re`` cannot be portably
                # time-bounded, so closing those needs a different matcher,
                # not a longer heuristic. Same fail-closed downgrade
                # world_info_processor applies, and the same one this function
                # already applies to a bad pattern.
                validate_regex_pattern(self.key_pattern_str)
                return re.compile(self.key_pattern_str, self.key_flags)
            except (re.error, ValueError) as e:
                logging.warning(
                    f"Invalid regex '{self.key_pattern_str}' with flags '{self.key_flags}' (from raw key '{self.raw_key}'): {e}. "
                    f"Treating as literal string."
                )
                self._is_regex = False  # Fallback
                return self.raw_key  # Return the original key string on error
        else:  # Not a /regex/ or /regex/flags pattern, treat as plain string
            return key_str  # Return the original string

    def matches(self, text: str) -> bool:
        if self.is_regex and isinstance(self.key, re.Pattern):
            return bool(self.key.search(text))
        elif not self.is_regex and isinstance(self.key, str):
            # For plain string, if you want case-insensitivity by default:
            # return self.key.lower() in text.lower()
            return self.key in text  # Current: case-sensitive plain match
        return False

    def to_dict(self) -> Dict[str, Any]:
        """Convert ChatDictionary instance to a dictionary for database storage.

        Returns:
            A dict with keys ``key``, ``content``, ``probability``, ``group``,
            ``timed_effects``, ``max_replacements``, ``is_regex``, ``enabled``,
            ``case_sensitive``, and ``priority``.
        """
        return {
            "key": self.raw_key,
            "content": self.content,
            "probability": self.probability,
            "group": self.group,
            "timed_effects": self.timed_effects,
            "max_replacements": self.max_replacements,
            "is_regex": self.is_regex,
            "enabled": self.enabled,
            "case_sensitive": self.case_sensitive,
            "priority": self.priority,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatDictionary":
        """Create ChatDictionary instance from dictionary data.

        Args:
            data: A mapping as produced by :meth:`to_dict` (or a legacy
                stored dict missing the newer keys). ``key`` and ``content``
                are required; all other keys are optional and fall back to
                the same defaults as :meth:`__init__`.

        Returns:
            A new :class:`ChatDictionary` built from ``data``.
        """
        return cls(
            key=data["key"],
            content=data["content"],
            probability=data.get("probability", 100),
            group=data.get("group"),
            timed_effects=data.get(
                "timed_effects", {"sticky": 0, "cooldown": 0, "delay": 0}
            ),
            max_replacements=data.get("max_replacements", 1),
            enabled=data.get("enabled", True),
            case_sensitive=data.get("case_sensitive", False),
            priority=data.get("priority", 0),
        )


# File parsing stays inside the admitted parser even on warm post-generation
# reads. Values contain no source handles; each caller receives its own dict.
_PARSED_DICTIONARY_FILE_CACHE: Dict[
    str, Tuple[Tuple[int, int, int, int, int], Dict[str, str]]
] = {}
_parsed_dictionary_file_cache_lock = threading.Lock()


@_dictionary_files.parser
def parse_user_dict_markdown_file(
    file_path: str, base_directory: Optional[str] = None
) -> Dict[str, str]:
    """
    Parses a user-defined dictionary from a markdown-like file.

    The file format supports:
    - Single-line entries: `key: value`
    - Multi-line entries:
      ```
      key: |
      This is a
      multi-line value.
      ---@@@---
      ```
    Keys and single-line values are stripped of leading/trailing whitespace.
    Multi-line values preserve internal whitespace and newlines until the
    terminator `---@@@---` is encountered on its own line (stripped).
    Lines starting with a key pattern override previous multi-line contexts.

    Args:
        file_path: The path to the markdown dictionary file.
        base_directory: Optional base directory to restrict file access to. If None,
                       uses the active config directory.

    Returns:
        A dictionary where keys are strings and values are the corresponding
        content strings. Returns an empty dictionary if the file is not found
        or an error occurs during parsing.
    """
    logger.debug(f"Parsing user dictionary file: {file_path}")

    # Validate the file path to prevent directory traversal
    if base_directory is None:
        base_directory = _default_dictionary_import_directory()

    try:
        validated_path = validate_path(file_path, base_directory)
        logger.debug(f"Validated file path: {validated_path}")
    except ValueError as e:
        logger.error(f"Invalid file path '{file_path}': {e}")
        return {}

    cache_path = str(validated_path)
    try:
        info = validated_path.stat()
    except OSError:
        cache_key = None
    else:
        cache_key = (
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
        )
        with _parsed_dictionary_file_cache_lock:
            cached = _PARSED_DICTIONARY_FILE_CACHE.get(cache_path)
        if cached is not None and cached[0] == cache_key:
            return dict(cached[1])

    replacement_dict: Dict[str, str] = {}
    current_key: Optional[str] = None
    current_value_lines: List[str] = []

    new_key_pattern = re.compile(r"^\s*([^:\n]+?)\s*:(.*)$")
    termination_pattern = re.compile(r"^\s*---@@@---\s*$")

    try:
        with _dictionary_files.opened(validated_path, "r", encoding="utf-8") as file:
            for line_number, line_content_original in enumerate(file, 1):
                line_for_logic = (
                    line_content_original.strip()
                )  # Use for terminator/blank checks

                if termination_pattern.match(line_for_logic):
                    if current_key:
                        replacement_dict[current_key] = "\n".join(
                            current_value_lines
                        ).strip()  # Final strip after join
                        logger.trace(
                            f"L{line_number}: Terminated multi-line for '{current_key}'."
                        )
                        current_key, current_value_lines = None, []
                    continue

                new_key_match = new_key_pattern.match(
                    line_content_original
                )  # Match on original line

                if new_key_match:
                    if (
                        current_key
                    ):  # Finalize previous multi-line key if one was active
                        replacement_dict[current_key] = "\n".join(
                            current_value_lines
                        ).strip()
                        logger.trace(
                            f"L{line_number}: New key, finalized old '{current_key}'."
                        )

                    potential_new_key = new_key_match.group(1).strip()
                    value_part_after_colon = new_key_match.group(
                        2
                    ).strip()  # Strip this part

                    if value_part_after_colon == "|":
                        current_key = potential_new_key
                        current_value_lines = []
                        logger.trace(
                            f"L{line_number}: Starting multi-line for '{current_key}'."
                        )
                    else:
                        replacement_dict[potential_new_key] = value_part_after_colon
                        logger.trace(
                            f"L{line_number}: Parsed single-line key '{potential_new_key}'."
                        )
                        current_key, current_value_lines = None, []  # Reset
                    continue

                if current_key:
                    # For multi-line content, append the line with only its trailing newline removed.
                    # Leading/internal whitespace should be preserved until the final .strip() after .join().
                    current_value_lines.append(line_content_original.rstrip("\n\r"))

            if current_key:  # Finalize any pending multi-line value at EOF
                replacement_dict[current_key] = "\n".join(current_value_lines).strip()
                logger.debug(f"Finalizing last multi-line key '{current_key}' at EOF.")

    except FileNotFoundError:  # ...
        logger.error(f"Chat dictionary file not found: {file_path}")
        return {}
    except Exception as e:  # ...
        logger.opt(exception=True).error(
            f"Error parsing chat dictionary file {file_path}: {e}"
        )
        return {}

    logger.debug(
        f"Finished parsing chat dictionary. Keys: {list(replacement_dict.keys())}"
    )
    if cache_key is not None:
        with _parsed_dictionary_file_cache_lock:
            # Only the current parsed file is retained, even when multiple
            # chat workers race to load different dictionary paths.
            _PARSED_DICTIONARY_FILE_CACHE.clear()
            _PARSED_DICTIONARY_FILE_CACHE[cache_path] = (cache_key, dict(replacement_dict))
    return replacement_dict


VALID_CHAT_DICTIONARY_STRATEGIES: Tuple[str, ...] = (
    "sorted_evenly",
    "list_order",
    "character_lore_first",
    "global_lore_first",
)


def apply_strategy(
    entries: List[ChatDictionary], strategy: str = "sorted_evenly"
) -> List[ChatDictionary]:
    """
    Sorts chat dictionary entries based on a given strategy.

    Strategies:
    - "sorted_evenly": Sorts entries alphabetically by their raw key (stable).
    - "list_order": Preserves stored list order as the tie-breaker.
    - "character_lore_first": Sorts "character" group entries first, preserving list order within each group.
    - "global_lore_first": Sorts "global" group entries first, preserving list order within each group.

    Args:
        entries: A list of `ChatDictionary` objects.
        strategy: The sorting strategy name. Defaults to "sorted_evenly".

    Returns:
        A new list of sorted `ChatDictionary` objects.
    """
    logging.debug(f"Applying strategy: {strategy}")
    if strategy == "sorted_evenly":
        return sorted(
            entries, key=lambda e: str(e.raw_key)
        )  # Ensure raw_key is string for sort
    elif strategy == "list_order":
        return list(entries)
    elif strategy == "character_lore_first":
        return sorted(entries, key=lambda e: e.group != "character")
    elif strategy == "global_lore_first":
        return sorted(entries, key=lambda e: e.group != "global")
    return list(entries)  # Fallback if strategy not recognized


def filter_by_probability(entries: List[ChatDictionary]) -> List[ChatDictionary]:
    """
    Filters a list of ChatDictionary entries based on their probability.

    Each entry has a `probability` attribute (0-100). This function
    includes an entry if a random number between 1 and 100 is less than
    or equal to its probability.

    Args:
        entries: A list of `ChatDictionary` objects.

    Returns:
        A new list containing only the entries that passed the probability check.
    """
    return [entry for entry in entries if random.randint(1, 100) <= entry.probability]


# Group Scoring - Situation where multiple entries are triggered in different groups in a single message
def group_scoring(entries: List[ChatDictionary]) -> List[ChatDictionary]:
    """
    Selects entries based on group scoring rules.

    - Entries without a group (group is None) are all included if matched.
    - For entries within the same named group, only the "best" entry (currently
      defined as the highest-priority entry, with raw-key length breaking ties)
      is selected from that group.

    Args:
        entries: A list of `ChatDictionary` objects that have already matched.

    Returns:
        A new list of selected `ChatDictionary` objects after group scoring.
    """
    logging.debug(f"Group scoring for {len(entries)} entries")
    if not entries:
        return []

    grouped_entries: Dict[Optional[str], List[ChatDictionary]] = {}
    for entry in entries:
        grouped_entries.setdefault(entry.group, []).append(entry)

    selected_entries: List[ChatDictionary] = []
    for group_name, group_entries_list in grouped_entries.items():
        if not group_entries_list:
            continue

        if group_name is None:  # For the default group (None)
            # Add all entries instead of just the "best" one.
            # This allows multiple ungrouped keywords to be processed if they all match.
            selected_entries.extend(group_entries_list)
        else:
            # For named groups, keep the original behavior of selecting the best.
            best_entry_in_group = max(
                group_entries_list,
                key=lambda e: (
                    getattr(e, "priority", 0),
                    len(str(e.raw_key)) if e.raw_key else 0,
                ),
            )
            selected_entries.append(best_entry_in_group)

    logging.debug(f"Selected {len(selected_entries)} entries after group scoring.")
    # Ensure the order is somewhat predictable if multiple entries come from the None group
    # The apply_strategy step later will sort them.
    return selected_entries


def apply_timed_effects(entry: ChatDictionary, current_time: datetime) -> bool:
    """
    Applies timed effects (delay, cooldown) to a ChatDictionary entry.

    - Delay: If `entry.timed_effects["delay"]` is positive, the entry is
      invalid if the time since `last_triggered` (or from epoch if never triggered)
      is less than the delay.
    - Cooldown: If `entry.timed_effects["cooldown"]` is positive, the entry is
      invalid if it was `last_triggered` and the time since then is less than
      the cooldown.

    If the entry is considered valid after checks, its `last_triggered` time is
    updated to `current_time`.

    Args:
        entry: The `ChatDictionary` entry to check.
        current_time: The current `datetime` object.

    Returns:
        True if the entry is valid after timed effect checks, False otherwise.
    """
    logging.debug(
        f"Applying timed effects for entry: {entry.raw_key}"
    )  # Use raw_key for logging
    if entry.timed_effects["delay"] > 0:
        # If never triggered, assume it's valid for delay unless delay is from program start
        # For simplicity, if last_triggered is None, it passes delay check.
        # A more complex interpretation might involve first_seen time.
        # Current logic: delay is from last trigger. If never triggered, passes delay.
        if (
            entry.last_triggered is not None
            and current_time - entry.last_triggered
            < timedelta(seconds=entry.timed_effects["delay"])
        ):
            logging.debug(f"Entry {entry.raw_key} delayed.")
            return False
    if entry.timed_effects["cooldown"] > 0:
        if entry.last_triggered and current_time - entry.last_triggered < timedelta(
            seconds=entry.timed_effects["cooldown"]
        ):
            logging.debug(f"Entry {entry.raw_key} on cooldown.")
            return False

    # If checks pass, update last_triggered (conceptually, this happens if it *would* be used)
    # The actual update of last_triggered for active use is often done after selection.
    # Here, we return true, and `process_user_input` will update `last_triggered` for used entries.
    # For this function's purpose (filtering), we don't update here but assume it would be if selected.
    return True


def calculate_token_usage(entries: List[ChatDictionary]) -> int:
    """
    Calculates the approximate total token usage for a list of ChatDictionary entries.

    Token usage for each entry is estimated by splitting its `content` by spaces.

    Args:
        entries: A list of `ChatDictionary` objects.

    Returns:
        The total approximate token count for all entries' content.
    """
    logging.debug(f"Calculating token usage for {len(entries)} entries")
    return sum(len(entry.content.split()) for entry in entries)


def enforce_token_budget(
    entries: List[ChatDictionary], max_tokens: int
) -> List[ChatDictionary]:
    """
    Filters a list of ChatDictionary entries to fit within a maximum token budget.

    Entries are added to the returned list one by one, accumulating their
    token count, until the `max_tokens` budget is reached. Entries are processed
    in their given order.

    Args:
        entries: A list of `ChatDictionary` objects, typically already sorted by priority/strategy.
        max_tokens: The maximum allowed total tokens for the content of selected entries.

    Returns:
        A new list of `ChatDictionary` objects whose combined content token count
        does not exceed `max_tokens`.
    """
    total_tokens = 0
    valid_entries = []
    for entry in entries:
        tokens = len(entry.content.split())
        if total_tokens + tokens <= max_tokens:
            valid_entries.append(entry)
            total_tokens += tokens
        else:
            logging.debug(
                f"Token budget exceeded with entry {entry.raw_key}. Total tokens: {total_tokens + tokens}, Max: {max_tokens}"
            )
            break  # Stop adding entries once budget is full
    return valid_entries


def match_whole_words(entries: List[ChatDictionary], text: str) -> List[ChatDictionary]:
    """
    Filters entries by matching their keys against text, ensuring whole word matches for string keys.

    - If an entry's key is a compiled regex, `re.search()` is used.
    - If an entry's key is a plain string, it's matched as a whole word
      (using `\\b` word boundaries) case per entry.case_sensitive.

    Args:
        entries: A list of `ChatDictionary` objects.
        text: The input text to match against.

    Returns:
        A new list of `ChatDictionary` objects that matched the text.
    """
    matched_entries = []
    for entry in entries:
        if isinstance(entry.key, re.Pattern):  # Compiled regex (once per entry)
            if entry.key.search(text):
                matched_entries.append(entry)
                logging.debug(
                    f"Chat Dictionary: Matched regex entry: {entry.key.pattern}"
                )
        elif isinstance(entry.key, str):  # Plain string key
            # Ensure whole word match for plain strings; case per entry.case_sensitive.
            # Pattern comes from the module-level LRU (ADR-221): compiled once
            # per (key, flags), not per entry per send.
            flags = 0 if getattr(entry, "case_sensitive", False) else re.IGNORECASE
            if _compiled_whole_word(entry.key, flags).search(text):
                matched_entries.append(entry)
                logging.debug(f"Chat Dictionary: Matched string entry: {entry.key}")
    return matched_entries


def alert_token_budget_exceeded(entries: List[ChatDictionary], max_tokens: int):
    """
    Checks if the token usage of selected entries exceeds the budget and issues a warning.

    Args:
        entries: A list of `ChatDictionary` objects selected for use.
        max_tokens: The maximum allowed token budget.
    """
    token_usage = calculate_token_usage(entries)
    logging.debug(f"Token usage: {token_usage}, Max tokens: {max_tokens}")
    if token_usage > max_tokens:
        warning_msg = f"Alert: Token budget exceeded for chat dictionary! Used: {token_usage}, Allowed: {max_tokens}"
        warnings.warn(TokenBudgetExceededWarning(warning_msg))
        logging.warning(warning_msg)


def apply_replacement_once(text: str, entry: ChatDictionary) -> Tuple[str, int]:
    """
    Replaces the first occurrence of an entry's key in text with its content.

    - If `entry.key` is a regex pattern, `re.subn()` with `count=1` is used.
    - If `entry.key` is a string, a whole-word regex is constructed respecting
      entry.case_sensitive and used with `re.subn()` with `count=1`.

    The whole-word pattern comes from the module-level LRU helper shared with
    :func:`match_whole_words` (ADR-221): the pipeline calls this once per
    replacement iteration (up to ``entry.max_replacements`` times per entry),
    and previously each call paid its own ``re.compile`` -- now the first call
    compiles once per (key, flags) and every iteration reuses it.

    Args:
        text: The input text where replacement should occur.
        entry: The `ChatDictionary` entry providing the key and content.

    Returns:
        A tuple containing:
        - `str`: The text after the first replacement (or original text if no match).
        - `int`: The number of replacements made (0 or 1).
    """
    logging.debug(
        f"Applying replacement for entry: {entry.raw_key} with content: {entry.content[:50]}... in text: {text[:50]}..."
    )
    if isinstance(entry.key, re.Pattern):
        replaced_text, replaced_count = entry.key.subn(entry.content, text, count=1)
    else:  # Plain string key
        flags = 0 if getattr(entry, "case_sensitive", False) else re.IGNORECASE
        pattern = _compiled_whole_word(
            str(entry.key), flags
        )  # Ensure entry.key is str
        replaced_text, replaced_count = pattern.subn(entry.content, text, count=1)
    return replaced_text, replaced_count


@dataclass
class DictionaryEntryDiagnostic:
    """One matched entry's outcome in the substitution pipeline.

    Args:
        input_index: Position of the entry in the caller-provided list.
        pattern: The entry's raw key (slash-delimited for regex entries).
        status: ``"fired"``, ``"skipped:<stage>"``, or ``"no_replacement"``.
        replacements: Number of replacements this entry performed.
        token_cost: Approximate token cost of the entry's content.
        applied_order: 0-based position in the post-strategy application
            sequence for entries that reached the replacement loop, else None.
        content_preview: The first 40 characters of the entry's content.
    """

    input_index: int
    pattern: str
    status: str
    replacements: int = 0
    token_cost: int = 0
    applied_order: Optional[int] = None
    content_preview: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Returns the record as a plain JSON-safe dict."""
        return {
            "input_index": self.input_index,
            "pattern": self.pattern,
            "status": self.status,
            "replacements": self.replacements,
            "token_cost": self.token_cost,
            "applied_order": self.applied_order,
            "content_preview": self.content_preview,
        }


@dataclass
class DictionaryProcessDiagnostics:
    """Aggregate diagnostics for one substitution run.

    Totals maintain the invariant ``matched == fired + skipped`` —
    ``no_replacement`` entries count as skipped. ``tokens_used`` is
    budget-stage accounting: the summed cost of entries that survived the
    token-budget stage (including no_replacement survivors), and
    ``budget_exceeded`` is truncation-derived (at least one matched entry
    was dropped at the budget stage).
    """

    entries: List[DictionaryEntryDiagnostic] = field(default_factory=list)
    matched: int = 0
    fired: int = 0
    skipped: int = 0
    total_replacements: int = 0
    tokens_used: int = 0
    token_budget: int = 0
    budget_exceeded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Returns the diagnostics as a plain JSON-safe dict."""
        return {
            "entries": [record.to_dict() for record in self.entries],
            "matched": self.matched,
            "fired": self.fired,
            "skipped": self.skipped,
            "total_replacements": self.total_replacements,
            "tokens_used": self.tokens_used,
            "token_budget": self.token_budget,
            "budget_exceeded": self.budget_exceeded,
        }


def process_user_input_with_diagnostics(
    user_input: str,
    entries: List[ChatDictionary],
    max_tokens: int = 5000,
    strategy: str = "sorted_evenly",
) -> Tuple[str, DictionaryProcessDiagnostics]:
    """Runs the substitution pipeline and reports per-entry diagnostics.

    Identical behavior to :func:`process_user_input` (which now wraps this
    function); diagnostics are collected purely from stage-boundary diffs,
    so no pipeline stage behaves differently.

    Args:
        user_input: The text input from the user.
        entries: A list of ``ChatDictionary`` objects to apply.
        max_tokens: The maximum token budget for applied entries' content.
        strategy: The sorting strategy for entries before replacement.

    Returns:
        A ``(processed_text, diagnostics)`` tuple. On critical pipeline
        failure the original input is returned with whatever diagnostics
        were collected before the failure.
    """
    current_time = datetime.now()
    original_input_for_fallback = user_input  # Save for critical error case
    temp_user_input = user_input

    diagnostics = DictionaryProcessDiagnostics(token_budget=max_tokens)
    # First-wins for pathological duplicate objects in the input list.
    index_by_id: Dict[int, int] = {}
    matched_snapshot: List[ChatDictionary] = []
    skip_reason_by_id: Dict[int, str] = {}
    replacements_by_id: Dict[int, int] = {}
    applied_order_by_id: Dict[int, int] = {}
    budget_survivor_ids: Set[int] = set()

    def _record_stage_drops(
        before: List[ChatDictionary], after: List[ChatDictionary], stage: str
    ) -> None:
        surviving = {id(e) for e in after}
        for candidate in before:
            if (
                id(candidate) not in surviving
                and id(candidate) not in skip_reason_by_id
            ):
                skip_reason_by_id[id(candidate)] = f"skipped:{stage}"

    def _finalize() -> None:
        # Same formula as calculate_token_usage; inlined to avoid a debug-log call per entry.
        for candidate in matched_snapshot:
            entry_id = id(candidate)
            replacements = replacements_by_id.get(entry_id, 0)
            if entry_id in skip_reason_by_id:
                status = skip_reason_by_id[entry_id]
            elif replacements > 0:
                status = "fired"
            else:
                status = "no_replacement"
            diagnostics.entries.append(
                DictionaryEntryDiagnostic(
                    input_index=index_by_id.get(entry_id, -1),
                    pattern=str(candidate.raw_key),
                    status=status,
                    replacements=replacements,
                    token_cost=len(candidate.content.split())
                    if candidate.content
                    else 0,
                    applied_order=applied_order_by_id.get(entry_id),
                    content_preview=" ".join(str(candidate.content or "").split())[:40],
                )
            )
        diagnostics.matched = len(matched_snapshot)
        diagnostics.fired = sum(1 for r in diagnostics.entries if r.status == "fired")
        diagnostics.skipped = diagnostics.matched - diagnostics.fired
        diagnostics.total_replacements = sum(
            r.replacements for r in diagnostics.entries
        )
        # Budget-stage accounting: survivors of the budget stage, including
        # no_replacement survivors (they consumed budget without firing).
        diagnostics.tokens_used = calculate_token_usage(
            [
                candidate
                for candidate in matched_snapshot
                if id(candidate) in budget_survivor_ids
            ]
        )

    try:
        # 1. Match entries  (verbatim from the original body)
        logging.debug(f"Chat Dictionary: Initial matching for: {user_input[:100]}")
        # The original `entry.matches()` is a simple check. `match_whole_words` is more robust.
        # The original `process_user_input` had `entry.matches(user_input)` then later `match_whole_words`.
        # Consolidating to `match_whole_words` as the primary matching mechanism.
        try:
            # Ensure entries are ChatDictionary instances
            valid_initial_entries = []
            for input_index, candidate in enumerate(entries):
                index_by_id.setdefault(id(candidate), input_index)
                if isinstance(candidate, ChatDictionary):
                    valid_initial_entries.append(candidate)
            if len(valid_initial_entries) != len(entries):
                logging.warning(
                    "Some provided entries were not ChatDictionary instances and were skipped."
                )
            matched_entries = match_whole_words(valid_initial_entries, user_input)
        except re.error as e:
            log_counter(
                "chat_dict_regex_error", labels={"key": "compilation_phase"}
            )  # Generic key
            logging.error(
                f"Invalid regex pattern during initial matching. Error: {str(e)}"
            )
            matched_entries = []
        except Exception as e_match:
            log_counter("chat_dict_match_error")
            logging.error(
                f"Error during initial matching: {str(e_match)}", exc_info=True
            )
            matched_entries = []

        matched_snapshot = list(matched_entries)  # ADDED
        logging.debug(
            f"Matched entries after initial filtering: {[e.raw_key for e in matched_entries]}"
        )

        # P1c: disabled entries stay visible as near-misses (filtered after match).
        stage_before = list(matched_entries)  # ADDED
        matched_entries = [
            e for e in matched_entries if getattr(e, "enabled", True)
        ]  # ADDED
        _record_stage_drops(stage_before, matched_entries, "disabled")  # ADDED

        # 2. Group scoring (verbatim try/except, with a before-list diff)
        stage_before = list(matched_entries)  # ADDED
        try:
            logging.debug(
                f"Chat Dictionary: Applying group scoring for {len(matched_entries)} entries"
            )
            matched_entries = group_scoring(matched_entries)
        except (
            Exception
        ) as e_gs:  # More specific exception if defined (ChatProcessingError)
            log_counter("chat_dict_group_scoring_error")
            logging.error(f"Error in group scoring: {str(e_gs)}")
            matched_entries = []  # Fallback to empty list
        _record_stage_drops(stage_before, matched_entries, "group_scoring")  # ADDED

        # 3. Probability filter (same pattern)
        stage_before = list(matched_entries)  # ADDED
        try:
            logging.debug(
                f"Chat Dictionary: Filtering by probability for {len(matched_entries)} entries"
            )
            matched_entries = filter_by_probability(matched_entries)
        except Exception as e_prob:
            log_counter("chat_dict_probability_error")
            logging.error(f"Error in probability filtering: {str(e_prob)}")
            matched_entries = []  # Fallback to empty list
        _record_stage_drops(stage_before, matched_entries, "probability")  # ADDED

        # 4. Timed effects (same pattern around the original loop)
        # And update last_triggered for those that *will* be used
        stage_before = list(matched_entries)  # ADDED
        active_timed_entries = []
        try:
            logging.debug("Chat Dictionary: Applying timed effects")
            for entry in matched_entries:
                if apply_timed_effects(entry, current_time):  # Checks if eligible
                    active_timed_entries.append(entry)
            matched_entries = active_timed_entries
        except Exception as e_time:
            log_counter("chat_dict_timed_effects_error")
            logging.error(f"Error applying timed effects: {str(e_time)}")
            matched_entries = []  # Fallback to empty list
        _record_stage_drops(stage_before, matched_entries, "timed_effects")  # ADDED

        # 5. Ordering (strategy sort + priority) (sort-only; drops are only possible via its except)
        stage_before = list(matched_entries)  # ADDED
        try:
            logging.debug("Chat Dictionary: Applying replacement strategy")
            matched_entries = apply_strategy(matched_entries, strategy)
        except Exception as e_strategy:
            log_counter("chat_dict_strategy_error")
            logging.error(f"Error applying strategy: {str(e_strategy)}")
            matched_entries = []  # Fallback to empty list
        _record_stage_drops(
            stage_before, matched_entries, "strategy_error"
        )  # ADDED (defensive)
        matched_entries.sort(
            key=lambda e: -int(getattr(e, "priority", 0) or 0)
        )  # ADDED: stable — strategy order breaks ties

        # 6. Token budget (same pattern; truncation drives budget_exceeded)
        stage_before = list(matched_entries)  # ADDED
        try:
            logging.debug(
                f"Chat Dictionary: Enforcing token budget for {len(matched_entries)} entries"
            )
            matched_entries = enforce_token_budget(matched_entries, max_tokens)
            diagnostics.budget_exceeded = len(matched_entries) != len(
                stage_before
            )  # ADDED
        except TokenBudgetExceededWarning as e:
            log_counter("chat_dict_token_limit")
            logging.warning(str(e))
            matched_entries = []  # Fallback to empty list
        except Exception as e_budget:
            log_counter("chat_dict_token_budget_error")
            logging.error(f"Error enforcing token budget: {str(e_budget)}")
            matched_entries = []  # Fallback to empty list
        _record_stage_drops(stage_before, matched_entries, "token_budget")  # ADDED
        budget_survivor_ids = {id(e) for e in matched_entries}  # ADDED

        # Alert (dead code in practice — preserved verbatim, not used for diagnostics)
        try:
            alert_token_budget_exceeded(matched_entries, max_tokens)
        except Exception as e_alert:
            log_counter("chat_dict_token_alert_error")
            logging.error(f"Error in token budget alert: {str(e_alert)}")

        # 7. Replacements (verbatim loop + order/count recording)
        for applied_position, entry in enumerate(matched_entries):  # ADDED enumerate
            applied_order_by_id[id(entry)] = applied_position  # ADDED
            try:
                logging.debug("Chat Dictionary: Applying replacements")
                # Use a copy of max_replacements for this run if needed, or modify original for state
                replacements_done_for_this_entry = 0
                # Original code had `entry.max_replacements > 0` check outside loop.
                # If multiple replacements are allowed by one entry definition:
                current_max_replacements = entry.max_replacements  # Use current value
                while current_max_replacements > 0:
                    temp_user_input, replaced_count = apply_replacement_once(
                        temp_user_input, entry
                    )
                    if replaced_count > 0:
                        replacements_done_for_this_entry += 1
                        current_max_replacements -= 1
                        # Update last_triggered for entries that actually made a replacement
                        entry.last_triggered = current_time
                    else:
                        break  # No more matches for this key
                if replacements_done_for_this_entry > 0:
                    logging.debug(
                        f"Replaced {replacements_done_for_this_entry} occurrences of '{entry.raw_key}'"
                    )
                replacements_by_id[id(entry)] = (
                    replacements_done_for_this_entry  # ADDED
                )
            except Exception as e_replace:
                log_counter(
                    "chat_dict_replacement_error", labels={"key": entry.raw_key}
                )
                logging.error(
                    f"Error applying replacement for entry {entry.raw_key}: {str(e_replace)}",
                    exc_info=True,
                )
                skip_reason_by_id.setdefault(id(entry), "error:replacement")  # ADDED
                continue

    except (
        Exception
    ) as e_crit:  # Catch-all for ChatProcessingError or other unexpected issues
        log_counter("chat_dict_processing_error")
        logging.error(
            f"Critical error in process_user_input: {str(e_crit)}", exc_info=True
        )
        _finalize()  # ADDED
        return (
            original_input_for_fallback,
            diagnostics,
        )  # Return original input on critical failure (CHANGED: now a tuple)

    _finalize()  # ADDED
    return temp_user_input, diagnostics  # CHANGED (tuple)


def process_user_input(
    user_input: str,
    entries: List[ChatDictionary],
    max_tokens: int = 5000,
    strategy: str = "sorted_evenly",
) -> str:
    """
    Processes user input by applying a series of chat dictionary transformations.

    The pipeline includes:
    1. Matching entries against the input text (regex and whole-word string matching).
    2. Filtering out disabled entries (kept visible as near-misses in diagnostics).
    3. Applying group scoring to select among matched entries from the same group.
    4. Filtering entries by probability.
    5. Applying timed effects (delay, cooldown).
    6. Sorting entries by the chosen strategy, then by priority (stable, descending;
       strategy order breaks ties among equal priorities).
    7. Enforcing a token budget by walking the sorted entries and stopping once the
       budget would be exceeded.
    8. Alerting if the token budget is exceeded by the (potentially filtered) entries.
    9. Applying replacements: each selected entry replaces its key in the user input
       (respecting `entry.max_replacements`).

    If any step in the pipeline encounters a significant error, it may log the error
    and continue with a potentially reduced set of entries or, in critical cases,
    return the original `user_input`.

    Args:
        user_input: The text input from the user.
        entries: A list of `ChatDictionary` objects to apply.
        max_tokens: The maximum token budget for the combined content of applied entries.
                    Defaults to 5000.
        strategy: The strategy for sorting entries before replacement.
                  Defaults to "sorted_evenly".

    Returns:
        The processed user input string after all applicable transformations.
        Returns the original input if critical errors occur.
        Diagnostics-aware callers should use process_user_input_with_diagnostics.
    """
    processed_text, _diagnostics = process_user_input_with_diagnostics(
        user_input, entries, max_tokens=max_tokens, strategy=strategy
    )
    return processed_text


#######################################################################################################################
#
# Database Operations for Chat Dictionaries
#
#######################################################################################################################


def save_chat_dictionary(
    db: CharactersRAGDB,
    name: str,
    description: str = "",
    content: Optional[str] = None,
    entries: Optional[List[ChatDictionary]] = None,
    strategy: str = "sorted_evenly",
    max_tokens: int = 1000,
    enabled: bool = True,
    file_path: Optional[str] = None,
) -> Optional[int]:
    """
    Save a chat dictionary to the database.

    Args:
        db: Database instance
        name: Dictionary name (must be unique)
        description: Dictionary description
        content: Raw dictionary content (markdown format)
        entries: List of ChatDictionary objects
        strategy: Replacement strategy
        max_tokens: Maximum token budget
        enabled: Whether dictionary is enabled
        file_path: Optional path to source file

    Returns:
        Dictionary ID if successful, None otherwise
    """
    try:
        # Validate inputs
        name = _clean_dictionary_text(
            name, field_name="Dictionary name", max_length=255, required=True
        )
        description = (
            _clean_dictionary_text(
                description, field_name="Dictionary description", max_length=1000
            )
            if description
            else ""
        )

        # Convert entries to JSON if provided
        entries_json = None
        if entries:
            entries_list = [entry.to_dict() for entry in entries]
            entries_json = json.dumps(entries_list)

        # Insert into database
        cursor = db.get_connection().cursor()
        cursor.execute(
            """
            INSERT INTO chat_dictionaries 
            (name, description, file_path, content, entries_json, strategy, 
             max_tokens, enabled, client_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                name,
                description,
                file_path,
                content,
                entries_json,
                strategy,
                max_tokens,
                enabled,
                db.client_id,
            ),
        )

        dict_id = cursor.lastrowid
        db.get_connection().commit()
        _bump_generation(db)  # ADR-221: store changed

        logger.info(f"Saved chat dictionary '{name}' with ID {dict_id}")
        return dict_id

    except sqlite3.IntegrityError as e:
        if "UNIQUE constraint failed" in str(e):
            raise ConflictError(
                f"Dictionary with name '{name}' already exists",
                entity="chat_dictionaries",
                entity_id=name,
            )
        raise
    except Exception as e:
        logger.opt(exception=True).error(f"Error saving chat dictionary: {e}")
        db.get_connection().rollback()
        return None


def load_chat_dictionary(db: CharactersRAGDB, dict_id: int) -> Optional[Dict[str, Any]]:
    """
    Load a chat dictionary from the database.

    Args:
        db: Database instance
        dict_id: Dictionary ID

    Returns:
        Dictionary data including parsed entries, or None if not found
    """
    try:
        cursor = db.get_connection().cursor()
        cursor.execute(
            """
            SELECT id, name, description, file_path, content, entries_json,
                   strategy, max_tokens, enabled, created_at, last_modified,
                   deleted, client_id, version
            FROM chat_dictionaries 
            WHERE id = ? AND deleted = 0
        """,
            (dict_id,),
        )

        row = cursor.fetchone()
        if not row:
            return None

        dict_data = {
            "id": row[0],
            "name": row[1],
            "description": row[2],
            "file_path": row[3],
            "content": row[4],
            "entries_json": row[5],
            "strategy": row[6],
            "max_tokens": row[7],
            "enabled": bool(row[8]),
            "created_at": row[9],
            "last_modified": row[10],
            "deleted": bool(row[11]),
            "client_id": row[12],
            "version": row[13],
        }

        # Parse entries from JSON
        if dict_data["entries_json"]:
            entries_list = json.loads(dict_data["entries_json"])
            dict_data["entries"] = [ChatDictionary.from_dict(e) for e in entries_list]
        else:
            dict_data["entries"] = []

        return dict_data

    except Exception as e:
        logger.opt(exception=True).error(
            f"Error loading chat dictionary {dict_id}: {e}"
        )
        return None


def load_character_dictionaries(
    char_data: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Parse a character card's embedded chat dictionaries into runtime blocks.

    Reads ``extensions['chat_dictionaries']`` (a list of ``export_json`` ``data``
    blocks) and returns one ``{"name", "enabled", "entries": [ChatDictionary...]}``
    per well-formed block. Malformed blocks/entries are skipped. This runs on the
    chat send path over untrusted (imported) card content, so it MUST NOT raise.

    Args:
        char_data: The character record dict (as returned by the DB), whose
            ``extensions`` field may hold a JSON string or dict with a
            ``chat_dictionaries`` list of embedded dictionary snapshots.

    Returns:
        A list of ``{"name": str, "enabled": bool, "entries": [ChatDictionary]}``
        blocks, one per well-formed, uniquely-named embedded dictionary.
        Blocks with a missing/empty name, or malformed (non-dict/non-list)
        shapes, are skipped; duplicate names keep the first occurrence.
        ``enabled`` is honestly coerced (a quoted ``"false"`` is False, not
        Python's truthy-string ``bool()``).
    """
    result: List[Dict[str, Any]] = []
    if not isinstance(char_data, dict):
        return result
    ext = char_data.get("extensions")
    if isinstance(ext, str):
        try:
            ext = json.loads(ext or "{}")
        except (TypeError, ValueError):
            ext = {}
    if not isinstance(ext, dict):
        return result
    raw = ext.get("chat_dictionaries") or []
    if not isinstance(raw, list):
        return result
    seen_names: set = set()
    for block in raw:
        if not isinstance(block, dict):
            continue
        name = block.get("name")
        if not name:
            continue
        # A hostile/crafted card can embed two blocks with the same name
        # (``attach_to_character`` dedups by name so it never creates this,
        # but a crafted import can). Without this guard,
        # ``collect_active_chatdict_entries`` would extend a dup-named
        # block's entries twice, and callers keyed by name (e.g. the
        # character-dictionaries panel) could crash on the duplicate. First
        # occurrence wins.
        if str(name) in seen_names:
            continue
        seen_names.add(str(name))
        entries: List[ChatDictionary] = []
        entries_raw = block.get("entries")
        if not isinstance(entries_raw, list):
            entries_raw = []
        for entry in entries_raw:
            try:
                entries.append(ChatDictionary.from_dict(entry))
            except Exception:
                continue
        entry_block: Dict[str, Any] = {
            "name": str(name),
            "enabled": _coerce_bool(block.get("enabled"), True),
            "entries": entries,
        }
        if block.get("max_tokens") is not None:
            entry_block["max_tokens"] = block.get("max_tokens")
        if block.get("strategy") is not None:
            entry_block["strategy"] = block.get("strategy")
        result.append(entry_block)
    return result


def _resolve_active_dictionaries(
    db: "CharactersRAGDB",
    conversation_id: Optional[str],
    char_data: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Resolve the dict-level union for the current chat (never raises).

    Returns one row per dictionary in conversation-then-character order:
    ``{"name", "source": "conversation"|"character", "enabled", "entries":
    [ChatDictionary], "shadowed"}``. ``shadowed`` marks a character dictionary
    whose name collides with an ENABLED conversation dictionary (present but not
    applied); a disabled conversation dict does not claim its name, so a
    same-named character dict is not shadowed. This is the single source of truth
    for both :func:`collect_active_chatdict_entries` (send path) and
    :func:`summarize_active_dictionaries` (read model).

    Cold starts are cached per ``(conversation_id, character_id, card_version)`` and
    invalidated by the store generation (ADR-221): with an unchanged
    dictionary set, repeated sends reuse one resolved bundle -- the same
    ``ChatDictionary`` instances, with no per-dictionary DB loads, no entry
    JSON parsing and no ``from_dict`` re-instantiation. Native character-card
    saves change their version token; unversioned embedded content bypasses
    the cache rather than freezing imported/ad-hoc card edits.

    Cached instances persist ``last_triggered`` across sends within a
    generation, so :func:`apply_timed_effects` cooldowns/delays are
    effective across sends exactly as documented there (pre-cache, per-send
    re-instantiation reset that state every send); a generation bump
    rebuilds the instances and resets the per-entry timing state.
    """
    cacheable = bool(conversation_id) and db is not None
    generation: Optional[int] = None
    key: tuple[Any, ...] | None = None
    if cacheable:
        try:
            generation = _cache_store_generation(
                db, _CHAT_DICTIONARY_GENERATION_ATTR, _CHAT_DICTIONARY_PENDING_NATIVE_ATTR
            )
        except Exception:
            generation = None
        if generation is not None:
            key = _bundle_cache_key(conversation_id, char_data)
            if key is not None:
                cached = _bundle_cache_get(db, key, generation)
                if cached is not None:
                    return cached

    rows: List[Dict[str, Any]] = []
    enabled_conversation_names: set = set()
    if conversation_id and db is not None:
        try:
            conv_details = db.get_conversation_by_id(conversation_id)
        except Exception:
            conv_details = None
        if conv_details:
            try:
                metadata = json.loads(conv_details.get("metadata") or "{}")
            except (TypeError, ValueError):
                metadata = {}
            if not isinstance(metadata, dict):
                metadata = {}
            active = metadata.get("active_dictionaries")
            if not isinstance(active, list):
                active = []
            for dict_id in active:
                try:
                    dict_data = load_chat_dictionary(db, dict_id)
                except Exception:
                    continue
                if not dict_data:
                    continue
                enabled = bool(dict_data.get("enabled", True))
                name = dict_data.get("name")
                if enabled and name is not None:
                    enabled_conversation_names.add(name)
                rows.append(
                    {
                        "name": name,
                        "source": "conversation",
                        "enabled": enabled,
                        "entries": dict_data.get("entries") or [],
                        "shadowed": False,  # a conversation dict is never shadowed
                        "max_tokens": dict_data.get("max_tokens"),
                        "strategy": dict_data.get("strategy"),
                    }
                )
    for block in load_character_dictionaries(char_data):
        rows.append(
            {
                "name": block.get("name"),
                "source": "character",
                "enabled": bool(block.get("enabled", True)),
                "entries": block.get("entries") or [],
                "shadowed": block.get("name") in enabled_conversation_names,
                "max_tokens": block.get("max_tokens"),
                "strategy": block.get("strategy"),
            }
        )
    if cacheable and generation is not None and key is not None and rows:
        # An empty bundle is not cached -- the next resolve repeats only the
        # (cheap) empty fetch, same as the world-info resolver.
        _bundle_cache_put(db, key, generation, rows)
    return rows


def collect_active_chatdict_entries(
    db: "CharactersRAGDB",
    conversation_id: Optional[str],
    char_data: Optional[Dict[str, Any]],
) -> List[ChatDictionary]:
    """Collect the ChatDictionary entries that apply to the current send.

    Additive union of the conversation's attached dictionaries (by id, from
    ``metadata.active_dictionaries``) and the active character's embedded
    dictionaries (snapshots in ``extensions.chat_dictionaries``), deduped at the
    dictionary level by name — the conversation's dictionary WINS a name
    collision. Only enabled dictionaries contribute. Never raises: any bad row is
    skipped so a chat send is never broken by dictionary loading.

    Args:
        db: Database handle used to resolve the conversation's attached
            dictionary ids. May be ``None`` (conversation dictionaries are
            skipped in that case).
        conversation_id: The active conversation's id, or ``None`` if there
            is no conversation context (conversation dictionaries are
            skipped).
        char_data: The active character record dict, whose embedded
            dictionaries are parsed via :func:`load_character_dictionaries`.

    Returns:
        A flat list of ``ChatDictionary`` entries from all enabled,
        non-name-colliding sources, in conversation-then-character order.
    """
    entries: List[ChatDictionary] = []
    for row in _resolve_active_dictionaries(db, conversation_id, char_data):
        if not row["enabled"] or row["shadowed"]:
            continue
        entries.extend(row["entries"])
    return entries


def resolve_active_chatdict_settings(
    db: "CharactersRAGDB",
    conversation_id: Optional[str],
    char_data: Optional[Dict[str, Any]],
    *,
    default_max_tokens: int = 500,
    default_strategy: str = "sorted_evenly",
) -> Tuple[int, str]:
    """Derive effective ``(max_tokens, strategy)`` from active dictionary metadata.

    Reuses the cached :func:`_resolve_active_dictionaries` bundle so callers
    that already called :func:`collect_active_chatdict_entries` perform no
    additional DB queries. Uses the first enabled, non-shadowed dictionary's
    positive ``max_tokens`` and recognized ``strategy``, falling back to the
    supplied defaults when unset.
    """
    effective_max_tokens: Optional[int] = None
    effective_strategy: Optional[str] = None
    try:
        rows = _resolve_active_dictionaries(db, conversation_id, char_data)
    except Exception:
        rows = []
    for row in rows:
        if not row.get("enabled") or row.get("shadowed"):
            continue
        if effective_max_tokens is None:
            raw_tokens = row.get("max_tokens")
            if raw_tokens is not None and not isinstance(raw_tokens, bool):
                try:
                    parsed = int(raw_tokens)
                except (TypeError, ValueError):
                    parsed = 0
                if parsed > 0:
                    effective_max_tokens = parsed
        if effective_strategy is None:
            raw_strategy = row.get("strategy")
            if (
                isinstance(raw_strategy, str)
                and raw_strategy in VALID_CHAT_DICTIONARY_STRATEGIES
            ):
                effective_strategy = raw_strategy
        if effective_max_tokens is not None and effective_strategy is not None:
            break
    return (
        effective_max_tokens if effective_max_tokens is not None else default_max_tokens,
        effective_strategy if effective_strategy is not None else default_strategy,
    )


def apply_active_chatdicts_to_text(
    db: "CharactersRAGDB",
    conversation_id: Optional[str],
    char_data: Optional[Dict[str, Any]],
    text: str,
    *,
    max_tokens: Optional[int] = None,
    strategy: Optional[str] = None,
    entries: Optional[Sequence[ChatDictionary]] = None,
) -> str:
    """Apply the active chat dictionaries to ``text`` for a send (never raises).

    Collects the dictionary union that applies to ``conversation_id`` and
    ``char_data`` and runs the standard ``process_user_input`` substitution.
    When ``max_tokens`` or ``strategy`` is ``None``, derives them from active
    dictionary metadata (falling back to ``500`` and ``"sorted_evenly"``).
    Returns ``text`` unchanged when it is not a string, no dictionaries apply,
    or anything fails -- a dictionary problem must never break a chat send.

    Args:
        db: Database handle used to resolve the conversation's attached
            dictionary ids. May be ``None`` (conversation dictionaries are
            skipped in that case).
        conversation_id: The active conversation's id, or ``None`` if there
            is no conversation context (conversation dictionaries are
            skipped).
        char_data: The active character record dict, whose embedded
            dictionaries are parsed via :func:`load_character_dictionaries`.
        text: The message text to transform.
        max_tokens: Maximum token budget for the substitution pipeline, or
            ``None`` to derive from active dictionary metadata.
        strategy: Replacement-ordering strategy, or ``None`` to derive from
            active dictionary metadata.
        entries: Pre-collected dictionary entries (ADR-221 console seam).
            When given, collection (and the bundle cache) is skipped
            entirely -- the caller owns collection, e.g. a Console turn's
            frozen inputs already hold ``collect_active_chatdict_entries``'s
            result. ``None`` (default) collects from the store as before.
    """
    if not isinstance(text, str):
        return text
    try:
        from_store = entries is None
        if entries is None:
            entries = collect_active_chatdict_entries(db, conversation_id, char_data)
        if not entries:
            return text
        if max_tokens is None or strategy is None:
            if from_store:
                resolved_tokens, resolved_strategy = resolve_active_chatdict_settings(
                    db, conversation_id, char_data
                )
            else:
                resolved_tokens, resolved_strategy = 500, "sorted_evenly"
            if max_tokens is None:
                max_tokens = resolved_tokens
            if strategy is None:
                strategy = resolved_strategy
        return process_user_input(
            text, list(entries), max_tokens=max_tokens, strategy=strategy
        )
    except Exception:
        logger.opt(exception=True).warning(
            "apply_active_chatdicts_to_text failed; returning text unmodified."
        )
        return text


def summarize_active_dictionaries(
    db: "CharactersRAGDB",
    conversation_id: Optional[str],
    char_data: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Dict-level "what's in play" summary for the current chat (never raises)."""
    dictionaries = [
        {
            "name": row["name"],
            "source": row["source"],
            "enabled": row["enabled"],
            "entry_count": len(row["entries"]),
            "shadowed": row["shadowed"],
        }
        for row in _resolve_active_dictionaries(db, conversation_id, char_data)
    ]
    return {"dictionaries": dictionaries, "source": "local"}


def conversation_dictionary_ids(
    db: "CharactersRAGDB", conversation_id: Optional[str]
) -> List[int]:
    """Return the int dictionary ids attached to a conversation (never raises).

    Reusable helper for Console attach/detach picker-list building
    (Roleplay P1g Task 5). Mirrors the exact ``metadata.active_dictionaries``
    parse already inlined in :func:`_resolve_active_dictionaries` --
    deliberately duplicated rather than refactored out of that function,
    since ``_resolve_active_dictionaries`` feeds
    :func:`collect_active_chatdict_entries`'s byte-for-byte regression pin.

    Args:
        db: Database handle. May be ``None`` (returns ``[]``).
        conversation_id: The conversation's id, or ``None``/empty.

    Returns:
        The attached dictionary ids as ``int``s, in stored order, deduped
        (first occurrence wins). Non-coercible entries are skipped.
    """
    ids: List[int] = []
    if not conversation_id or db is None:
        return ids
    try:
        conv_details = db.get_conversation_by_id(str(conversation_id))
    except Exception:
        return ids
    if not conv_details:
        return ids
    try:
        metadata = json.loads(conv_details.get("metadata") or "{}")
    except (TypeError, ValueError):
        metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    active = metadata.get("active_dictionaries")
    if not isinstance(active, list):
        active = []
    seen: set = set()
    for raw_id in active:
        try:
            dict_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        if dict_id in seen:
            continue
        seen.add(dict_id)
        ids.append(dict_id)
    return ids


_DICTIONARY_SORT_CLAUSES: Dict[str, str] = {
    "name_asc": "tldw_dictionary_lower(COALESCE(name, '')), id",
    "modified_desc": (
        "COALESCE(NULLIF(last_modified, ''), created_at, '') DESC, "
        "tldw_dictionary_lower(COALESCE(name, '')) DESC, id DESC"
    ),
    "created_desc": (
        "COALESCE(NULLIF(created_at, ''), last_modified, '') DESC, "
        "tldw_dictionary_lower(COALESCE(name, '')) DESC, id DESC"
    ),
}


def list_chat_dictionaries(
    db: CharactersRAGDB,
    limit: int = 100,
    offset: int = 0,
    include_disabled: bool = False,
    *,
    name_query: str = "",
    sort_key: Optional[str] = None,
    raise_on_error: bool = False,
) -> List[Dict[str, Any]]:
    """
    List all chat dictionaries in the database.

    Args:
        db: Database instance
        limit: Maximum number of results
        offset: Skip this many results
        include_disabled: Include disabled dictionaries

    Returns:
        List of dictionary metadata
    """
    try:
        cursor = db.get_connection().cursor()
        # entry_count is a cheap computed column (JSON1 json_array_length) so
        # the rail meta can show a real count without parsing every entry
        # into a ChatDictionary object here. save_chat_dictionary always
        # json.dumps()s entries_json, so a plain COALESCE-to-'[]' is safe.
        query = """
            SELECT id, name, description, strategy, max_tokens, enabled,
                   created_at, last_modified, client_id, version,
                   json_array_length(COALESCE(entries_json, '[]')) AS entry_count
            FROM chat_dictionaries
            WHERE deleted = 0
        """

        if not include_disabled:
            query += " AND enabled = 1"

        parameters = []
        if name_query:
            query += " AND instr(tldw_dictionary_lower(name), ?) > 0"
            parameters.append(name_query.lower())
        order_clause = _DICTIONARY_SORT_CLAUSES.get(sort_key or "", "name, id")
        query += f" ORDER BY {order_clause} LIMIT ? OFFSET ?"
        cursor.execute(query, (*parameters, limit, offset))

        dictionaries = []
        for row in cursor.fetchall():
            dictionaries.append(
                {
                    "id": row[0],
                    "name": row[1],
                    "description": row[2],
                    "strategy": row[3],
                    "max_tokens": row[4],
                    "enabled": bool(row[5]),
                    "created_at": row[6],
                    "last_modified": row[7],
                    "client_id": row[8],
                    "version": row[9],
                    "entries": [],
                    "entry_count": int(row[10] or 0),
                }
            )

        return dictionaries

    except Exception as e:
        if raise_on_error:
            raise
        logger.opt(exception=True).error(f"Error listing chat dictionaries: {e}")
        return []


def update_chat_dictionary(
    db: CharactersRAGDB,
    dict_id: int,
    name: Optional[str] = None,
    description: Optional[str] = None,
    content: Optional[str] = None,
    entries: Optional[List[ChatDictionary]] = None,
    strategy: Optional[str] = None,
    max_tokens: Optional[int] = None,
    enabled: Optional[bool] = None,
    expected_version: Optional[int] = None,
) -> bool:
    """
    Update a chat dictionary in the database.

    Args:
        db: Database instance
        dict_id: Dictionary ID to update
        name: New name (optional)
        description: New description (optional)
        content: New content (optional)
        entries: New entries list (optional)
        strategy: New strategy (optional)
        max_tokens: New max tokens (optional)
        enabled: New enabled state (optional)
        expected_version: Expected version for optimistic locking

    Returns:
        True if successful, False otherwise
    """
    try:
        # Build update query dynamically
        updates = []
        params = []

        if name is not None:
            updates.append("name = ?")
            params.append(
                _clean_dictionary_text(
                    name, field_name="Dictionary name", max_length=255, required=True
                )
            )
        if description is not None:
            updates.append("description = ?")
            params.append(
                _clean_dictionary_text(
                    description, field_name="Dictionary description", max_length=1000
                )
            )
        if content is not None:
            updates.append("content = ?")
            params.append(content)
        if entries is not None:
            updates.append("entries_json = ?")
            entries_list = [entry.to_dict() for entry in entries]
            params.append(json.dumps(entries_list))
        if strategy is not None:
            updates.append("strategy = ?")
            params.append(strategy)
        if max_tokens is not None:
            updates.append("max_tokens = ?")
            params.append(max_tokens)
        if enabled is not None:
            updates.append("enabled = ?")
            params.append(int(enabled))

        if not updates:
            return True  # Nothing to update

        updates.append("last_modified = CURRENT_TIMESTAMP")
        updates.append("version = version + 1")

        query = f"UPDATE chat_dictionaries SET {', '.join(updates)} WHERE id = ? AND deleted = 0"
        params.append(dict_id)

        if expected_version is not None:
            query += " AND version = ?"
            params.append(expected_version)

        conn = db.get_connection()
        _ensure_chat_dictionaries_fts_update_trigger(conn)
        cursor = conn.cursor()
        cursor.execute(query, params)

        if cursor.rowcount == 0:
            if expected_version is not None:
                raise ConflictError(
                    "Version mismatch - dictionary was modified by another process",
                    entity="chat_dictionaries",
                    entity_id=dict_id,
                )
            return False

        conn.commit()
        _bump_generation(db)  # ADR-221: store changed
        logger.info(f"Updated chat dictionary {dict_id}")
        return True

    except ConflictError:
        db.get_connection().rollback()
        raise
    except Exception as e:
        logger.opt(exception=True).error(
            f"Error updating chat dictionary {dict_id}: {e}"
        )
        db.get_connection().rollback()
        return False


def delete_chat_dictionary(
    db: CharactersRAGDB, dict_id: int, expected_version: Optional[int] = None
) -> bool:
    """
    Soft delete a chat dictionary.

    Args:
        db: Database instance
        dict_id: Dictionary ID to delete
        expected_version: Expected version for optimistic locking

    Returns:
        True if successful, False otherwise
    """
    try:
        query = """
            UPDATE chat_dictionaries 
            SET deleted = 1, last_modified = CURRENT_TIMESTAMP, version = version + 1
            WHERE id = ? AND deleted = 0
        """
        params = [dict_id]

        if expected_version is not None:
            query += " AND version = ?"
            params.append(expected_version)

        cursor = db.get_connection().cursor()
        cursor.execute(query, params)

        if cursor.rowcount == 0:
            if expected_version is not None:
                raise ConflictError(
                    "Version mismatch - dictionary was modified by another process",
                    entity="chat_dictionaries",
                    entity_id=dict_id,
                )
            return False

        db.get_connection().commit()
        _bump_generation(db)  # ADR-221: store changed
        logger.info(f"Deleted chat dictionary {dict_id}")
        return True

    except ConflictError:
        db.get_connection().rollback()
        raise
    except Exception as e:
        logger.opt(exception=True).error(
            f"Error deleting chat dictionary {dict_id}: {e}"
        )
        db.get_connection().rollback()
        return False


#######################################################################################################################
#
# File Management Functions
#
#######################################################################################################################


def get_chat_dicts_folder() -> Path:
    """Get the chat dictionaries folder path, creating it if needed."""
    return _dictionary_files.folder()


@_dictionary_files.importing
def import_dictionary_from_file(
    db: CharactersRAGDB,
    file_path: str,
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> Optional[int]:
    """
    Import a chat dictionary from a markdown file.

    Args:
        db: Database instance
        file_path: Path to the dictionary file
        name: Override name (uses filename if not provided)
        description: Override description

    Returns:
        Dictionary ID if successful, None otherwise
    """
    try:
        # Parse the file
        base_dir = str(get_chat_dicts_folder())
        dict_content = parse_user_dict_markdown_file(file_path, base_dir)

        if not dict_content:
            logger.error(f"No content found in dictionary file: {file_path}")
            return None

        # Convert to ChatDictionary objects
        entries = []
        for key, content in dict_content.items():
            entries.append(ChatDictionary(key=key, content=content))

        # Use filename as name if not provided
        if not name:
            name = Path(file_path).stem

        # Read the raw content for storage
        with _dictionary_files.opened(file_path, "r", encoding="utf-8") as f:
            raw_content = f.read()

        # Copy file to chat_dicts folder if not already there
        chat_dicts_folder = get_chat_dicts_folder()
        dest_path = chat_dicts_folder / Path(file_path).name

        if Path(file_path).resolve() != dest_path.resolve():
            _dictionary_files.copy_file(file_path, dest_path)
            file_path = str(dest_path)

        # Save to database
        return save_chat_dictionary(
            db=db,
            name=name,
            description=description or f"Imported from {Path(file_path).name}",
            content=raw_content,
            entries=entries,
            file_path=file_path,
        )

    except Exception as e:
        logger.opt(exception=True).error(f"Error importing dictionary from file: {e}")
        return None


@_dictionary_files.exporting
def export_dictionary_to_file(
    db: CharactersRAGDB, dict_id: int, export_path: Optional[str] = None
) -> Optional[str]:
    """
    Export a chat dictionary to a markdown file.

    Args:
        db: Database instance
        dict_id: Dictionary ID to export
        export_path: Optional export path (uses default if not provided)

    Returns:
        Export file path if successful, None otherwise
    """
    try:
        # Load dictionary
        dict_data = _dictionary_files.export_record(db, dict_id)
        if not dict_data:
            logger.error(f"Dictionary {dict_id} not found")
            return None

        # Use original content if available, otherwise reconstruct
        if dict_data.get("content"):
            content = dict_data["content"]
        else:
            # Reconstruct from entries
            lines = []
            lines.append(f"# {dict_data['name']}")
            lines.append(f"# {dict_data['description']}")
            lines.append("")

            for entry in dict_data.get("entries", []):
                if "\n" in entry.content:
                    lines.append(f"{entry.raw_key}: |")
                    lines.append(entry.content)
                    lines.append("---@@@---")
                else:
                    lines.append(f"{entry.raw_key}: {entry.content}")

            content = "\n".join(lines)

        # Determine export path
        if not export_path:
            chat_dicts_folder = get_chat_dicts_folder()
            safe_name = re.sub(r"[^\w\s-]", "", dict_data["name"])
            safe_name = re.sub(r"[-\s]+", "-", safe_name)
            export_path = str(chat_dicts_folder / f"{safe_name}.md")

        # Write file
        with _dictionary_files.opened(export_path, "w", encoding="utf-8") as f:
            f.write(content)

        logger.info(f"Exported dictionary to {export_path}")
        return export_path

    except Exception as e:
        logger.opt(exception=True).error(f"Error exporting dictionary: {e}")
        return None


@_dictionary_files.listing
def list_available_dictionary_files() -> List[Dict[str, str]]:
    """
    List all dictionary files in the chat_dicts folder.

    Returns:
        List of dictionaries with 'name' and 'path' keys
    """
    try:
        chat_dicts_folder = get_chat_dicts_folder()
        files = []

        for file_path in chat_dicts_folder.glob("*.md"):
            files.append({"name": file_path.stem, "path": str(file_path)})

        # Also check for .yaml files
        for file_path in chat_dicts_folder.glob("*.yaml"):
            files.append({"name": file_path.stem, "path": str(file_path)})

        return sorted(files, key=lambda x: x["name"])

    except Exception as e:
        logger.opt(exception=True).error(f"Error listing dictionary files: {e}")
        return []


#
# End of Chat_Dictionary_Lib.py
#######################################################################################################################
