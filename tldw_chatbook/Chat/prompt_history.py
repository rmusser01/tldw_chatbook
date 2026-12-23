"""
Persistent prompt history for the chat input (JSONL-backed).

Stores one JSON object per line — ``{"input": ..., "timestamp": ...}`` — in a
per-user data file. All file IO runs in a source-owned executor callback
so the Textual event loop is never blocked.

Recall uses shell-style indexing: index 0 is the *live draft* pseudo-entry (the
in-progress text stashed while navigating), and negative indexes walk backwards
through stored entries (-1 is the most recent prompt). ``clamp_index`` provides
the validate_*-style clamping used by the input widget to keep navigation in
bounds. ``complete`` powers fish-shell-style ghost text: the most recent entry
matching the current text as a prefix wins.

Growth is bounded by ``max_entries``: load keeps only the most recent entries
in memory, and append rewrites the file with the tail once the cap is exceeded.
"""

from __future__ import annotations

import asyncio
import heapq
import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from loguru import logger

from ..Backup_Recovery import raw_participants as raw
from ..Backup_Recovery.async_file_participants import FileJob
from ..Backup_Recovery import profile_paths
from ..Backup_Recovery.profile_paths import lexical_path

if TYPE_CHECKING:
    from .console_chat_store import ConsoleChatSession, ConsoleChatStore

DEFAULT_MAX_ENTRIES = 1000

#: ``(inputs, path)`` of the last resolution, or None (TASK-33620.15.5).
_DEFAULT_PATH_MEMO: tuple[tuple, Path] | None = None


def _default_path_inputs() -> tuple:
    """What the default path depends on, cheaply: no lock, two ``lstat`` calls.

    The config module and its installed mapping are compared by identity,
    the rest by value (``_same_inputs``).
    """
    config = sys.modules["tldw_chatbook.config"]
    return (
        config,
        getattr(config, "_CONFIG_CACHE", None),
        config.current_config_identity(),
        os.environ.get("HOME"),
        _default_root_entries(),
    )


def _default_root_entries() -> tuple[object, object]:
    """Whether each of ADR-127's two default data roots exists.

    With no configured data_dir, ``get_user_data_dir()`` selects the
    conventional root unless only the fallback root exists, so the default
    path follows these two entries on disk as well as HOME. A link counts as
    an entry, as in the selection; an error other than absence is kept as its
    type name, never read as absence.
    """
    conventional = profile_paths.default_base_data_dir()
    fallback = conventional.parents[2] / profile_paths.DEFAULT_DATA_FALLBACK_DIRECTORY
    return _entry(conventional), _entry(fallback)


def _entry(path: Path) -> object:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        return type(exc).__name__
    return True


def _same_inputs(kept: tuple, current: tuple) -> bool:
    return kept[0] is current[0] and kept[1] is current[1] and kept[2:] == current[2:]


async def _resolve_default_path_off_loop() -> None:
    """Keep the default path resolved before a file job resolves it on the loop.

    TASK-39166: a file job's source selection calls
    ``default_prompt_history_path()`` on the UI loop. When the kept path is
    stale (a config rebuild dropped the cache), that ran ``get_user_data_dir()``
    there, and the loop waited for the rebuild's lock. The resolution runs on a
    worker thread instead. A resolution whose inputs moved under it is not
    kept, so it is retried, at most three times; after that the caller's own
    resolution on the loop runs as before.
    """
    for _ in range(3):
        memo = _DEFAULT_PATH_MEMO
        if memo is not None and _same_inputs(memo[0], _default_path_inputs()):
            return
        await asyncio.to_thread(default_prompt_history_path)


def default_prompt_history_path() -> Path:
    """Return the default per-user prompt history file path.

    TASK-33620.15.5: every prompt-history file job resolves this on the UI
    loop (its source selection, twice per append), and each resolution ran
    guarded config operations (storage admission, companion guard, pause
    probe): about 10 ms each. The result is kept while its inputs hold: the
    config module, the mapping it has installed, its identity (generation and
    effective path), ``HOME`` and which of ADR-127's two default roots exist,
    which together decide the default data root. Inputs are read before and
    after the resolution, and the result is kept only if they did not move.
    The installed mapping is in the key because a reload (an external edit,
    a forced reload) installs a new mapping without a new generation;
    ``get_user_data_dir``'s own memo keys on it for that reason. Its
    thread-local verified branch answers only inside the config module's own
    participant operations, which never resolve this path.

    A path kept across a change these inputs do not see (the data directory
    removed or re-permissioned on disk) is still checked where it is used: a
    bound history's state check (``raw_participants._participant_state``)
    compares it with the live config's mapping when the file job is created
    and during its IO, and the file job's guarded IO re-checks the directory
    (a removed one is recreated, a group-writable one refused with
    ``PrivatePathError``, as on origin/dev). One difference in when, not
    whether: on origin/dev a group-writable data directory made the
    resolution itself raise ``PrivatePathError``, so no history could be
    constructed; with a warm memo the history is constructed and its first
    append is refused with that error instead. Neither writes anything.
    """
    global _DEFAULT_PATH_MEMO
    from ..config import get_user_data_dir

    inputs = _default_path_inputs()
    memo = _DEFAULT_PATH_MEMO
    if memo is not None and _same_inputs(memo[0], inputs):
        return memo[1]
    path = get_user_data_dir() / "prompt_history.jsonl"
    after = _default_path_inputs()
    if _same_inputs(inputs, after):
        _DEFAULT_PATH_MEMO = (inputs, path)
    return path


class HistoryEntry(TypedDict):
    """A single entry in the history file."""

    input: str
    timestamp: float


class PromptHistory:
    """Manages a JSONL prompt-history file with async IO and draft stashing."""

    def __init__(
        self, path: Path | str | None = None, max_entries: int = DEFAULT_MAX_ENTRIES
    ) -> None:
        """Initialize the history store.

        Args:
            path: Path of the JSONL history file (created on first write).
                None means the default per-user file, resolved off the UI loop
                on first use (TASK-39166): a build on the loop during a config
                rebuild would wait for it.
            max_entries: Cap on stored entries; the most recent entries win.
        """
        self.path = lexical_path(path) if path is not None else None
        self.max_entries = max_entries
        self._entries: list[HistoryEntry] = []
        self._current: str | None = None
        self._draft_revision = 0
        self._loaded: bool = False
        # Serializes append() so a whole-file cap rewrite can never
        # interleave with another append from a concurrent send.
        self._append_lock = asyncio.Lock()
        self.persistence_error: str | None = None
        # TASK-22218: monotonic counter bumped on every ``_entries`` mutation
        # (load, optimistic append, cap trim, write-failure rollback). Lets a
        # consumer key a cache on "has the history changed?" without hashing
        # up to ``max_entries`` entries -- the composer's blink-tick render
        # memo is the consumer that motivated it.
        self._revision: int = 0

    #: Whether this is one Temporary Chat's history rather than the saved one.
    temporary: bool = False

    @property
    def size(self) -> int:
        """Number of stored entries (excludes the live draft pseudo-entry)."""
        return len(self._visible_entries())

    @property
    def revision(self) -> int:
        """Counter that advances whenever the stored entries change.

        Cheap invalidation key for caches over ``complete()``/``get_entry``
        results: equal revisions guarantee the stored entries are unchanged.
        The live-draft stash (``stash_draft``/``clear_draft``) does not
        advance it -- the stash never affects ``complete()``.
        """
        return self._revision

    @property
    def current(self) -> str:
        """The stashed live-draft text, or an empty string when not stashed."""
        return self._current or ""

    def _visible_entries(self) -> list[HistoryEntry]:
        """Return every entry recall and suggestions may offer, oldest first."""
        return self._entries

    def entry_texts(self) -> tuple[str, ...]:
        """Return the stored entry texts as an immutable snapshot.

        Synchronous and IO-free: returns whatever is in memory (empty before
        the first ``load()`` completes). TASK-18921's suggestion usage
        ranking consumes this on the UI path, keyed on ``revision`` for
        cheap invalidation — it must never trigger or await a load.
        """
        return tuple(entry["input"] for entry in self._visible_entries())

    def stash_draft(self, text: str) -> None:
        """Stash in-progress text so history recall never loses it.

        Args:
            text: The current in-progress draft to preserve as the live
                (index 0) pseudo-entry.
        """
        self._current = text
        self._draft_revision += 1

    def clear_draft(self) -> None:
        """Drop the stashed draft (e.g. after a successful send)."""
        self._current = None
        self._draft_revision += 1

    def clamp_index(self, index: int) -> int:
        """Clamp a history index into the valid range ``[-size, 0]``.

        Args:
            index: Requested index; 0 is the live draft, negatives walk back.

        Returns:
            The clamped index.
        """
        return max(-self.size, min(0, index))

    def _history_io(self, selected, payload):
        """Own the complete real thread scope; payload is a fixed write snapshot."""
        with raw.scope(
            self, "prompt_history", writing=payload is not None, selected_read=selected
        ) as operation:
            if payload is None:
                entries = []
                try:
                    with raw.file(operation, selected, "r") as history_file:
                        for line in history_file:
                            try:
                                entry = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if not isinstance(entry, dict):
                                continue
                            text, timestamp = entry.get("input"), entry.get("timestamp")
                            if isinstance(text, str) and text:
                                entries.append(
                                    {
                                        "input": text,
                                        "timestamp": timestamp
                                        if isinstance(timestamp, (int, float))
                                        else 0.0,
                                    }
                                )
                except FileNotFoundError:
                    pass
                return entries
            entries, rewrite = payload
            raw.mkdirs(operation)
            destination = (
                selected.with_suffix(selected.suffix + ".tmp") if rewrite else selected
            )
            append_started = False
            try:
                with raw.file(
                    operation, destination, "w" if rewrite else "a"
                ) as history_file:
                    for text, timestamp in entries:
                        line = f"{json.dumps({'input': text, 'timestamp': timestamp}, ensure_ascii=False)}\n"
                        append_started = not rewrite
                        history_file.write(line)
                if rewrite:
                    raw.replace(operation, destination, selected)
            except BaseException:
                # An interrupted append may already have changed durable bytes.
                # Keep the source/native evidence for recovery rather than claim drain.
                if append_started:
                    raw.operation_state(operation).uncertain = True
                raise
            finally:
                if rewrite:
                    raw.remove_temporary(operation, destination)

    async def _file_job(self) -> FileJob:
        # Only the exact class is checked against the default path (TASK-39166).
        if type(self) is PromptHistory or self.path is None:
            await _resolve_default_path_off_loop()
        if self.path is None:
            self.path = lexical_path(default_prompt_history_path())
        return FileJob(self, "prompt_history")

    async def _load_locked(self) -> None:
        if self._loaded:
            return
        with await self._file_job() as job:
            outcome = await job.run(None)
            if outcome.error is None:
                self._entries = outcome.value[-self.max_entries :]
                self._revision += 1
                self._loaded = True
                self.persistence_error = None
            else:
                self.persistence_error = type(outcome.error).__name__
                logger.warning(
                    "Could not read prompt history: {}", self.persistence_error
                )
            if outcome.cancelled:
                raise asyncio.CancelledError
            if outcome.error is not None:
                raise outcome.error

    async def load(self) -> None:
        """Load once under the same lock as append; failed/refused loads can retry."""
        async with self._append_lock:
            try:
                await self._load_locked()
            except Exception as error:
                self.persistence_error = type(error).__name__
                logger.warning(
                    "Could not read prompt history: {}", self.persistence_error
                )

    async def append(self, text: str) -> bool:
        """Record a prompt, preserving ordered IO and cache delivery on cancellation.

        Args:
            text: Prompt text to record.

        Returns:
            True on persistence, False for skipped entries or persistence refusal/failure.
        """
        async with self._append_lock:
            return await self._append_impl(text)

    async def _append_impl(self, text: str) -> bool:
        if not text:
            return False
        try:
            await self._load_locked()
            with await self._file_job() as job:
                if self._entries and self._entries[-1]["input"] == text:
                    return False
                draft_revision = self._draft_revision
                entry = {"input": text, "timestamp": time.time()}
                candidate = self._entries + [entry]
                rewrite = len(candidate) > self.max_entries
                candidate = candidate[-self.max_entries :]
                snapshot = tuple(
                    (e["input"], e["timestamp"])
                    for e in (candidate if rewrite else [entry])
                )
                outcome = await job.run((snapshot, rewrite))
                if outcome.error is None:
                    self._entries = candidate
                    self._revision += 1
                    if self._draft_revision == draft_revision:
                        self._current = None
                    self.persistence_error = None
                else:
                    self.persistence_error = type(outcome.error).__name__
                    logger.warning(
                        "Could not write prompt history: {}", self.persistence_error
                    )
                if outcome.cancelled:
                    raise asyncio.CancelledError
                return outcome.error is None
        except Exception as error:
            self.persistence_error = type(error).__name__
            logger.warning("Could not write prompt history: {}", self.persistence_error)
            return False

    async def persistence_safe_point(self) -> bool:
        """Wait for actual source bookkeeping; never save/discard the live draft."""
        async with self._append_lock:
            return self.persistence_error is None

    async def get_entry(self, index: int) -> HistoryEntry:
        """Get a history entry by shell-style index.

        Args:
            index: 0 for the live draft pseudo-entry, negative indexes for
                stored entries (-1 is the most recent).

        Returns:
            The history entry. Stored entries carry their persisted timestamp;
            the live draft pseudo-entry reports the current time.

        Raises:
            IndexError: When the index is out of range.
        """
        if index > 0:
            raise IndexError("History indices must be 0 or negative.")
        if not self._loaded:
            await self.load()
        if index == 0:
            return {"input": self.current, "timestamp": time.time()}
        try:
            return self._visible_entries()[index]
        except IndexError:
            raise IndexError(f"No history entry at index {index}") from None

    def complete(self, prefix: str) -> str | None:
        """Return the most recent entry starting with ``prefix``.

        Used for ghost-text suggestions; exact matches are excluded so a fully
        typed prompt never suggests itself.

        Args:
            prefix: The current input text.

        Returns:
            The matching entry, or None when no entry matches.
        """
        if not prefix:
            return None
        for entry in reversed(self._visible_entries()):
            text = entry["input"]
            if text.startswith(prefix) and text != prefix:
                return text
        return None


class TemporaryChatHistory(PromptHistory):
    """One Temporary Chat's prompts, in memory, over the saved history.

    Nothing typed in a Temporary Chat may reach disk, so its prompts are kept
    here and never enter a file job. Recall and suggestions in that chat also
    offer the saved history; no other chat reads this object. Saving the chat
    sends its later prompts to the saved history, while the ones typed before
    that stay in memory. The chat's session owns the object, so closing the
    chat drops it.
    """

    temporary = True

    def __init__(self, saved: PromptHistory, session: ConsoleChatSession) -> None:
        """Start an empty history for ``session``.

        Args:
            saved: The file-backed history shared by every saved chat.
            session: The Temporary Chat whose prompts this holds.
        """
        super().__init__(max_entries=saved.max_entries)
        self._saved = saved
        self._session = session
        self._merged: tuple[int, list[HistoryEntry]] | None = None

    @property
    def revision(self) -> int:
        """Counter that advances when this chat's or the saved entries change."""
        return self._saved.revision + self._revision

    def _visible_entries(self) -> list[HistoryEntry]:
        revision = self.revision
        if self._merged is None or self._merged[0] != revision:
            entries = heapq.merge(
                self._saved._entries, self._entries, key=lambda entry: entry["timestamp"]
            )
            self._merged = (revision, list(entries))
        return self._merged[1]

    async def load(self) -> None:
        """Load the saved history; this chat's own prompts are already here."""
        await self._saved.load()
        self._loaded = self._saved._loaded

    async def append(self, text: str) -> bool:
        """Record a prompt in memory, or on disk once the chat has been saved.

        Args:
            text: Prompt text to record.

        Returns:
            True when recorded, False for skipped entries or a failed write.
        """
        draft_revision = self._draft_revision
        if self._session.ephemeral:
            entries = self._visible_entries()
            if not text or (entries and entries[-1]["input"] == text):
                return False
            entry: HistoryEntry = {"input": text, "timestamp": time.time()}
            self._entries = (self._entries + [entry])[-self.max_entries :]
            self._revision += 1
        elif not await self._saved.append(text):
            return False
        if self._draft_revision == draft_revision:
            self._current = None
        return True

    async def persistence_safe_point(self) -> bool:
        """Report on the saved history, the only part with anything to persist."""
        return await self._saved.persistence_safe_point()


def chat_prompt_history(
    saved: PromptHistory | None, store: ConsoleChatStore, session_id: str | None
) -> PromptHistory | None:
    """Return the prompt history one chat reads from and records to.

    Args:
        saved: The file-backed history shared by every saved chat, if any.
        store: The store that owns the chat.
        session_id: The chat, or None when no chat is open.

    Returns:
        ``saved`` for a saved chat or no chat, and a Temporary Chat's own
        history for that chat. None when there is no history, or when the chat
        has closed: whether it was temporary is no longer known, so its prompt
        is recorded nowhere.
    """
    if saved is None or session_id is None:
        return saved
    session = next((row for row in store.sessions() if row.id == session_id), None)
    if session is None:
        return None
    if session.temporary_prompt_history is None:
        if not session.ephemeral:
            return saved
        session.temporary_prompt_history = TemporaryChatHistory(saved, session)
    return session.temporary_prompt_history
