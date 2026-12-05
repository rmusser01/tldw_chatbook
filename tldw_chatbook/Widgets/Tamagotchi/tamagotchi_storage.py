"""
Storage Adapters for Tamagotchi State Persistence

Provides multiple storage backends for saving tamagotchi state with recovery support.
"""

from abc import ABC, abstractmethod
import errno
import json
import os
import sqlite3
import stat
from pathlib import Path
from typing import Dict, Any, Optional
import logging

from tldw_chatbook.DB.private_sqlite import connect_private_sqlite
from tldw_chatbook.Backup_Recovery import raw_participants as raw
from tldw_chatbook.Backup_Recovery.settings_file_participants import pet_operation
from tldw_chatbook.Utils.timestamps import utc_now_iso

# Own sibling module, always shipped: a real ImportError here means
# validators.py is broken, and silently disabling state validation (which
# load_with_recovery then skips) is worse than failing loudly.
# Tier-2 review, slice S16.
from .validators import StateValidator

logger = logging.getLogger(__name__)


class StorageAdapter(ABC):
    """
    Abstract base class for storage implementations.

    All storage adapters must implement load, save, and delete methods.
    Includes state validation and recovery support.
    """

    def __init__(self, enable_recovery: bool = True):
        """
        Initialize storage adapter.

        Args:
            enable_recovery: Whether to enable automatic state recovery
        """
        self.enable_recovery = enable_recovery

    @abstractmethod
    def load(self, pet_id: str) -> Optional[Dict[str, Any]]:
        """
        Load pet state from storage.

        Args:
            pet_id: Unique identifier for the pet

        Returns:
            Dictionary of pet state or None if not found
        """
        pass

    @abstractmethod
    def save(self, pet_id: str, state: Dict[str, Any]) -> bool:
        """
        Save pet state to storage.

        Args:
            pet_id: Unique identifier for the pet
            state: Dictionary of pet state

        Returns:
            True if successful, False otherwise
        """
        pass

    @abstractmethod
    def delete(self, pet_id: str) -> bool:
        """
        Delete pet data from storage.

        Args:
            pet_id: Unique identifier for the pet

        Returns:
            True if successful, False otherwise
        """
        pass

    def list_pets(self) -> list[str]:
        """
        List all stored pet IDs.

        Returns:
            List of pet IDs
        """
        return []

    @pet_operation
    def load_with_recovery(
        self, pet_id: str, default_name: str = "Pet"
    ) -> Optional[Dict[str, Any]]:
        """
        Load pet state with automatic recovery on corruption.

        Args:
            pet_id: Unique identifier for the pet
            default_name: Default name for recovery

        Returns:
            Valid state dictionary or None
        """
        if not self.enable_recovery:
            return self.load(pet_id)

        try:
            state = self.load(pet_id)
            if state is None:
                return None

            # Validate the loaded state
            is_valid, error = StateValidator.validate_state(state)

            if is_valid:
                return state
            else:
                logger.warning(f"Corrupted state for {pet_id}: {error}")

                # Try to repair the state
                repaired = StateValidator.repair_state(state, default_name)
                logger.info(f"State repaired for {pet_id}")

                # Save the repaired state
                if self.save(pet_id, repaired):
                    logger.info(f"Repaired state saved for {pet_id}")

                return repaired

        except Exception as e:
            # Deliberately NOT a default state. Returning one made an
            # unreadable store indistinguishable from "no pet saved yet", and
            # the caller then decayed those defaults and saved them back --
            # publishing a transient read failure over the real progress.
            # A raise lets the caller skip the tick and try again in 30 s.
            logger.error(f"Error loading state for {pet_id}: {e}")
            raise

    def save_with_backup(self, pet_id: str, state: Dict[str, Any]) -> bool:
        """
        Save pet state with backup of previous state.

        Args:
            pet_id: Unique identifier for the pet
            state: Dictionary of pet state

        Returns:
            True if successful, False otherwise
        """
        # This is overridden in concrete implementations
        return self.save(pet_id, state)


class MemoryStorage(StorageAdapter):
    """
    In-memory storage for testing and temporary use.

    Data is lost when the application closes.
    """

    def __init__(self, enable_recovery: bool = True):
        """Initialize empty in-memory storage."""
        super().__init__(enable_recovery)
        self.data: Dict[str, Dict[str, Any]] = {}

    def load(self, pet_id: str) -> Optional[Dict[str, Any]]:
        """Load pet state from memory."""
        return self.data.get(pet_id)

    def save(self, pet_id: str, state: Dict[str, Any]) -> bool:
        """Save pet state to memory."""
        self.data[pet_id] = state.copy()
        return True

    def delete(self, pet_id: str) -> bool:
        """Delete pet from memory."""
        if pet_id in self.data:
            del self.data[pet_id]
            return True
        return False

    def list_pets(self) -> list[str]:
        """List all pet IDs in memory."""
        return list(self.data.keys())


class JSONStorage(StorageAdapter):
    """
    JSON file storage implementation with backup support.

    Stores all pets in a single JSON file with automatic backups.
    """

    def __init__(
        self, filepath: str, enable_recovery: bool = True, max_backups: int = 3
    ):
        """
        Initialize JSON storage.

        Args:
            filepath: Path to JSON file
            enable_recovery: Whether to enable state recovery
            max_backups: Maximum number of backup files to keep
        """
        super().__init__(enable_recovery)
        self.filepath = Path(filepath).expanduser()
        with raw.scope(self, "pet", writing=True) as operation:
            raw.mkdirs(operation)
            self.max_backups = max_backups
            self._prepare(operation)

    def _prepare(self, operation) -> None:
        """Create the store file when it is missing (inside the init scope)."""
        if not self.filepath.exists():
            self._write_data({})

    @pet_operation
    def _read_data(self) -> Dict[str, Dict[str, Any]]:
        """Read all data from JSON file."""
        try:
            if self.filepath.exists():
                with raw.file(raw.current_operation(), self.filepath, "r") as f:
                    return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.error("Error reading JSON storage: %s", e)
        return {}

    @pet_operation
    def _write_data(self, data: Dict[str, Dict[str, Any]]) -> bool:
        """Write all data to JSON file."""
        operation = raw.current_operation()
        temporary = raw.check(operation).temporary
        try:
            with raw.file(operation, temporary, "w") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            raw.replace(operation, temporary, self.filepath)
            return True
        except IOError as e:
            logger.error("Error writing JSON storage: %s", e)
            return False
        finally:
            raw.remove_temporary(operation, temporary)

    @pet_operation
    def load(self, pet_id: str) -> Optional[Dict[str, Any]]:
        """Load pet state from JSON file."""
        data = self._read_data()
        return data.get(pet_id)

    @pet_operation
    def _create_backup(self) -> None:
        """Create a backup of the current JSON file."""
        operation = raw.current_operation()
        state = raw.check(operation)
        if not self.filepath.exists():
            return
        try:
            with raw.file(operation, self.filepath, "r") as source:
                with raw.file(operation, state.backup_temporary, "w") as destination:
                    while chunk := source.buffer.read(1024 * 1024):
                        destination.buffer.write(chunk)
            identity = state.created_files[state.backup_temporary]
            raw.replace(operation, state.backup_temporary, state.backup)
            state.observed_files[state.backup] = identity
            self._cleanup_old_backups()
        except Exception as e:
            logger.warning(f"Failed to create backup: {e}")
        finally:
            raw.remove_temporary(operation, state.backup_temporary)

    @pet_operation
    def _cleanup_old_backups(self) -> None:
        """Prune only exact timestamp entries observed before mutation."""
        operation = raw.current_operation()
        state = raw.check(operation)
        backups = sorted(state.observed_files)
        for oldest in backups[:max(0, len(backups) - max(0, self.max_backups))]:
            raw.unlink(operation, oldest)
            logger.debug(f"Removed old backup: {oldest}")

    @pet_operation
    def save(self, pet_id: str, state: Dict[str, Any]) -> bool:
        """Save pet state to JSON file with backup."""
        # Create backup before saving
        if self.filepath.exists():
            self._create_backup()

        data = self._read_data()

        # Validate state before saving if recovery is enabled
        if self.enable_recovery:
            is_valid, error = StateValidator.validate_state(state)
            if not is_valid:
                logger.warning(f"Attempting to save invalid state: {error}")
                # Try to repair before saving
                state = StateValidator.repair_state(state, state.get("name", "Pet"))

        # Add timestamp
        state_with_timestamp = state.copy()
        state_with_timestamp["last_saved"] = utc_now_iso()

        data[pet_id] = state_with_timestamp
        return self._write_data(data)

    @pet_operation
    def delete(self, pet_id: str) -> bool:
        """Delete pet from JSON file."""
        data = self._read_data()
        if pet_id in data:
            del data[pet_id]
            return self._write_data(data)
        return False

    @pet_operation
    def list_pets(self) -> list[str]:
        """List all pet IDs in JSON file."""
        data = self._read_data()
        return list(data.keys())


class SQLiteStorage(StorageAdapter):
    """
    SQLite database storage implementation with recovery support.

    Provides robust storage with better performance for multiple pets.
    """

    def __init__(self, db_path: str | Path, enable_recovery: bool = True):
        """
        Initialize SQLite storage.

        Args:
            db_path: Path to SQLite database file
            enable_recovery: Whether to enable state recovery
        """
        super().__init__(enable_recovery)
        self.db_path = Path(db_path).expanduser()
        self._memory_conn: sqlite3.Connection | None = None
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        """Open this storage's registered private SQLite target.

        No import site outside this module was found for `SQLiteStorage`
        (only `private_sqlite.py`'s owner-policy registry references
        "tamagotchi.sqlite") -- this class appears dormant/unmounted. Paired
        WAL+NORMAL here anyway per task-15465: mechanical, harmless, and
        correct if it is ever wired up.
        """
        if str(self.db_path) == ":memory:":
            if self._memory_conn is None:
                self._memory_conn = connect_private_sqlite(
                    "tamagotchi.sqlite",
                    self.db_path,
                )
                # synchronous is harmless (and a no-op performance-wise) on
                # an in-memory database; set for uniformity with the
                # file-backed branch below (task-15465).
                self._memory_conn.execute("PRAGMA synchronous = NORMAL")
                # task-22224: this branch HOLDS its connection, so it needs
                # true autocommit (see Library_Ingest_Jobs_DB.py's module
                # docstring, the store template). Safe: every write in this
                # class is a single statement inside ``with conn:``, whose
                # commit-on-exit becomes a harmless no-op.
                self._memory_conn.isolation_level = None
            return self._memory_conn
        conn = connect_private_sqlite("tamagotchi.sqlite", self.db_path)
        conn.execute("PRAGMA journal_mode = WAL")
        # NORMAL is safe under WAL (app-crash-safe; only an OS/power crash
        # can lose the last commit, acceptable for this local pet-state
        # store) and avoids an fsync per commit. This DB opens a fresh
        # connection per operation, so synchronous must be re-applied on
        # every open, not just the first (task-15465).
        conn.execute("PRAGMA synchronous = NORMAL")
        # task-22224: autocommit for uniformity with the held ``:memory:``
        # branch above (single-statement writes make it behavior-preserving).
        conn.isolation_level = None
        return conn

    def close(self) -> None:
        """Close the persistent in-memory connection, when present."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    def _init_db(self) -> None:
        """Initialize database schema."""
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tamagotchis (
                    pet_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    happiness REAL DEFAULT 50,
                    hunger REAL DEFAULT 50,
                    energy REAL DEFAULT 50,
                    health REAL DEFAULT 100,
                    age REAL DEFAULT 0,
                    personality TEXT DEFAULT 'balanced',
                    is_alive BOOLEAN DEFAULT 1,
                    total_interactions INTEGER DEFAULT 0,
                    sprite_theme TEXT DEFAULT 'emoji',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    extra_data TEXT  -- JSON field for additional data
                )
            """)

            # Create index for faster queries
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_tamagotchis_updated 
                ON tamagotchis(updated_at)
            """)

    def load(self, pet_id: str) -> Optional[Dict[str, Any]]:
        """Load pet state from database."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM tamagotchis WHERE pet_id = ?", (pet_id,)
            )
            row = cursor.fetchone()

            if row:
                state = dict(row)

                # Parse extra_data JSON if present
                if state.get("extra_data"):
                    try:
                        extra = json.loads(state["extra_data"])
                        state.update(extra)
                    except json.JSONDecodeError:
                        pass

                # Remove internal fields
                state.pop("extra_data", None)
                state.pop("created_at", None)
                state.pop("updated_at", None)

                return state

        return None

    def save(self, pet_id: str, state: Dict[str, Any]) -> bool:
        """Save pet state to database."""
        try:
            # Separate known fields from extra data
            known_fields = {
                "name",
                "happiness",
                "hunger",
                "energy",
                "health",
                "age",
                "personality",
                "is_alive",
                "total_interactions",
                "sprite_theme",
            }

            # Extract known fields
            db_fields = {k: state[k] for k in known_fields if k in state}
            db_fields["pet_id"] = pet_id

            # Store remaining fields as JSON
            extra_data = {
                k: v
                for k, v in state.items()
                if k not in known_fields and k != "pet_id"
            }

            if extra_data:
                db_fields["extra_data"] = json.dumps(extra_data)
            else:
                db_fields["extra_data"] = None

            with self._connect() as conn:
                # Build query dynamically based on available fields
                fields = list(db_fields.keys())
                placeholders = ["?" for _ in fields]

                # Use INSERT OR REPLACE for upsert
                query = f"""
                    INSERT OR REPLACE INTO tamagotchis 
                    ({", ".join(fields)}, updated_at)
                    VALUES ({", ".join(placeholders)}, CURRENT_TIMESTAMP)
                """

                conn.execute(query, list(db_fields.values()))

            return True

        except Exception as e:
            logger.error("Error saving to SQLite: %s", e)
            return False

    def delete(self, pet_id: str) -> bool:
        """Delete pet from database."""
        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    "DELETE FROM tamagotchis WHERE pet_id = ?", (pet_id,)
                )
                return cursor.rowcount > 0
        except Exception as e:
            logger.error("Error deleting from SQLite: %s", e)
            return False

    def list_pets(self) -> list[str]:
        """List all pet IDs in database."""
        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    "SELECT pet_id FROM tamagotchis ORDER BY updated_at DESC"
                )
                return [row[0] for row in cursor.fetchall()]
        except Exception as e:
            logger.error("Error listing pets: %s", e)
            return []

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about stored pets.

        Returns:
            Dictionary with statistics
        """
        try:
            with self._connect() as conn:
                stats = {}

                # Total pets
                cursor = conn.execute("SELECT COUNT(*) FROM tamagotchis")
                stats["total_pets"] = cursor.fetchone()[0]

                # Alive pets
                cursor = conn.execute(
                    "SELECT COUNT(*) FROM tamagotchis WHERE is_alive = 1"
                )
                stats["alive_pets"] = cursor.fetchone()[0]

                # Average stats
                cursor = conn.execute("""
                    SELECT 
                        AVG(happiness) as avg_happiness,
                        AVG(hunger) as avg_hunger,
                        AVG(energy) as avg_energy,
                        AVG(health) as avg_health,
                        AVG(age) as avg_age
                    FROM tamagotchis
                    WHERE is_alive = 1
                """)
                row = cursor.fetchone()
                if row[0] is not None:
                    stats["averages"] = {
                        "happiness": round(row[0], 1),
                        "hunger": round(row[1], 1),
                        "energy": round(row[2], 1),
                        "health": round(row[3], 1),
                        "age": round(row[4], 1),
                    }

                # Most common personality
                cursor = conn.execute("""
                    SELECT personality, COUNT(*) as count
                    FROM tamagotchis
                    GROUP BY personality
                    ORDER BY count DESC
                    LIMIT 1
                """)
                row = cursor.fetchone()
                if row:
                    stats["most_common_personality"] = row[0]

                return stats

        except Exception as e:
            logger.error("Error getting statistics: %s", e)
            return {}


#: Owner limit of the pet files (``tamagotchi.config``); a larger old file is
#: not copied.
_SHARED_PETS_LIMIT = 16 * 1024**2


def _shared_pets_path() -> Path:
    """The one pet file every profile shared before TASK-42000. Read only."""
    base = Path(os.environ.get("APPDATA", "~")) if os.name == "nt" else Path("~/.config")
    return base.expanduser() / "tldw_chatbook" / "tamagotchi_pets.json"


def _read_shared_pets() -> Dict[str, Any]:
    """Return the old shared pets, or ``{}`` when there is nothing to copy.

    A link is never followed and a FIFO never blocks; a link, a non-file (a
    directory too), an oversized file or bytes that are not a JSON object count
    as nothing to copy.

    Raises:
        OSError: The file exists but could not be read. Nothing has been
            written, so the next start tries again.
    """
    path = _shared_pets_path()
    try:
        fd = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
        )
    except FileNotFoundError:
        return {}
    except OSError as error:
        # ELOOP is a link. Windows refuses to open a directory with
        # PermissionError, as it does a locked file (TASK-42023).
        if error.errno != errno.ELOOP and not os.path.isdir(path):
            raise
        fd = None
    data = b""
    if fd is not None:
        try:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                with open(fd, "rb", closefd=False) as stream:
                    data = stream.read(_SHARED_PETS_LIMIT + 1)
        finally:
            os.close(fd)
    try:
        pets = json.loads(data) if 0 < len(data) <= _SHARED_PETS_LIMIT else None
    except ValueError:
        pets = None
    if not isinstance(pets, dict):
        logger.warning("Old shared pet file not copied: not a readable pet file")
        return {}
    return pets


class ConfigFileStorage(JSONStorage):
    """The footer pet's store, in the profile's config folder (TASK-42000).

    ``tamagotchi_pets.json`` and its dated copies sit beside the profile's
    ``config.toml``, where the ``tamagotchi.config`` backup owner finds them.
    The first time it runs in a profile, the store copies the old shared pet
    file once, and only when the profile has no pet files of its own. The
    ``tamagotchi_pets.seeded`` marker beside them records that this happened,
    so pets a restore or the user removed later never come back from it.
    """

    def __init__(self):
        from tldw_chatbook import config
        from tldw_chatbook.Utils.path_validation import validate_path

        folder = config._get_effective_config_path().parent
        filepath = folder / "tamagotchi_pets.json"
        # A link must not lead the pet file outside the profile's folder. The
        # folder itself may be dot-named (TLDW_CONFIG_PATH=~/.tldw/config.toml).
        validate_path(filepath, folder, allow_hidden=True)
        super().__init__(str(filepath))

    def _prepare(self, operation) -> None:
        """Copy the old shared pets once, then record that with the marker."""
        marker = self.filepath.with_suffix(".seeded")
        if marker.exists():
            return super()._prepare(operation)
        state = raw.check(operation)
        if not self.filepath.exists():
            # A dated copy is the profile's own: it already has pet files.
            pets = {} if state.observed_files else _read_shared_pets()
            if not self._write_data(pets):
                raise OSError(errno.EIO, "pet file was not written")
        temporary = state.temporary
        try:
            with raw.file(operation, temporary, "w") as stream:
                stream.write("{}\n")
            raw.replace(operation, temporary, marker)
        finally:
            raw.remove_temporary(operation, temporary)
