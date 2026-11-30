"""The native Personal Context repository adapter for backup and restore."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Event

from tldw_chatbook.Backup_Recovery.models import (
    StorageItem,
    discovery_context,
    storage_logical_id,
)
from tldw_chatbook.DB.recovery_sqlite import _SQLiteDeclaration

from . import recovery as _recovery


class _Repository(_SQLiteDeclaration):
    def _state(self, connection) -> tuple[str, ...]:
        from tldw_chatbook.DB.recovery_sqlite import _validate_sqlite

        issues = _validate_sqlite(
            connection,
            self.versions,
            self.schemas,
            version_query=_recovery.VERSION_QUERY,
        )
        if issues:
            return issues
        # Mid-link state is never captured (decision 7).
        if connection.execute(
            "SELECT 1 FROM first_link_freeze UNION ALL "
            "SELECT 1 FROM first_link_rebaseline_commit LIMIT 1"
        ).fetchone():
            return (_recovery.FIRST_LINK_IN_PROGRESS,)
        return ()

    def validate(self, candidate: Path) -> tuple[str, ...]:
        import sqlite3

        from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

        try:
            with closing(
                connect_private_sqlite(
                    "recovery.personal_context.repository", candidate, read_only=True
                )
            ) as connection:
                return self._state(connection)
        except (OSError, ValueError, sqlite3.Error):
            return ("personal_context_validation_unavailable",)

    def discover(self, config) -> tuple[StorageItem, ...]:
        items = super().discover(config)
        item = items[0]
        if item.status != "included":
            return items
        issues = self.validate(item.path)
        if not issues:
            return items
        if issues != (_recovery.FIRST_LINK_IN_PROGRESS,):
            return (replace(item, status="unsupported"),)
        return (
            replace(item, status="unavailable"),
            StorageItem(
                _recovery.OWNER,
                storage_logical_id(
                    discovery_context(config), _recovery.OWNER, "first_link"
                ),
                None,
                "unavailable",
                item.dependencies,
            ),
        )

    def capture(self, item: StorageItem, destination: Path, cancel: Event) -> None:
        from tldw_chatbook.DB.private_sqlite import copy_private_sqlite
        from tldw_chatbook.DB.recovery_sqlite import _checked_capture

        with _checked_capture(
            self.owner_id, item, destination, cancel, self.validate
        ) as guard:
            # Mid-link state is refused before a byte is copied, not after.
            if _recovery.FIRST_LINK_IN_PROGRESS in self.validate(item.path):
                raise ValueError(_recovery.FIRST_LINK_IN_PROGRESS)
            copy_private_sqlite(
                "recovery.personal_context.repository",
                item.path,
                destination,
                progress_guard=guard,
            )
