"""Installed artwork roots and exact retained/current core asset dependencies."""

import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from tldw_chatbook.Backup_Recovery.config_adapter import _Definition
from tldw_chatbook.Backup_Recovery.models import (
    OwnerAdapter,
    StorageItem,
    discovery_context,
    storage_logical_id,
)
from tldw_chatbook.Backup_Recovery.profile_paths import database_path, user_data_dir
from tldw_chatbook.Backup_Recovery.recovery_files import _tree_member_id
from tldw_chatbook.DB.private_sqlite_process import HelperTimeoutError
from tldw_chatbook.Utils.path_validation import validate_recovery_relative_path

# Owners whose persona_visual_assets locators are profile-relative ("<leaf>/...").
# Actor Pack activation publishes persona images under actor_packs/ (TASK-39116);
# persona.assets keeps every other row, so a stray locator still fails there.
_PERSONA_ROW_OWNERS = frozenset({"persona.assets", "persona.actor_packs"})


class _Assets(_Definition):
    def validate_restore_dependencies(self, item, candidate, candidates, *, topology):
        """Validate a semantic root using archived relative asset relationships."""
        from tldw_chatbook.Backup_Recovery.storage_admission import (
            _digest_recovery_file,
        )

        meta = item.metadata
        if (
            item.owner != self.owner_id
            or meta is None
            or topology.get(item.logical_id)
            != (meta.root_id, meta.parent_id, meta.relative_path, meta.kind)
        ):
            return ("invalid_dependency_context",)
        if meta.kind != "directory" or meta.parent_id is not None:
            return ()  # Root validation covers every referenced descendant.
        parts = item.logical_id.split(":")
        if len(parts) != 3 or parts[0] != "profile" or parts[2] != self.owner_id:
            return ("invalid_dependency_context",)
        core_key = f"profile:{parts[1]}:db.chachanotes.primary"
        if core_key not in item.dependencies or core_key not in candidates:
            return ("dependency_unavailable",)
        try:
            located = {}
            for key in set(item.dependencies) & candidates.keys() & topology.keys():
                root, _parent, relative, kind = topology[key]
                if root == meta.root_id and kind == "file":
                    located.setdefault(relative, []).append(key)
            for locator, size, digest in self._references(candidates[core_key]):
                validate_recovery_relative_path(locator)
                relative = Path(locator)
                if self.owner_id in _PERSONA_ROW_OWNERS:
                    relative = relative.relative_to(self.leaf)
                keys = located.get(relative.as_posix(), ())
                if len(keys) != 1:
                    return ("dependency_unavailable",)
                actual = _digest_recovery_file(
                    self.owner_id, candidates[keys[0]], max_bytes=self.max_bytes
                )
                if size is not None and actual != (size, digest):
                    return ("asset_digest_mismatch",)
            return ()
        except HelperTimeoutError:  # not an asset problem (TASK-49520)
            raise
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            return ("asset_dependency_unavailable",)

    def _references(self, candidate):
        from tldw_chatbook.DB.private_sqlite import connect_private_sqlite
        from tldw_chatbook.DB.recovery_core import core_adapters

        core = next(
            a for a in core_adapters() if a.owner_id == "db.chachanotes.primary"
        )
        if core.validate(candidate):
            raise ValueError("asset_core_unavailable")
        with closing(
            connect_private_sqlite("recovery.files.persona", candidate, read_only=True)
        ) as connection:
            from tldw_chatbook.Backup_Recovery.mobile_preview_budget import (
                connection_budget,
                table_cost,
            )

            budget = connection_budget(connection)
            if self.owner_id in _PERSONA_ROW_OWNERS:
                table_cost(
                    connection,
                    "persona_visual_assets",
                    ("storage_relpath", "bytes", "sha256"),
                    copies=3,
                )
                references = []
                for row in connection.execute(
                    "SELECT storage_relpath,bytes,sha256 FROM persona_visual_assets"
                ):
                    validate_recovery_relative_path(row[0])
                    # Same test as the core's dependency query (recovery_core).
                    if row[0].startswith("actor_packs/") != (
                        self.owner_id == "persona.actor_packs"
                    ):
                        continue
                    references.append(row)
                    if len(references) > 100_000:
                        raise ValueError("asset_reference_limit")
                return tuple(references)
            source_kind = (
                "builtin"
                if self.owner_id == "persona.visual_identity_builtin"
                else "manual"
            )
            if budget is not None:
                budget.reserve(2048)
                count, size = connection.execute(
                    "SELECT count(*),coalesce(sum(coalesce(length(CAST(a.storage_relpath AS BLOB)),0)+"
                    "coalesce(length(CAST(a.sha256 AS BLOB)),0)+coalesce(length(CAST(a.preview_relpath AS BLOB)),0)+"
                    "coalesce(length(CAST(p.source_kind AS BLOB)),0)),0) FROM visual_identity_assets a "
                    "JOIN visual_identity_pack_versions v ON a.pack_version_id=v.id JOIN visual_identity_packs p ON v.pack_id=p.id"
                ).fetchone()
                if count > 100_000:
                    raise ValueError("asset_reference_limit")
                budget.reserve(256 + 1024 * count + 16 * size)
            rows = connection.execute(
                "SELECT a.storage_relpath,a.bytes,a.sha256,a.preview_relpath,p.source_kind FROM visual_identity_assets a JOIN visual_identity_pack_versions v ON a.pack_version_id=v.id JOIN visual_identity_packs p ON v.pack_id=p.id"
            )
            references = []
            for count, (locator, size, digest, preview, kind) in enumerate(rows):
                if count >= 100_000:
                    raise ValueError("asset_reference_limit")
                if kind not in {"manual", "builtin"}:
                    raise ValueError("unsupported_visual_source_kind")
                if kind != source_kind:
                    continue
                validate_recovery_relative_path(locator)
                references.append((locator, size, digest))
                if preview is not None:
                    # No installed digest field for preview locators. Require
                    # their bytes; the capture manifest supplies their digest.
                    validate_recovery_relative_path(preview)
                    references.append((preview, None, None))
                if len(references) > 100_000:
                    raise ValueError("asset_reference_limit")
            return tuple(references)

    def _root(self, config):
        return (
            Path(__file__).parents[1] / "assets"
            if self.owner_id == "persona.visual_identity_builtin"
            else user_data_dir(config) / self.leaf
        )

    def _base_entries(self, config):
        if self.owner_id != "persona.visual_identity_builtin":
            return super().discover(config)
        context = discovery_context(config)
        root = self._root(config)
        try:
            references = self._references(database_path(config, "chachanotes_db_path"))
        except HelperTimeoutError:  # not an asset problem (TASK-49520)
            raise
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            # TASK-41125: an unreadable core leaves the selection unknown. Keep
            # the root the core depends on, blocking, as the other persona
            # owners do; discover() adds the references_unavailable item. It
            # claims no path: every profile shares the package's folder, so two
            # profiles would report undeclared_alias (TASK-41034).
            references, status, declared = (), "unavailable", None
        else:
            status, declared = "unused", root
        selected = frozenset(locator for locator, _, _ in references)
        if not selected:
            return (
                StorageItem(
                    self.owner_id,
                    storage_logical_id(context, self.owner_id),
                    declared,
                    status,
                    (),
                ),
            )
        return self._tree(config, root, selected_paths=selected)

    def _path(self, root, value):
        validate_recovery_relative_path(value)
        if not value:
            raise ValueError("invalid_asset_locator")
        if self.owner_id in _PERSONA_ROW_OWNERS:
            path = root.parent / value
        else:
            path = root / value
        path.relative_to(root)
        return path

    def discover(self, config):
        from tldw_chatbook.Backup_Recovery.storage_admission import (
            _digest_recovery_file,
        )

        context = discovery_context(config)
        root = self._root(config)
        entries = []
        try:
            entries = list(self._base_entries(config))
            if entries:
                entries[0] = replace(
                    entries[0],
                    dependencies=tuple(
                        dict.fromkeys(
                            (
                                *entries[0].dependencies,
                                storage_logical_id(context, "db.chachanotes.primary"),
                            )
                        )
                    ),
                )
            by_path = {item.path: index for index, item in enumerate(entries)}
            references = self._references(database_path(config, "chachanotes_db_path"))
            required = []
            for locator, size, digest in references:
                path = self._path(root, locator)
                key = _tree_member_id(context, self.owner_id, root, path)
                required.append(key)
                if path not in by_path:
                    entries.append(
                        StorageItem(
                            self.owner_id,
                            key,
                            path,
                            "missing_required",
                            (storage_logical_id(context, self.owner_id),),
                        )
                    )
                    continue
                index = by_path[path]
                item = entries[index]
                if item.status != "included":
                    continue
                actual = _digest_recovery_file(
                    self.owner_id, path, max_bytes=self.max_bytes
                )
                if size is not None and actual != (size, digest):
                    entries[index] = replace(item, status="unsupported")
            if entries and required:
                entries[0] = replace(
                    entries[0],
                    dependencies=tuple(
                        dict.fromkeys((*entries[0].dependencies, *required))
                    ),
                )
        except HelperTimeoutError:  # not an asset problem (TASK-49520)
            raise
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            entries.append(
                StorageItem(
                    self.owner_id,
                    storage_logical_id(
                        context, self.owner_id, "references_unavailable"
                    ),
                    None,
                    "unsupported",
                    (),
                )
            )
        return tuple(entries)

    def validate_dependencies(self, item, candidate, candidates):
        """Validate the semantic directory root's declared core and payload edges.

        Capture/restore consumers must validate included_directory items too;
        creating topology instead of copying a file does not bypass this check.
        """
        from tldw_chatbook.Backup_Recovery.models import DiscoveryContext
        from tldw_chatbook.Backup_Recovery.storage_admission import (
            _digest_recovery_file,
        )

        parts = item.logical_id.split(":")
        if (
            len(parts) != 3
            or parts[0] != "profile"
            or parts[2] != self.owner_id
            or item.path is None
        ):
            return ("invalid_dependency_context",)
        core_key = f"profile:{parts[1]}:db.chachanotes.primary"
        if core_key not in item.dependencies or core_key not in candidates:
            return ("dependency_unavailable",)
        context = DiscoveryContext(Path("/unused-config"), parts[1])
        try:
            for locator, size, digest in self._references(candidates[core_key]):
                source_path = self._path(item.path, locator)
                key = _tree_member_id(context, self.owner_id, item.path, source_path)
                if key not in item.dependencies or key not in candidates:
                    return ("dependency_unavailable",)
                actual = _digest_recovery_file(
                    self.owner_id, candidates[key], max_bytes=self.max_bytes
                )
                if size is not None and actual != (size, digest):
                    return ("asset_digest_mismatch",)
            return ()
        except HelperTimeoutError:  # not an asset problem (TASK-49520)
            raise
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            return ("asset_dependency_unavailable",)


def recovery_adapters() -> tuple[OwnerAdapter, ...]:
    return (
        _Assets("persona.assets", leaf="persona_visual", tree=True),
        _Assets("persona.actor_packs", leaf="actor_packs", tree=True),
        _Assets(
            "persona.visual_identity",
            leaf="visual_identities",
            tree=True,
        ),
        _Assets(
            "persona.visual_identity_builtin",
            leaf="assets",
            location="package",
            tree=True,
        ),
    )
