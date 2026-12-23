"""Installed recovery declaration for profile-owned subscriptions audio."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import re
import stat
from typing import TYPE_CHECKING

from tldw_chatbook.Backup_Recovery.models import (
    DISCOVERY_CONTEXT_KEY,
    DiscoveryContext,
    OwnerAdapter,
    StorageItem,
)
from tldw_chatbook.Backup_Recovery.profile_paths import database_path, user_data_dir
from tldw_chatbook.Backup_Recovery.recovery_files import (
    _ARTICLE_KEY,
    _RawDeclaration,
    article_id,
    article_tree,
    unplayable_claim,
)
from tldw_chatbook.Backup_Recovery.native_files import pinned_directory
from tldw_chatbook.Utils.platform_files import os

if TYPE_CHECKING:
    from tldw_chatbook.Backup_Recovery.archive_models import ArchiveManifest


_OWNER = "subscriptions.assets"


def article_member(item: StorageItem | None) -> bool:
    """Recognize the installed flat article payload and its exact selecting edges."""
    if (
        item is None
        or item.owner != _OWNER
        or item.status != "included"
        or item.metadata is None
        or item.path is None
    ):
        return False
    parts = item.logical_id.split(":")
    meta = item.metadata
    if (
        len(parts) != 4
        or parts[0] != "profile"
        or parts[2] != _OWNER
        or not _ARTICLE_KEY.fullmatch(meta.relative_path)
    ):
        return False
    root = article_id(parts[1])
    return (
        meta.kind == "file"
        and meta.parent_id == meta.root_id == root
        and item.path.name == meta.relative_path
        and item.logical_id == article_id(parts[1], meta.relative_path)
        and set(item.dependencies)
        == {root, f"profile:{parts[1]}:config", f"profile:{parts[1]}:db.subscriptions"}
    )


def partition_article_members(items: Sequence[StorageItem]) -> tuple[StorageItem, ...]:
    """Project the live physical census onto the selected DBs' verified rows.

    Ready rows claim their file. A file whose only claim is a deleted, missing or
    unfinished row is excluded: it can no longer be played, and may be impossible
    to remove here, so it must not block every later complete backup. A file no
    selected DB knows may belong to another profile and stays unsupported.
    """
    by_id = {row.logical_id: row for row in items}
    aliases = {}
    claims = {}
    groups = {}
    for row in items:
        if row.shared_group:
            aliases.setdefault(row.shared_group, set()).add(row.logical_id)
        if row.owner == "db.subscriptions" and row.status == "included":
            claims[row.logical_id] = set(row.dependencies)
        if article_member(row):
            groups.setdefault(row.shared_group or row.logical_id, []).append(row)
    omitted = set()
    projected = {
        row.logical_id: replace(
            row,
            dependencies=tuple(
                key
                for key in row.dependencies
                if ":article_audio-unplayable-" not in key
            ),
        )
        for row in items
        if row.logical_id in claims
    }
    for rows in groups.values():
        owners = []
        unplayable = []
        parents = set()
        observed = {row.metadata.root_id for row in rows}
        consistent = len(observed) == len(rows) and aliases.get(
            rows[0].shared_group, {rows[0].logical_id}
        ) == {row.logical_id for row in rows}
        for row in rows:
            profile = row.logical_id.split(":")[1]
            root = by_id.get(row.metadata.root_id)
            config_id = f"profile:{profile}:config"
            dependencies = claims.get(f"profile:{profile}:db.subscriptions", ())
            if (
                root is None
                or root.status != "included_directory"
                or root.owner != _OWNER
                or root.path != row.path.parent
                or root.dependencies != (config_id,)
                or aliases.get(root.shared_group, {root.logical_id}) != observed
            ):
                consistent = False
                break
            parents.add(
                (root.shared_group or root.logical_id, root.path, row.path.name)
            )
            if config_id in dependencies and row.logical_id in dependencies:
                owners.append(row)
            elif (
                config_id in dependencies
                and unplayable_claim(profile, row.path.name) in dependencies
            ):
                unplayable.append(replace(row, status="intentionally_excluded"))
        owners = owners or unplayable
        if consistent and len(owners) == 1 and len(parents) == 1:
            (owner,) = owners
            projected[owner.logical_id] = replace(owner, shared_group=None)
            omitted.update(
                row.logical_id for row in rows if row.logical_id != owner.logical_id
            )
        else:
            for row in rows:
                projected[row.logical_id] = replace(row, status="unsupported")
    return tuple(
        projected.get(row.logical_id, row)
        for row in items
        if row.logical_id not in omitted
    )


def _partition_member_names(root, rows, producers):
    """Check a declared partition's complete DB edges before accepting any union."""
    key = root.logical_id
    profile = key.split(":")[1]
    config_id = f"profile:{profile}:config"
    db_id = f"profile:{profile}:db.subscriptions"
    database = producers.get(db_id)
    config = producers.get(config_id)
    if (
        root.synthetic
        or root.root_id != key
        or root.parent_id is not None
        or root.relative_path
        or producers[key].status != "included_directory"
        or producers[key].dependencies != (config_id,)
        or config is None
        or config.owner_id != "config"
        or config.status != "included"
        or database is None
        or database.owner_id != "db.subscriptions"
        or database.status != "included"
        or config_id not in database.dependencies
        or {k for k in database.dependencies if k.startswith(key + "-")}
        != {row.logical_id for row in rows}
    ):
        raise ValueError("unverified_article_root_group")
    names = set()
    for row in rows:
        item = producers.get(row.logical_id)
        name = row.relative_path
        if (
            item is None
            or item.owner_id != _OWNER
            or item.status != "included"
            or item.shared_group
            or getattr(row, "owner_id", None) != _OWNER
            or row.parent_id != key
            or not _ARTICLE_KEY.fullmatch(name)
            or row.logical_id != article_id(profile, name)
            or set(item.dependencies) != {key, db_id, config_id}
            or name in names
        ):
            raise ValueError("unverified_article_root_group")
        names.add(name)
    return names


def shared_article_roots(doc: ArchiveManifest) -> dict[str, str]:
    """Recognize disjoint, DB-selected article partitions of one declared directory."""
    producers = {row.logical_id: row for row in doc.producer_inventory}
    groups = {}
    for directory in doc.directories:
        key = directory.logical_id
        parts = key.split(":")
        declaration = producers.get(key)
        if (
            len(parts) == 4
            and key == article_id(parts[1])
            and declaration
            and declaration.owner_id == _OWNER
            and declaration.shared_group
        ):
            groups.setdefault(declaration.shared_group, []).append(directory)
    if not groups:
        return {}
    members = {}
    for row in (*doc.directories, *doc.files):
        if row.logical_id != row.root_id:
            members.setdefault(row.root_id, []).append(row)
    group_ids = {}
    for row in producers.values():
        if row.shared_group in groups:
            group_ids.setdefault(row.shared_group, set()).add(row.logical_id)
    aliases = {}
    for group, roots in groups.items():
        if len(roots) < 2 or {r.logical_id for r in roots} != group_ids[group]:
            raise ValueError("unverified_article_root_group")
        names = set()
        for root in roots:
            partition = _partition_member_names(
                root, members.get(root.logical_id, ()), producers
            )
            if root.metadata != roots[0].metadata or not names.isdisjoint(partition):
                raise ValueError("unverified_article_root_group")
            names.update(partition)
        aliases.update((r.logical_id, roots[0].logical_id) for r in roots)
    return aliases


def _inspect_local_companion(path, observe=None):
    """Validate a bounded private receipt and retain its named identity across observation."""
    from .article_playback_receipt import RECEIPT_SIZE, decode_predecessor

    with pinned_directory(path.parent) as parent:
        fd = os.open(
            path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
        )
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
                or info.st_size not in (0, RECEIPT_SIZE)
            ):
                raise ValueError("unsafe_listening_lock")
            named = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if not os.path.samestat(info, named):
                raise ValueError("listening_lock_changed")
            payload = os.read(fd, RECEIPT_SIZE + 1)
            if len(payload) != info.st_size:
                raise ValueError("listening_lock_changed")
            previous = decode_predecessor(payload)
            if previous is not None and observe is not None:
                observe(previous)
            os.lseek(fd, 0, os.SEEK_SET)
            final = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if (
                not os.path.samestat(final, info)
                or (final.st_mtime_ns, final.st_size)
                != (info.st_mtime_ns, info.st_size)
                or os.read(fd, RECEIPT_SIZE + 1) != payload
            ):
                raise ValueError("listening_lock_changed")
        finally:
            os.close(fd)


def recheck_listening_destinations(target, mutations):
    """Discharge only device-local companions for the affected installed destinations."""
    owners = {"db.subscriptions", _OWNER}
    paths = {path for _, path in mutations}
    parents = {parent for path in paths for parent in path.parents}
    profiles = set()
    for key, _ in mutations:
        fields = key.split(":", 3)
        if len(fields) >= 3 and fields[0] == "profile" and fields[2] in owners:
            profiles.add(fields[1])

    databases = {}
    companions = {}
    for row in target.items:
        if row.owner not in owners or row.path is None:
            continue
        fields = row.logical_id.split(":", 3)
        if len(fields) < 3 or fields[0] != "profile" or fields[2] != row.owner:
            raise ValueError("previous_player_unconfirmed")
        profile = fields[1]
        if row.owner == "db.subscriptions" and len(fields) == 3:
            databases[profile] = row.path
        elif row.owner == _OWNER and fields[3:] == ["listening_lock"]:
            companions[profile] = row
        if (
            row.path in paths
            or row.path in parents
            or not paths.isdisjoint(row.path.parents)
        ):
            profiles.add(profile)

    from tldw_chatbook.TTS.controlled_wav_profile import wait_for_predecessor

    for profile in profiles.intersection(databases.keys() | companions.keys()):
        database = databases.get(profile)
        if database is None:
            raise ValueError("previous_player_unconfirmed")
        path = database.with_name(database.name + ".article-listening.lock")
        companion = companions.get(profile)
        if companion is not None and (
            companion.path != path or companion.status != "intentionally_excluded"
        ):
            raise ValueError("previous_player_unconfirmed")
        try:
            _inspect_local_companion(path, wait_for_predecessor)
        except FileNotFoundError:
            if companion is not None and companion.metadata is not None:
                raise ValueError("previous_player_unconfirmed") from None
        except (OSError, ValueError, RuntimeError):
            raise ValueError("previous_player_unconfirmed") from None


class _BriefingAudio(_RawDeclaration):
    def absent_target_ids(
        self, source, declaration, producers, context, configured, target
    ):
        """Only a complete installed root observation can cover a source root absence."""
        from tldw_chatbook.Backup_Recovery.recovery_files import _tree_member_id

        prefix = f"profile:{source}:{self.owner_id}"
        if (
            declaration.owner_id != self.owner_id
            or declaration.status != "unused"
            or declaration.shared_group
            or declaration.dependencies != (f"profile:{source}:config",)
        ):
            raise ValueError("selected_absence_mapping_required")
        configured = {**configured, DISCOVERY_CONTEXT_KEY: context}
        source_root = article_id(source)
        if declaration.logical_id == source_root:
            if any(row.logical_id.startswith(source_root + "-") for row in producers):
                raise ValueError("selected_absence_mapping_required")
            root = user_data_dir(configured) / "article_audio"
            observed = article_tree(configured, root)
        else:
            # All legacy briefing entries use opaque hashes, and detached
            # acquisition also has a bare absent root. A root absent on the
            # source cannot have any other legacy children in its inventory.
            legacy = [
                row
                for row in producers
                if row.owner_id == self.owner_id
                and (
                    row.logical_id == prefix
                    or re.fullmatch(re.escape(prefix) + ":[0-9a-f]{64}", row.logical_id)
                )
            ]
            if legacy != [declaration]:
                raise ValueError("selected_absence_mapping_required")
            root = user_data_dir(configured) / "briefing_audio"
            observed = self._tree(configured, root)
            same_location = _tree_member_id(
                DiscoveryContext(context.config_path, source), self.owner_id, root, root
            )
            if (
                observed[0].status != "unused"
                and declaration.logical_id != same_location
            ):
                raise ValueError("selected_absence_mapping_required")

        root_id = observed[0].logical_id
        local = {
            replace(row, shared_group=None)
            for row in target
            if row.owner == self.owner_id
            and row.logical_id.startswith(f"profile:{context.profile_id}:")
            and (
                row.logical_id == root_id
                or row.metadata is not None
                and row.metadata.root_id == root_id
                or row.path is not None
                and (row.path == root or root in row.path.parents)
            )
        }
        # Files the target DB no longer plays, and unfinished stages, stay in place.
        kept = {
            row.logical_id
            for row in local
            if root_id == article_id(context.profile_id)
            and row.status == "intentionally_excluded"
        }
        observed = tuple(
            replace(row, status="intentionally_excluded")
            if row.logical_id in kept and row.status == "included"
            else row
            for row in observed
        )
        if (
            set(observed) != local
            or any(
                row.status not in {"included", "included_directory", "unused"}
                and row.logical_id not in kept
                for row in observed
            )
            or observed[0].status not in {"unused", "included_directory"}
        ):
            raise ValueError("selected_absence_mapping_required")
        return {
            row.logical_id
            for row in observed
            if row.status != "unused"
            and row.logical_id not in kept
            and not (kept and row.logical_id == root_id)
        }

    def discover(self, config):
        from tldw_chatbook.Backup_Recovery.config_adapter import _excluded_root

        root = user_data_dir(config)
        database = database_path(config, "subscriptions_db_path")
        lock = database.with_name(database.name + ".article-listening.lock")
        lock_item = _excluded_root(
            config, self.owner_id, lock, kind="file", local_id="listening_lock"
        )
        if lock_item.status == "intentionally_excluded" and lock_item.metadata:
            try:
                _inspect_local_companion(lock)
            except ValueError:
                lock_item = replace(lock_item, status="unsupported")
            except (OSError, RuntimeError):
                lock_item = replace(lock_item, status="unavailable")
        return (
            *self._tree(config, root / "briefing_audio"),
            *article_tree(config, root / "article_audio"),
            lock_item,
        )

    def validate_restore_dependencies(self, item, candidate, candidates, *, topology):
        """Each restored article member needs its selecting subscriptions DB."""
        parts = item.logical_id.split(":")
        if len(parts) != 4 or not parts[3].startswith("article_audio"):
            return ()
        if (
            parts[:1] != ["profile"]
            or parts[2] != self.owner_id
            or item.metadata is None
        ):
            return ("dependency_unavailable",)
        profile = parts[1]
        root = article_id(profile)
        config_id = f"profile:{profile}:config"
        if (
            topology.get(root) != (root, None, "", "directory")
            or config_id not in item.dependencies
        ):
            return ("dependency_unavailable",)
        if item.logical_id == root:
            return ()
        name = item.metadata.relative_path
        db_id = f"profile:{profile}:db.subscriptions"
        if (
            not _ARTICLE_KEY.fullmatch(name)
            or item.logical_id != article_id(profile, name)
            or topology.get(item.logical_id) != (root, root, name, "file")
            or root not in item.dependencies
            or db_id not in item.dependencies
            or db_id not in candidates
        ):
            return ("dependency_unavailable",)
        return ()

    def restore_root(self, profile, payload, directories, producers, configured):
        """Resolve only a real same-owner root and its authenticated parent chain."""
        prefix = f"profile:{profile}:{self.owner_id}:"
        root = directories.get(payload.root_id)
        if (
            root is None
            or root.synthetic
            or root.logical_id != root.root_id
            or root.parent_id is not None
            or root.relative_path
            or root.logical_id not in producers
            or producers[root.logical_id].owner_id != self.owner_id
            or not root.logical_id.startswith(prefix)
        ):
            raise ValueError("owner_relocation_unverified:subscriptions.assets")
        relative = payload.relative_path
        article = root.logical_id == article_id(profile)
        if article:
            if (
                relative
                and not _ARTICLE_KEY.fullmatch(relative)
                or payload.logical_id != article_id(profile, relative)
                or payload.parent_id != (root.logical_id if relative else None)
                or relative
                and payload.logical_id in directories
            ):
                raise ValueError("owner_relocation_unverified:subscriptions.assets")
        else:
            if not re.fullmatch(r"[0-9a-f]{64}", root.logical_id[len(prefix) :]):
                raise ValueError("owner_relocation_unverified:subscriptions.assets")
            node = payload
            while node.logical_id != root.logical_id:
                parent = directories.get(node.parent_id)
                if (
                    not node.logical_id.startswith(prefix)
                    or not re.fullmatch(r"[0-9a-f]{64}", node.logical_id[len(prefix) :])
                    or parent is None
                    or parent.synthetic
                    or parent.root_id != root.logical_id
                    or parent.logical_id not in producers
                    or producers[parent.logical_id].owner_id != self.owner_id
                    or not node.relative_path
                    or parent.relative_path != node.relative_path.rpartition("/")[0]
                ):
                    raise ValueError("owner_relocation_unverified:subscriptions.assets")
                node = parent
        return user_data_dir(configured) / (
            "article_audio" if article else "briefing_audio"
        )


def recovery_adapters() -> tuple[OwnerAdapter, ...]:
    # SiteConfigManager stores definitions in the subscriptions DB owned by the
    # DB cohort; it is not a second physical capture of that file.
    return (_BriefingAudio("subscriptions.assets"),)
