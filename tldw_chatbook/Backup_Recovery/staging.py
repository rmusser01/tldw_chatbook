"""Private bounded restore candidates; publication belongs to the journal executor."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from threading import Event
from uuid import uuid4

from tldw_chatbook.Utils.platform_files import os

from . import archive_reader as reader
from .archive_models import SealedArchive
from .limits import RECOVERY_RECORD_BYTES, ArchiveLimits
from .native_files import (
    create_private_directory,
    create_private_file,
    pinned_directory,
)
from .owner_registry import install_adapters
from .restore_plan import (
    RestorePlan,
    _ancestor,
    _document,
    _retained_config_items,
    recheck_retained_configs,
    recheck_targets,
    retained_config_names,
)
from .space import held_capacity, require_capacity


def _mkdirs(path, root):
    if path == root:
        return
    _mkdirs(path.parent, root)
    if not path.exists():
        create_private_directory(path)


def _copy(source, destination, cancel):
    digest = hashlib.sha256()
    total = 0
    with (
        reader._regular(source) as stream,
        create_private_file(destination) as fd,
        os.fdopen(os.dup(fd), "wb") as output,
    ):
        # Resolved once: `require_capacity` re-walks and re-pins every path
        # component on each call, and this loop runs once per 64 KiB.
        capacity = held_capacity(destination.parent)
        before = reader._identity(os.fstat(stream.fileno()))
        while chunk := stream.read(64 * 1024):
            reader._check(cancel)
            capacity(len(chunk))
            digest.update(chunk)
            total += len(chunk)
            output.write(chunk)
        if before != reader._identity(os.fstat(stream.fileno())):
            raise ValueError("candidate_changed")
    return total, digest.hexdigest()


def _config_targets(data, profile, config_target, doc, plan, owners, *, derive=False):
    """Check installed inert selectors using the reviewed final config location."""
    from .config_adapter import _CONFIG_HISTORY
    from .models import DISCOVERY_CONTEXT_KEY, DiscoveryContext

    configured = dict(data)
    configured[DISCOVERY_CONTEXT_KEY] = DiscoveryContext(config_target, profile)
    selected = dict(plan.restore)
    roots = dict(plan.destinations)
    directories = {row.logical_id: row for row in doc.directories}
    from tldw_chatbook.DB.recovery_operations import _SQLiteDeclaration
    from tldw_chatbook.MCP.recovery import _Store
    from tldw_chatbook.Model_Artifacts.recovery import _Artifacts, managed_artifact_root
    from tldw_chatbook.Persona_Visual.recovery import _Assets
    from tldw_chatbook.Plugins.backup import _Plugins
    from tldw_chatbook.runtime_policy.recovery import _SourceState
    from tldw_chatbook.Subscriptions.recovery import _BriefingAudio
    from tldw_chatbook.Widgets.Tamagotchi.recovery import _ConfiguredPets
    from tldw_chatbook.Workspaces.recovery import _ChangeTracking

    from .config_adapter import _Definition, _Diagnostics, _Generated
    from .profile_paths import (
        DATABASE_PATHS,
        database_path,
        lexical_path,
        local_server_private_roots,
        user_data_dir,
    )
    from .rag_inventory import _Definitions as _RAGDefinitions
    from .rag_inventory import _Projections
    from .recovered_media import _RecoveredAdapter

    databases = {owner: key for owner, key, _, _ in DATABASE_PATHS}
    derived = {}
    records = list(doc.files)
    from types import SimpleNamespace

    producer = {row.logical_id: row for row in doc.producer_inventory}
    occupied = {row.root_id for row in doc.files}
    records.extend(
        SimpleNamespace(**row.model_dump(), owner_id=producer[row.logical_id].owner_id)
        for row in doc.directories
        if row.logical_id in producer
        and not row.synthetic
        and (
            producer[row.logical_id].owner_id == "subscriptions.assets"
            or derive
            and row.parent_id is None
            and row.root_id not in occupied
        )
    )
    private_runtime_roots = {
        str(path).casefold()
        for path in local_server_private_roots(user_data_dir(configured))
    }
    for payload in records:
        if (
            not payload.logical_id.startswith(f"profile:{profile}:")
            or payload.logical_id not in selected
        ):
            continue
        owner = owners[payload.owner_id]
        if "owner_setup_required:" + payload.owner_id in plan.issues:
            continue  # Retained inert bytes await explicit owner binding (Task20).
        if payload.owner_id == "external.files":
            destination = selected[payload.logical_id]
            if any(
                str(path).casefold() in private_runtime_roots
                for path in (destination, *destination.parents)
            ):
                raise ValueError("device_local_runtime_destination")
            continue
        if payload.owner_id == "config":
            expected = config_target
        elif payload.owner_id == "config.history":
            if derive:
                derived[payload.root_id] = config_target.parent
                continue
            destination = selected[payload.logical_id]
            if destination.parent == config_target.parent and (
                destination == config_target.with_suffix(config_target.suffix + ".bak")
                or _CONFIG_HISTORY.fullmatch(destination.name)
            ):
                continue
            raise ValueError("owner_relocation_unverified:config.history")
        elif payload.owner_id in databases:
            expected = database_path(configured, databases[payload.owner_id])
        elif isinstance(owner, _SQLiteDeclaration):
            if owner.setting_name:
                expected = database_path(configured, owner.setting_name)
            elif owner.owner_id == "db.agent_runs":
                expected = (
                    database_path(configured, "chachanotes_db_path").parent / owner.leaf
                )
            else:
                expected = user_data_dir(configured) / owner.leaf
        elif type(owner) is _Store:
            expected = user_data_dir(configured) / owner.leaf
            key = f"profile:{profile}:{owner.owner_id}"
            canonical_ids = {key}
            if owner.owner_id == "mcp.permissions":
                canonical_ids.add(key + ":bak")
            if (
                owner.owner_id in {"mcp.local", "mcp.permissions", "mcp.context"}
                and payload.logical_id not in canonical_ids
            ):
                if derive:
                    raise ValueError("owner_relocation_unverified:" + payload.owner_id)
                owner.validate_retained_destination(
                    profile, payload, doc, plan, expected, config_target
                )
                continue
            suffix = (
                ".bak"
                if owner.owner_id == "mcp.permissions"
                else ".1"
                if owner.owner_id == "mcp.history"
                else None
            )
            if (
                derive
                and suffix
                and Path(payload.relative_path).name == expected.name + suffix
            ):
                expected = expected.with_name(expected.name + suffix)
            if suffix and selected[payload.logical_id] == expected.with_name(
                expected.name + suffix
            ):
                continue
        elif type(owner) is _SourceState:
            expected = config_target.parent / "runtime_policy.json"
        elif type(owner) is _ChangeTracking:
            expected = user_data_dir(configured) / "change_review"
        elif type(owner) is _Assets:
            expected = owner._root(configured)
        elif type(owner) is _BriefingAudio:
            expected = owner.restore_root(
                profile, payload, directories, producer, configured
            )
            if not derive and (
                roots.get(payload.root_id) != expected
                or selected[payload.logical_id] != expected / payload.relative_path
            ):
                raise ValueError("owner_relocation_unverified:subscriptions.assets")
        elif type(owner) is _ConfiguredPets:
            expected = owner._restore_path(
                profile, payload, directories[payload.root_id], config_target
            )
        elif type(owner) is _Diagnostics:
            expected = owner._restore_path(configured, payload.relative_path)
            if not derive:
                if selected[payload.logical_id] != expected:
                    raise ValueError("owner_relocation_unverified:diagnostics.logs")
                continue
        elif type(owner) is _Generated:
            expected = user_data_dir(configured) / "generated_images"
            relative = Path(payload.relative_path)
            root = directories.get(payload.root_id)
            empty_root = (
                derive
                and payload.logical_id == payload.root_id
                and payload.relative_path == ""
            )
            if (
                root is None
                or root.synthetic
                or root.parent_id is not None
                or root.root_id != payload.root_id
                or root.logical_id != payload.root_id
                or root.relative_path != ""
                or relative.is_absolute()
                or not empty_root
                and (len(relative.parts) < 2 or relative.parts[0] != "saved")
                or ".." in relative.parts
                or not derive
                and selected[payload.logical_id] != expected / relative
            ):
                raise ValueError("owner_relocation_unverified:generation.assets")
        elif type(owner) is _Plugins:
            # TASK-40132: the registry and the authenticated plugin authority
            # bind absolute plugin-root paths, so plugins restore only onto the
            # profile they came from until a relocation design exists.
            selector = str(lexical_path(config_target))
            if hashlib.sha256(selector.encode()).hexdigest()[:24] != profile:
                raise ValueError("owner_relocation_unverified:" + payload.owner_id)
            expected = owner._definition_path(configured)
        elif isinstance(owner, _Definition):
            expected = owner._definition_path(configured)
        elif type(owner) is _Artifacts:
            expected = managed_artifact_root(user_data_dir(configured)).parent
        elif type(owner) is _RecoveredAdapter:
            expected = user_data_dir(configured) / "recovered_media"
        elif type(owner) is _Projections:
            rag = data.get("AppRAGSearchConfig", {}).get("rag", {})
            selected_root = rag.get("vector_store", {}).get(
                "persist_directory"
            ) or rag.get("chroma", {}).get("persist_directory")
            expected = (
                Path(selected_root).expanduser().absolute()
                if selected_root
                else user_data_dir(configured) / "chromadb"
            )
        elif type(owner) is _RAGDefinitions:
            expected = (
                config_target.parent / "rag_pipelines.toml"
                if payload.relative_path == "rag_pipelines.toml"
                else user_data_dir(configured) / "rag_profiles"
            )
        elif payload.owner_id in {
            "chat.attachments",
            "study.local",
            "quiz.local",
            "notes.sync_bindings",
        }:
            expected = database_path(configured, "chachanotes_db_path")
        else:
            raise ValueError("owner_relocation_unverified:" + payload.owner_id)
        if derive:
            root = directories[payload.root_id]
            destination = expected
            if root.synthetic:
                relative = Path(payload.relative_path)
                for _ in relative.parts:
                    destination = destination.parent
                if destination / relative != expected:
                    raise ValueError("owner_relocation_unverified:" + payload.owner_id)
            if payload.root_id in derived and derived[payload.root_id] != destination:
                raise ValueError("owner_relocation_unverified:" + payload.owner_id)
            derived[payload.root_id] = destination
            continue
        destination = selected[payload.logical_id]
        root = directories[payload.root_id]
        if destination == expected or (
            not root.synthetic
            and roots[payload.root_id] == expected
            and expected in destination.parents
        ):
            continue
        raise ValueError("owner_relocation_unverified:" + payload.owner_id)
    return derived


def _items(doc, plan):
    """Preserve archive topology while keeping local destinations explicit."""
    from .models import FileMetadata, StorageItem

    producer = {row.logical_id: row for row in doc.producer_inventory}
    targets = dict(plan.restore)
    directories = {row.logical_id for row in doc.directories}
    result = {}
    for record in (*doc.directories, *doc.files):
        if record.logical_id not in targets:
            continue
        source = producer.get(record.logical_id)
        owner_id = source.owner_id if source else getattr(record, "owner_id", None)
        if owner_id is None:
            continue  # Legacy directory-only extraction has no owner assertion.
        kind = "directory" if record.logical_id in directories else "file"
        metadata = record.metadata
        result[record.logical_id] = StorageItem(
            owner_id,
            record.logical_id,
            targets[record.logical_id],
            "included_directory" if kind == "directory" else "included",
            source.dependencies if source else (),
            source.shared_group if source else None,
            metadata=FileMetadata(
                1,
                record.root_id,
                record.relative_path,
                record.parent_id,
                kind,
                metadata.mode if metadata else 0o600,
                metadata.mtime_ns if metadata else 0,
                "private",
            ),
        )
    return result


def _shared_chachanotes_candidates(files, selected, items, extracted, cancel):
    """Bind semantic readers to their reviewed, byte-identical primary payload."""
    aliases = {}
    primary_hashes = {}
    for payload in files:
        if payload.logical_id not in selected or payload.owner_id not in {
            "study.local", "quiz.local", "notes.sync_bindings", "chat.attachments",
        }:
            continue
        item = items[payload.logical_id]
        profile = item.logical_id.split(":")[1]
        primary_id = f"profile:{profile}:db.chachanotes.primary"
        if (
            primary_id not in selected
            or primary_id not in item.dependencies
            or item.shared_group != f"shared:chachanotes:profile:{profile}"
            or items[primary_id].shared_group != item.shared_group
            or selected[primary_id] != selected[item.logical_id]
        ):
            continue
        primary = extracted[primary_id]
        # Check the actual post-credential bytes. The manifest's digest checked
        # the original payloads, before credential processing touched the copies.
        if primary_id not in primary_hashes:
            primary_hashes[primary_id] = reader._hash(primary, cancel)
        if primary_hashes[primary_id] != reader._hash(extracted[item.logical_id], cancel):
            raise ValueError("shared_candidate_mismatch")
        aliases[item.logical_id] = primary
    return aliases


def _retained_config_targets(data, profile, config_target, doc, plan, owners):
    """Check current retained selectors against the exact reviewed destinations."""
    from .config_adapter import CONFIG_LOCATION_KEYS, config_location
    from .profile_paths import data_base, database_path

    _config_targets(data, profile, config_target, doc, plan, owners)
    derived = _config_targets(
        data, profile, config_target, doc, plan, owners, derive=True
    )
    if any(dict(plan.destinations).get(root) != path for root, path in derived.items()):
        raise ValueError("retained_config_destination_changed")
    prefix = f"profile:{profile}:"
    for selector, destination in plan.selectors:
        if not selector.startswith(prefix):
            continue
        location = tuple(selector[len(prefix) :].split("."))
        if location not in CONFIG_LOCATION_KEYS:
            raise ValueError("invalid_config_selector")
        if location[0] == "database":
            expected = database_path(data, location[1])
        elif location in {("paths", "data_dir"), ("Paths", "data_dir")}:
            expected = data_base(data)
        else:
            value = config_location(data, location)
            if not value:
                raise ValueError("retained_config_selector_unverified")
            expected = Path(value).expanduser().absolute()
        if expected != destination:
            raise ValueError("retained_config_selector_unverified")
    name = dict(plan.profile_names).get(profile)
    if name is not None and name != data.get("general", {}).get(
        "users_name", "default_user"
    ):
        raise ValueError("retained_config_profile_changed")


def _retained_config_validation(plan, doc, work, session, cancel, *, installed=False):
    """Copy only checked local config dependencies under existing native locks."""
    import tomllib

    from . import bootstrap
    from .control_records import UNBOUND_NAMESPACE
    from .destinations import _config_tables
    from .storage_admission import (
        MaintenanceSession,
        _contains_capture_path,
        copy_capture_file,
    )

    items = _retained_config_items(plan, doc)
    if not items:
        return {}, {}
    if type(session) is not MaintenanceSession:
        raise ValueError("retained_config_native_session_required")
    session._check()
    if (
        session._control != bootstrap.default_bootstrap_root() / "admission"
        or UNBOUND_NAMESPACE not in session._names
        or not installed
        and not set(retained_config_names(plan)) <= set(session._names)
        or any(
            not _contains_capture_path(session._roots, item.path)
            for item in items.values()
        )
    ):
        raise ValueError("retained_config_native_scope_required")
    recheck_retained_configs(plan)
    owners = {owner.owner_id: owner for owner in install_adapters()}
    files = tuple(
        (
            item.path,
            os.stat(item.path, follow_symlinks=False).st_dev,
            os.stat(item.path, follow_symlinks=False).st_ino,
        )
        for item in items.values()
    )
    limits = ArchiveLimits()
    candidates = {}
    with session._capture_bound_sources(files, work, limits, limits.expanded_bytes):
        for key, item in items.items():
            candidate = work / (
                "retained-config-" + hashlib.sha256(key.encode()).hexdigest()
            )
            copy_capture_file(
                "config", item.path, candidate, cancel, max_bytes=16 * 1024**2
            )
            issues = owners["config"].validate(candidate)
            if issues:
                raise ValueError(issues[0])
            with reader._regular(candidate) as stream:
                data = _config_tables(
                    tomllib.loads(stream.read(16 * 1024**2 + 1).decode("utf-8"))
                )
            profile = key.split(":")[1]
            _retained_config_targets(data, profile, item.path, doc, plan, owners)
            candidates[key] = candidate
        recheck_retained_configs(plan)
    return items, candidates


def _subscriptions_selector(item, plan):
    """Take the reviewed selector, including retained Settings, before reading private copies."""
    if plan is None or plan.local_snapshot is not None:
        return None
    key = item.logical_id.rsplit(":", 1)[0] + ":config"
    if key not in item.dependencies:
        return None  # The rebind already refused unlinked listening rows.
    selector = dict(plan.restore).get(key)
    if selector is None:
        selector = next(
            (
                row.config_path
                for row in plan.retained_configs
                if row.archive_config_id == key
            ),
            None,
        )
    if (
        not isinstance(selector, Path)
        or not selector.is_absolute()
        or ".." in selector.parts
    ):
        raise ValueError("listening_profile_mapping_required")
    return selector


def _validate_dependencies(
    doc, items, owners, candidate_paths, topology, plan=None, manifest_digest=None
):
    """Check only private candidates; no live maintenance authority is required."""
    from types import MappingProxyType

    from tldw_chatbook.Persona_Visual.recovery import _Assets

    from .storage_admission import _preview_reads

    with _preview_reads():
        synthetic = {row.logical_id for row in doc.directories if row.synthetic}
        for key, item in items.items():
            owner = owners[item.owner]
            if type(owner) is _Assets and item.metadata.root_id in synthetic:
                raise ValueError("invalid_synthetic_asset_root")
            if key in synthetic:
                continue  # Fabricated containers carry no source owner data.
            from .later_rollback import validate_snapshot_builtin_restore

            if validate_snapshot_builtin_restore(
                plan, manifest_digest, item, candidate_paths, topology
            ):
                continue
            restore_check = getattr(owner, "validate_restore_dependencies", None)
            legacy_check = getattr(owner, "validate_dependencies", None)
            from .rag_inventory import _Definitions

            if type(owner) is _Definitions:
                issues = restore_check(
                    item,
                    candidate_paths[key],
                    MappingProxyType(candidate_paths),
                    topology=topology,
                    mapping={
                        **dict(plan.restore),
                        **{
                            row.archive_config_id: row.config_path
                            for row in plan.retained_configs
                        },
                    }
                    if plan
                    else {},
                    source_items=tuple(items.values()),
                    synthetic=synthetic,
                )
            elif item.owner == "db.subscriptions":
                issues = restore_check(
                    item,
                    candidate_paths[key],
                    MappingProxyType(candidate_paths),
                    topology=topology,
                    selector=_subscriptions_selector(item, plan),
                )
            elif callable(restore_check):
                issues = restore_check(
                    item,
                    candidate_paths[key],
                    MappingProxyType(candidate_paths),
                    topology=topology,
                )
            elif callable(legacy_check):
                if not doc.producer_inventory:
                    raise ValueError("producer_inventory_required")
                issues = legacy_check(
                    item, candidate_paths[key], MappingProxyType(candidate_paths)
                )
            else:
                continue
            if issues:
                raise ValueError(issues[0])


def _credential_destinations(doc, plan):
    """Map imported references to verified local config credential namespaces."""
    from .credentials import profile_credential_scopes
    from .models import Inventory, StorageItem

    destinations = dict(plan.restore)
    destinations.update(
        (row.archive_config_id, row.config_path) for row in plan.retained_configs
    )
    profiles = profile_credential_scopes(
        Inventory(
            tuple(
                StorageItem(
                    "config",
                    row.logical_id,
                    destinations[row.logical_id],
                    "included",
                    (),
                )
                for row in doc.files
                if row.owner_id == "config" and row.logical_id in destinations
            ),
            False,
            "",
            (),
        )
    )
    return {
        row.payload: profiles[row.logical_id.split(":")[1]]
        for row in doc.files
        if row.owner_id == "mcp.targets" and row.logical_id in destinations
    }


def stage_restore(
    archive: SealedArchive,
    plan: RestorePlan,
    work_root: Path,
    cancel: Event,
    *,
    journal=None,
    isolated_profiles=(),
    retained_credentials=None,
    session=None,
) -> Path:
    """Return a private candidate descriptor with explicit per-volume artifacts.

    All archive payloads first remain under their original inert payload names for
    credential-reference validation. Qualified copies are then placed on each
    destination volume. No destination file is opened for writing.
    """
    reader._check(cancel)
    if type(plan) is not RestorePlan or plan.archive_digest != archive.digest:
        raise ValueError("archive_plan_mismatch")
    from .restore_plan import required_rollback_dependencies

    if required_rollback_dependencies(plan):
        raise ValueError("rollback_dependency_selection_required")
    if isolated_profiles and plan.mode != "isolated":
        raise ValueError("isolated_plan_required")
    doc = _document(archive)
    from tldw_chatbook.Personal_Context.recovery import unacknowledged_locks

    if unacknowledged_locks(plan):
        # TASK-40136: a restore that leaves Personal Context locked is
        # acknowledged before anything is written.
        from .capture import CaptureReviewRequired

        raise CaptureReviewRequired(unacknowledged_locks(plan))
    if plan.retained_configs and session is None:
        raise ValueError("retained_config_native_session_required")
    if plan.local_snapshot is not None:
        from .later_rollback import verify_snapshot_source

        verify_snapshot_source(plan, archive)
    recheck_targets(plan)
    for _, live in (*plan.restore, *plan.retire):
        if work_root == live or live in work_root.parents or work_root in live.parents:
            raise ValueError("staging_target_alias")
    target_items = (
        {item.logical_id: item for item in plan.target.items}
        if plan.target is not None
        else {}
    )
    for logical_id, live in plan.preserve:
        if work_root == live or live in work_root.parents or work_root in live.parents:
            from .service_storage import is_private_service_work

            item = target_items.get(logical_id)
            if (
                item is None
                or item.path != live
                or not is_private_service_work(work_root, item)
            ):
                raise ValueError("staging_target_alias")
    work_parent = _ancestor(work_root)
    roots = {row.logical_id: row for row in doc.directories if row.parent_id is None}
    for key, target in plan.destinations:
        if (
            work_root == target
            or target in work_root.parents
            or work_root in target.parents
        ):
            from .service_storage import is_preserved_service_container

            if not is_preserved_service_container(
                work_root, target, plan, synthetic=roots[key].synthetic
            ):
                raise ValueError("staging_destination_alias")
    if work_root == archive.path.parent or work_root in archive.path.parents:
        raise ValueError("staging_archive_alias")
    if work_root.exists():
        with pinned_directory(work_root) as fd:
            if os.fstat(fd).st_mode & 0o077:
                raise ValueError("private_staging_required")
    elif work_root.parent != work_parent:
        raise ValueError("staging_parent_missing")
    from .qualification import qualified_for

    for _, destination in (*plan.destinations, *plan.retire):
        parent = _ancestor(destination.parent)
        for operation in ("publish_file", "publish_directory"):
            allowed, reason = qualified_for(operation, parent)
            if not allowed:
                raise ValueError(reason)
    total = sum(payload.size for payload in doc.files)
    require_capacity({work_root: total * 2})
    if not work_root.exists():
        create_private_directory(work_root)
    stage = work_root / ("restore-" + uuid4().hex)
    create_private_directory(stage)
    volume_roots = []
    created_identities = {stage: (os.stat(stage).st_dev, os.stat(stage).st_ino)}
    successful = False
    try:
        limits = ArchiveLimits()
        extracted = {}
        with reader._regular(archive.path) as stream:
            central = reader._central_preflight(stream, limits)
            with zipfile.ZipFile(stream) as container:
                infos = container.infolist()
                offsets = reader._local_ranges(stream, infos, central)
                streamed = 0
                for payload in doc.files:
                    reader._check(cancel)
                    target = stage / payload.payload
                    _mkdirs(target.parent, stage)
                    digest = hashlib.sha256()
                    size = 0
                    info = container.getinfo(payload.payload)
                    with (
                        create_private_file(target) as fd,
                        os.fdopen(os.dup(fd), "wb") as output,
                    ):
                        # Same hoist as `_copy`: one path walk, not one per
                        # 64 KiB member chunk.
                        capacity = held_capacity(stage)
                        for chunk in reader._member_chunks(
                            stream, info, offsets[info.filename], cancel
                        ):
                            size += len(chunk)
                            streamed += len(chunk)
                            if (
                                size > min(payload.size, limits.member_bytes)
                                or streamed > limits.expanded_bytes
                            ):
                                raise ValueError("expanded_limit")
                            capacity(total - streamed)
                            output.write(chunk)
                            digest.update(chunk)
                    if size != payload.size or digest.hexdigest() != payload.sha256:
                        raise ValueError("payload_digest_mismatch")
                    extracted[payload.logical_id] = target
        reader.verify_sealed(archive, cancel)
        owners = {owner.owner_id: owner for owner in install_adapters()}
        selected = dict(plan.restore)
        items = _items(doc, plan)
        retained_items, retained_candidates = _retained_config_validation(
            plan,
            doc,
            stage,
            session,
            cancel,
        )
        items.update(retained_items)
        relocation_mapping = {
            **selected,
            **{key: item.path for key, item in retained_items.items()},
        }
        from .sqlite_validation import validate_candidate
        from .storage_admission import _preview_reads

        validation_scope = (
            session._capture_bound_sources((), stage, limits, limits.expanded_bytes)
            if session is not None
            else _preview_reads()
        )
        with validation_scope:
            credentials = {}
            if isolated_profiles:
                from dataclasses import replace

                from .credentials import plan_credential_scopes, process_credentials
                from .models import Inventory

                if doc.credential_policy != "exclude":
                    if retained_credentials is None:
                        raise ValueError("encrypted_retention_required")
                    _copy(
                        stage / "payload" / "credential-recovery.json",
                        stage / "credential-recovery.json",
                        cancel,
                    )
                    credentials = dict(plan_credential_scopes(stage, isolated=True))
                    (stage / "credential-recovery.json").unlink()
                rebound = tuple(
                    replace(item, path=extracted[key])
                    for key, item in items.items()
                    if key in extracted and key in selected
                )
                issues = process_credentials(
                    stage,
                    Inventory(rebound, False, "", ()),
                    mode="exclude",
                    encrypted=False,
                )
                if issues:
                    raise ValueError(issues[0])
            elif plan.mode == "replace" and doc.credential_policy != "exclude":
                from dataclasses import replace

                from .credentials import (
                    _material,
                    plan_credential_scopes,
                    process_credentials,
                    remap_credential_copies,
                    replacement_credential_records,
                )
                from .models import Inventory

                _copy(
                    stage / "payload" / "credential-recovery.json",
                    stage / "credential-recovery.json",
                    cancel,
                )
                selected_payloads = {
                    row.payload for row in doc.files if row.logical_id in selected
                }
                records = [
                    record
                    for record in _material(stage)
                    if record["file"] in selected_payloads
                ]
                (stage / "credential-recovery.json").write_bytes(
                    json.dumps(
                        {
                            "version": 1,
                            "mode": doc.credential_policy,
                            "records": records,
                        },
                        sort_keys=True,
                    ).encode()
                )
                credentials = dict(
                    plan_credential_scopes(
                        stage,
                        fresh=True,
                        profile_scopes=_credential_destinations(doc, plan),
                    )
                )
                publication_payloads = {}
                for payload in doc.files:
                    if payload.logical_id not in selected:
                        continue
                    copy = (
                        stage
                        / "credential-publication"
                        / hashlib.sha256(payload.logical_id.encode()).hexdigest()
                    )
                    _mkdirs(copy.parent, stage)
                    _copy(extracted[payload.logical_id], copy, cancel)
                    extracted[payload.logical_id] = copy
                    publication_payloads[payload.payload] = copy
                rebound = tuple(
                    replace(item, path=extracted[key])
                    for key, item in items.items()
                    if key in extracted and key in selected
                )
                if plan.local_snapshot is not None:
                    replacement_credential_records(stage, credentials)
                else:
                    issues = process_credentials(
                        stage / "credential-publication",
                        Inventory(rebound, False, "", ()),
                        mode="exclude",
                        encrypted=False,
                    )
                    if issues:
                        raise ValueError(issues[0])
                remap_credential_copies(stage, credentials, publication_payloads)
            subscriptions = {}
            files = doc.files
            if plan.local_snapshot is None:
                # The primary alone migrates and deactivates imported rules.
                # Every semantic reader still validates the resulting candidate.
                aliases = _shared_chachanotes_candidates(files, selected, items, extracted, cancel)
                if aliases:
                    extracted.update(aliases)
                    files = sorted(files, key=lambda row: row.logical_id in aliases)
            for payload in files:
                if payload.logical_id not in selected:
                    continue
                owner = owners[payload.owner_id]
                candidate = extracted[payload.logical_id]
                item = items[payload.logical_id]
                policy = owner.schema_policy()
                role_check = getattr(owner, "restore_role", None)
                role = (
                    role_check(item)
                    if callable(role_check)
                    else (
                        "sqlite" if policy is not None and policy.schema_sql else "file"
                    )
                )
                if role == "sqlite":
                    issues = validate_candidate(
                        owner, candidate, cancel, migrate=plan.local_snapshot is None
                    )
                elif plan.local_snapshot is not None and payload.owner_id == "config":
                    from .later_rollback import validate_snapshot_config

                    issues = validate_snapshot_config(payload, candidate)
                else:
                    validator = getattr(owner, "validate_restore", None)
                    issues = (
                        validator(item, candidate)
                        if callable(validator)
                        else owner.validate(candidate)
                    )
                if issues:
                    raise ValueError(issues[0])
                if (
                    role == "sqlite"
                    and payload.owner_id == "db.chachanotes.primary"
                    and plan.local_snapshot is None
                ):
                    # This loop contains selected archive payloads only. Retained
                    # local owners and exact rollback snapshots bypass this route.
                    from tldw_chatbook.DB.recovery_response_rules import (
                        prepare_imported_candidate,
                    )

                    prepare_imported_candidate(candidate, cancel)
                if payload.owner_id == "config" and plan.local_snapshot is None:
                    import tomllib

                    import toml

                    from .config_adapter import remap_config_locations

                    profile = payload.logical_id.split(":")[1]
                    prefix = f"profile:{profile}:"
                    mapping = {
                        key[len(prefix) :]: value
                        for key, value in plan.selectors
                        if key.startswith(prefix)
                    }
                    data = tomllib.loads(candidate.read_text(encoding="utf-8"))
                    data = remap_config_locations(data, mapping)
                    data.setdefault("general", {})["users_name"] = dict(
                        plan.profile_names
                    )[profile]
                    _config_targets(
                        data, profile, selected[payload.logical_id], doc, plan, owners
                    )
                    # Replace only this exclusively created private working file.
                    candidate.write_text(toml.dumps(data), encoding="utf-8")
                if (
                    payload.owner_id == "config"
                    and plan.mode == "replace"
                    and "settings" in plan.effective_groups
                ):
                    import tomllib
                    from contextlib import nullcontext

                    from .preserved_groups import check_preserved_group_paths

                    # Historical Settings retain exact snapshot bytes. Verify
                    # their unselected data locations without remapping them.
                    data = tomllib.loads(candidate.read_text(encoding="utf-8"))
                    with (
                        session._discovery_reads(private_sqlite=True)
                        if session is not None
                        else nullcontext()
                    ):
                        check_preserved_group_paths(
                            plan, data, selected[payload.logical_id]
                        )
                from .config_adapter import _ChatbookRegistry
                from .rag_inventory import _Definitions

                if type(owner) is _ChatbookRegistry:
                    owner.validate_restore_reference_owners(
                        item,
                        candidate,
                        {row.logical_id: row.owner_id for row in doc.files},
                        tuple(items.values()),
                    )
                snapshot_digest = (
                    reader._hash(candidate, cancel) if plan.local_snapshot else None
                )
                relocate = getattr(owner, "relocate_restore", None)
                if plan.local_snapshot is not None and payload.owner_id == "config":
                    # Historical config is an authenticated byte snapshot; its
                    # ordinary relocate hook parses TOML and cannot admit it.
                    validate_snapshot_config(payload, candidate)
                elif type(owner) is _ChatbookRegistry:
                    owner.relocate_restore(
                        item, candidate, relocation_mapping, tuple(items.values())
                    )
                elif type(owner) is _Definitions:
                    owner.relocate_restore(
                        item,
                        candidate,
                        relocation_mapping,
                        tuple(items.values()),
                        synthetic={
                            row.logical_id for row in doc.directories if row.synthetic
                        },
                    )
                elif callable(relocate):
                    relocate(item, candidate, relocation_mapping)
                    if (
                        payload.owner_id == "db.subscriptions"
                        and plan.local_snapshot is None
                    ):
                        # Migrate and check each authenticated input and legacy
                        # briefing relocation before sharing a private DB image.
                        group = (item.shared_group or item.logical_id, item.path)
                        subscriptions.setdefault(group, []).append(payload)
                else:
                    owner.relocate(candidate, relocation_mapping)
                if (
                    plan.local_snapshot
                    and reader._hash(candidate, cancel) != snapshot_digest
                ):
                    raise ValueError("local_snapshot_relocation_changed")
                if plan.local_snapshot is not None and payload.owner_id == "config":
                    issues = validate_snapshot_config(payload, candidate)
                else:
                    validator = getattr(owner, "validate_restore", None)
                    issues = (
                        validator(item, candidate)
                        if callable(validator)
                        else owner.validate(candidate)
                    )
                if issues:
                    raise ValueError(issues[0])
            for group in subscriptions.values():
                first, *peers = group
                candidate = extracted[first.logical_id]
                if peers:
                    digest = reader._hash(candidate, cancel)
                    if any(
                        (peer.sha256, peer.size) != (first.sha256, first.size)
                        or reader._hash(extracted[peer.logical_id], cancel) != digest
                        for peer in peers
                    ):
                        raise ValueError("shared_candidate_mismatch")
                owners[first.owner_id].rebind_listening_profile(
                    items[first.logical_id],
                    candidate,
                    relocation_mapping,
                    aliases=tuple(items[peer.logical_id] for peer in peers),
                )
                for peer in peers:
                    extracted[peer.logical_id] = candidate
            _stamp_personal_context(doc, plan, selected, extracted, stage)
        validated = {
            key: reader._hash(path, cancel)
            for key, path in extracted.items()
            if key in selected
        }
        shared = {}
        for item in doc.producer_inventory:
            if item.shared_group and item.logical_id in validated:
                previous = shared.setdefault(
                    item.shared_group, validated[item.logical_id]
                )
                if previous != validated[item.logical_id]:
                    raise ValueError("shared_candidate_mismatch")
        material = stage / "payload" / "credential-recovery.json"
        if (
            doc.credential_policy != "exclude"
            and not isolated_profiles
            and plan.mode != "replace"
        ):
            from .credentials import _material, plan_credential_scopes

            if not material.exists():
                raise ValueError("credential_material_missing")
            _copy(material, stage / "credential-recovery.json", cancel)
            selected_payloads = {
                row.payload for row in doc.files if row.logical_id in selected
            }
            with _preview_reads():
                records = _material(stage)
                retained = [
                    record for record in records if record["file"] in selected_payloads
                ]
                if retained != records:
                    selected_material = {
                        "version": 1,
                        "mode": doc.credential_policy,
                        "records": retained,
                    }
                    (stage / "credential-recovery.json").write_bytes(
                        json.dumps(selected_material, sort_keys=True).encode()
                    )
                credentials = dict(plan_credential_scopes(stage))
        artifacts = []
        planned_metadata = {
            key: (desired, applied) for key, desired, applied in plan.metadata
        }
        candidates = {}
        by_volume = {}
        work_device = os.stat(stage).st_dev
        root_candidates = {}
        selected_root_ids = dict(plan.destinations).keys()
        ordered_roots = sorted(
            plan.destinations, key=lambda row: (len(row[1].parts), str(row[1]), row[0])
        )
        # Retirement needs retained storage on its own volume even when the
        # reviewed rollback has no incoming files to publish there.
        for _, destination in (*ordered_roots, *plan.containers, *plan.retire):
            parent = _ancestor(destination.parent)
            device = os.stat(parent).st_dev
            if device not in by_volume:
                require_capacity({parent: total})
                staging_parent = stage if device == work_device else parent
                private = staging_parent / (".chatbook-restore-" + uuid4().hex)
                create_private_directory(private)
                volume_roots.append(private)
                info = os.stat(private)
                created_identities[private] = (info.st_dev, info.st_ino)
                by_volume[device] = private
        for root_id, destination in (*ordered_roots, *plan.containers):
            device = os.stat(_ancestor(destination.parent)).st_dev
            if destination not in root_candidates:
                containing = (
                    next(
                        (
                            parent
                            for parent in destination.parents
                            if parent in root_candidates
                        ),
                        None,
                    )
                    if root_id in selected_root_ids
                    else None
                )
                if containing is None:
                    candidate = (
                        by_volume[device] / hashlib.sha256(root_id.encode()).hexdigest()
                    )
                    create_private_directory(candidate)
                else:
                    # Selected child roots share the physical tree that will be
                    # published with their synthetic parent. Local containers
                    # are created separately after all selected roots.
                    candidate = root_candidates[containing] / destination.relative_to(
                        containing
                    )
                    _mkdirs(candidate, root_candidates[containing])
                root_candidates[destination] = candidate
            candidates[root_id] = root_candidates[destination]
        containers = []
        for key, destination in plan.containers:
            candidate = root_candidates[destination]
            info = os.stat(candidate)
            containers.append(
                {
                    "logical_id": key,
                    "candidate": str(candidate),
                    "destination": str(destination),
                    "kind": "directory",
                    "identity": [
                        info.st_dev,
                        info.st_ino,
                        info.st_mode,
                        info.st_mtime_ns,
                    ],
                    "applied_metadata": {
                        "version": 1,
                        "mode": 0o700,
                        "mtime_ns": info.st_mtime_ns,
                    },
                }
            )
        for directory in sorted(
            doc.directories, key=lambda row: len(Path(row.relative_path).parts)
        ):
            if directory.logical_id not in selected:
                continue
            path = candidates[directory.root_id] / directory.relative_path
            _mkdirs(path, candidates[directory.root_id])
            artifacts.append(
                {
                    "logical_id": directory.logical_id,
                    "candidate": str(path),
                    "destination": str(selected[directory.logical_id]),
                    "kind": "directory",
                }
            )
        from types import MappingProxyType

        candidate_paths = {
            key: path for key, path in extracted.items() if key in selected
        }
        # Whole-file aliases have already passed exact post-relocation digest
        # equality. Their semantic validators must see the same private file
        # when the locally reviewed plan installs them at one destination.
        shared_candidates = {}
        for item in doc.producer_inventory:
            if item.shared_group and item.logical_id in candidate_paths:
                key = (item.shared_group, selected[item.logical_id])
                candidate_paths[item.logical_id] = shared_candidates.setdefault(
                    key, candidate_paths[item.logical_id]
                )
        candidate_paths.update(
            {row["logical_id"]: Path(row["candidate"]) for row in artifacts}
        )
        items.update(retained_items)
        candidate_paths.update(retained_candidates)
        if plan.local_snapshot is not None:
            from .later_rollback import _preserved_builtin_validation

            retained_items, retained_candidates = _preserved_builtin_validation(
                plan,
                doc,
                hashlib.sha256(archive.manifest_bytes).hexdigest(),
                stage,
                session,
                cancel,
            )
            items.update(retained_items)
            candidate_paths.update(retained_candidates)
        directory_ids = {row.logical_id for row in doc.directories}
        topology = MappingProxyType(
            {
                record.logical_id: (
                    record.root_id,
                    record.parent_id,
                    record.relative_path,
                    "directory" if record.logical_id in directory_ids else "file",
                )
                for record in (*doc.directories, *doc.files)
            }
        )
        if session is None:
            _validate_dependencies(
                doc,
                items,
                owners,
                candidate_paths,
                topology,
                plan,
                hashlib.sha256(archive.manifest_bytes).hexdigest(),
            )
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(
                    _validate_dependencies,
                    doc,
                    items,
                    owners,
                    candidate_paths,
                    topology,
                    plan,
                    hashlib.sha256(archive.manifest_bytes).hexdigest(),
                ).result()
        for payload in doc.files:
            if payload.logical_id not in selected:
                continue
            path = candidates[payload.root_id] / payload.relative_path
            if path.exists():
                size, digest = os.stat(path).st_size, reader._hash(path, cancel)
            else:
                size, digest = _copy(extracted[payload.logical_id], path, cancel)
            if digest != validated[payload.logical_id]:
                raise ValueError("candidate_changed")
            metadata = planned_metadata[payload.logical_id][1]
            os.utime(path, ns=(metadata.mtime_ns, metadata.mtime_ns))
            os.chmod(path, metadata.mode)
            artifacts.append(
                {
                    "logical_id": payload.logical_id,
                    "candidate": str(path),
                    "destination": str(selected[payload.logical_id]),
                    "kind": "file",
                    "size": size,
                    "sha256": digest,
                }
            )
        # Metadata is applied only after all children and owner validation settle.
        for directory in sorted(
            doc.directories,
            key=lambda row: len(Path(row.relative_path).parts),
            reverse=True,
        ):
            if directory.logical_id in selected:
                path = candidates[directory.root_id] / directory.relative_path
                metadata = planned_metadata[directory.logical_id][1]
                os.utime(path, ns=(metadata.mtime_ns, metadata.mtime_ns))
                os.chmod(path, metadata.mode)
        new_directories = {
            Path(row["destination"])
            for row in artifacts
            if row["kind"] == "directory" and not Path(row["destination"]).exists()
        }
        physical = {}
        for row in artifacts:
            destination = Path(row["destination"])
            row["publication_unit"] = (
                row["kind"] != "directory" or not destination.exists()
            ) and not any(parent in new_directories for parent in destination.parents)
            if row["candidate"] in physical:
                row["alias_of"] = physical[row["candidate"]]
                row["publication_unit"] = False
            else:
                physical[row["candidate"]] = row["logical_id"]
            desired, applied = planned_metadata[row["logical_id"]]
            row["desired_metadata"] = desired.model_dump() if desired else None
            row["applied_metadata"] = applied.model_dump()
            info = os.stat(Path(row["candidate"]), follow_symlinks=False)
            row["identity"] = [info.st_dev, info.st_ino, info.st_mode, info.st_mtime_ns]
        preserved_fingerprint = None
        if plan.mode == "replace" and "settings" in plan.effective_groups:
            from .preserved_groups import preserved_settings_fingerprint

            with (
                session._discovery_reads() if session is not None else _preview_reads()
            ):
                preserved_fingerprint = preserved_settings_fingerprint(plan)
        recheck_targets(plan)
        reader.verify_sealed(archive, cancel)
        reader._check(cancel)
        from .journal import observe_artifact

        descriptor = {
            "version": 1,
            "archive_digest": archive.digest,
            "local_snapshot": plan.local_snapshot.record()
            if plan.local_snapshot
            else None,
            "retained_configs": [row.record() for row in plan.retained_configs],
            "archive_source": {
                "path": str(archive.path),
                "digest": archive.digest,
                "manifest_digest": hashlib.sha256(archive.manifest_bytes).hexdigest(),
                "encrypted_source": {
                    "path": str(archive.encrypted_source.path),
                    "digest": archive.encrypted_source.digest,
                    "identity": list(archive.encrypted_source.identity),
                    "plaintext_digest": archive.encrypted_source.plaintext_digest,
                    "manifest_digest": archive.encrypted_source.manifest_digest,
                }
                if archive.encrypted_source
                else None,
            },
            "target_fingerprint": plan.target_fingerprint,
            "profile_names": dict(plan.profile_names),
            "issues": plan.issues,
            "artifacts": artifacts,
            "containers": containers,
            "credential_scopes": credentials,
            "credential_issues": ["credential_isolated_retention_required"]
            if plan.mode == "replace"
            and any(
                json.loads(value)["action"] == "retain"
                for value in credentials.values()
            )
            else [],
            "credential_material": observe_artifact(stage / "credential-recovery.json")
            if credentials and plan.mode == "replace"
            else None,
            "private_roots": [str(path) for path in volume_roots],
            "isolated_profiles": list(isolated_profiles),
            "retained_credentials": retained_credentials,
        }
        if preserved_fingerprint is not None:
            descriptor["preserved_settings_fingerprint"] = preserved_fingerprint
        encoded_descriptor = json.dumps(descriptor, sort_keys=True).encode()
        if len(encoded_descriptor) > RECOVERY_RECORD_BYTES:
            raise ValueError("recovery_record_limit")
        with (
            create_private_file(stage / "candidate.json") as fd,
            os.fdopen(os.dup(fd), "wb") as output,
        ):
            output.write(encoded_descriptor)
        if journal is not None:
            journal.record_candidate(stage, plan, archive)
        successful = True
        return stage
    finally:
        if not successful:
            for root in (*volume_roots, stage):
                info = os.stat(root, follow_symlinks=False)
                if (info.st_dev, info.st_ino) != created_identities[root]:
                    raise ValueError("staging_identity_changed")
                # Only this operation's pinned-identity private trees are removed.
                for directory, children, _ in os.walk(root, topdown=True):
                    os.chmod(directory, 0o700, follow_symlinks=False)
                    for child in children:
                        path = Path(directory) / child
                        if not path.is_symlink():
                            os.chmod(path, 0o700, follow_symlinks=False)
                shutil.rmtree(root)


def _stamp_personal_context(doc, plan, selected, extracted, stage):
    """TASK-40135: point each restored Personal Context copy at its key or marker.

    The keyring entry itself is written just before publication (replacement).
    A later rollback changes a copy only when its own account is gone (TASK-41122).
    """
    from tldw_chatbook.Personal_Context.recovery import (
        recovery_adapters,
        restore_account,
        stamp_restored_key,
    )

    from .credentials import _material, _read

    isolated = plan.mode == "isolated"
    material = stage / "credential-recovery.json"
    if isolated:
        # Validated by the isolated scope plan above, then set aside: an
        # isolated copy only needs to know the archive had a key (TASK-40136).
        material = stage / "payload" / "credential-recovery.json"
    records = (
        {
            record["file"]: record["value"]
            for record in (
                json.loads(_read(material))["records"] if isolated else _material(stage)
            )
            if record["kind"] == "personal_context" and record["status"] == "captured"
        }
        if material.exists()
        else {}
    )
    (owner,) = recovery_adapters()
    for payload in doc.files:
        if (
            payload.logical_id not in selected
            or payload.owner_id != "personal_context.repository"
        ):
            continue
        key = payload.logical_id
        stamp_restored_key(
            extracted[key],
            record_value=records.get(payload.payload),
            target=selected[key],
            logical_id=key,
            planned=next(
                (
                    issue
                    for issue in plan.issues
                    if issue.startswith("personal_context_restore_")
                    and issue.endswith(":" + key)
                ),
                None,
            ),
            account=restore_account(stage, key),
            isolated=isolated,
            rollback=plan.local_snapshot is not None,
        )
        issues = owner.validate(extracted[key])
        if issues:
            raise ValueError(issues[0])
