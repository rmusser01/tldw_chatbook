"""Locally prepared, journaled native publication; never releases admission."""

from __future__ import annotations

import errno
import hashlib
import json
import stat
from pathlib import Path
from threading import Event

from tldw_chatbook.Utils.platform_files import os

from . import archive_reader as reader
from .admission import Admission
from .bootstrap import (
    _key,
    _overlap,
    _read,
    _records,
    _registry,
    identity_view,
    inode_token,
)
from .capture import _item_validator
from .journal import (
    _CandidateReceipt,
    _DirectoryState,
    _evidence_digest,
    _IsolatedProfile,
    _matches,
    _Object,
    _Prepared,
    _PublicationContext,
    _ReplacementProfile,
    _RetainedCredentials,
    _Rollback,
    _states,
    observe_artifact,
)
from .limits import RECOVERY_RECORD_BYTES, ArchiveLimits
from .native_files import (
    _rename_new,
    create_private_directory,
    flush_directory,
    pinned_directory,
    publish_new,
)
from .native_platform import flush_file
from .qualification import _qualified_identity, native_identity
from .restore_plan import (
    RestorePlan,
    _retained_config_items,
    recheck_retained_configs,
    recheck_targets,
)


def _plan_digest(plan):
    if type(plan) is not RestorePlan:
        raise ValueError("publication_plan_invalid")
    value = {
        "archive_digest": plan.archive_digest,
        "target_fingerprint": plan.target_fingerprint,
        "mode": plan.mode,
        "paths": {
            name: [(key, str(path)) for key, path in getattr(plan, name)]
            for name in ("restore", "retire", "preserve", "destinations", "selectors")
        },
        "containers": [
            (key, str(path)) for key, path in getattr(plan, "containers", ())
        ],
        "profile_names": plan.profile_names,
        "metadata": [
            (key, desired.model_dump() if desired else None, applied.model_dump())
            for key, desired, applied in plan.metadata
        ],
        "issues": plan.issues,
    }
    if plan.safety_scope:
        value["safety_scope"] = plan.safety_scope
    if plan.acknowledged_credential_issues:
        value["acknowledged_credential_issues"] = plan.acknowledged_credential_issues
    if plan.local_snapshot is not None:
        value["local_snapshot"] = plan.local_snapshot.record()
    if plan.retained_configs:
        value["retained_configs"] = [row.record() for row in plan.retained_configs]
    if plan.requested_groups is not None:
        value["requested_groups"] = plan.requested_groups
    if plan.effective_groups:
        value["effective_groups"] = plan.effective_groups
    if plan.required_groups:
        value["required_groups"] = plan.required_groups
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _config_scope_candidates(plan, document):
    """Identify plans requiring the finite config-file relation, without IO."""
    from .storage_admission import _CONFIG_CAPTURE_LEAVES, _config_leaf

    if plan.mode != "replace" or plan.target is None:
        return False
    selected = dict(plan.restore)
    affected = {path for _, path in (*plan.restore, *plan.retire)} | {
        item.path for item in plan.target.items if item.logical_id in plan.safety_scope
    }
    return any(
        item.owner in _CONFIG_CAPTURE_LEAVES
        and item.path is not None
        and item.path in affected
        and item.path.name == _config_leaf(item.owner, item.logical_id)
        for item in plan.target.items
    ) or any(
        item.owner_id in _CONFIG_CAPTURE_LEAVES and item.logical_id in selected
        for item in document.files
    )


def _config_publication_scopes(
    plan,
    document,
    root,
    *,
    prepared=None,
    protected=(),
    profiles_override=None,
):
    """Prove fixed installed config leaves against this local replacement plan.

    The result only projects native exclusion to an existing config anchor.
    Artifact receipts, native moves and activation still validate every effect.
    """
    from . import bootstrap
    from .storage_admission import _config_leaf, _rowless_config_leaf

    retained = _retained_config_items(plan, document)
    recheck_retained_configs(plan)
    if not _config_scope_candidates(plan, document):
        return {}
    selected = dict(plan.restore)
    affected = {path for _, path in (*plan.restore, *plan.retire)} | {
        item.path for item in plan.target.items if item.logical_id in plan.safety_scope
    }
    files = {item.logical_id: item for item in document.files}
    producers = {item.logical_id: item for item in document.producer_inventory}
    if profiles_override is None:
        _, profiles = _records(root)
    else:
        profiles = profiles_override
    registry = _registry(root)
    config_paths = {
        selected[key]
        for key, item in files.items()
        if item.owner_id == "config" and key in selected
    }
    config_paths.update(item.path for item in retained.values())
    existing = {
        path
        for row in profiles
        if Path(row["selector"]) in config_paths
        for path in row["roots"]
    }
    # Already-owned paths retain their existing publication protocol. This
    # relation is solely for a fixed leaf beyond those native roots.
    affected = {
        path
        for path in affected
        if not any(
            Path(bound) == path or Path(bound) in path.parents for bound in existing
        )
    }
    imported, imported_keys = {}, {}
    for key, item in files.items():
        leaf = _config_leaf(item.owner_id, key)
        if leaf is None or key not in selected or selected[key] not in affected:
            # Another file of a leaf owner keeps its root protocol (TASK-42115).
            continue
        producer = producers.get(key)
        if (
            producer is None
            or producer.owner_id != item.owner_id
            or producer.status != "included"
            or len(producer.dependencies) != 1
        ):
            raise ValueError("publication_config_relation_unverified")
        config = files.get(producer.dependencies[0])
        if (
            config is None
            or config.owner_id != "config"
            or config.logical_id not in selected
            and config.logical_id not in retained
        ):
            raise ValueError("publication_config_relation_unverified")
        selector = selected.get(config.logical_id) or retained[config.logical_id].path
        path = selected[key]
        if path != selector.parent / leaf:
            raise ValueError("publication_config_relation_unverified")
        imported[path] = (item.owner_id, selector)
        imported_keys[path] = key
    retired = {}
    if plan.local_snapshot is not None and any(
        path in affected for _, path in plan.retire
    ):
        from .later_rollback import _config_file_retirement_scopes

        retired = {
            path: (key, selector)
            for key, path, selector in _config_file_retirement_scopes(plan)
        }
    scopes = {}
    for item in plan.target.items:
        leaf = _config_leaf(item.owner, item.logical_id)
        if leaf is None or item.path not in affected:
            continue
        configs = [
            row
            for row in plan.target.items
            if row.owner == "config"
            and row.status == "included"
            and item.dependencies == (row.logical_id,)
        ]
        if len(configs) != 1:
            raise ValueError("publication_config_relation_unverified")
        selector = configs[0].path
        if (
            selector is None
            or item.path != selector.parent / leaf
            or item.status not in {"unused", "included"}
            or sum(row.path == item.path for row in plan.target.items) != 1
            or selector not in config_paths
            or (
                item.status == "included"
                and (
                    item.metadata is None
                    or item.metadata.kind != "file"
                    or item.metadata.policy != "private"
                )
            )
        ):
            raise ValueError("publication_config_relation_unverified")
        if item.path in imported and imported[item.path] != (item.owner, selector):
            raise ValueError("publication_config_relation_unverified")
        if item.path in selected.values() and item.path not in imported:
            raise ValueError("publication_config_relation_unverified")
        if (
            (item.logical_id, item.path) in plan.retire
            and plan.local_snapshot is not None
            and retired.get(item.path) != (item.logical_id, selector)
        ):
            raise ValueError("publication_config_retirement_unverified")
        if prepared is None and item.status == "unused" and os.path.lexists(item.path):
            raise ValueError("publication_config_source_changed")
        scopes[item.path] = selector
    for path, (owner, selector) in imported.items():
        # TASK-42115: the pet owner lists its seed-once marker only while it
        # exists, so a marker this Replace creates has no target row; its
        # absence stands for the row. Any other leaf needs its row.
        if (
            not _rowless_config_leaf(owner, imported_keys[path])
            or path in scopes
            or any(row.path == path for row in plan.target.items)
            or selector not in config_paths
            or sum(
                row.owner == "config" and row.status == "included" and row.path == selector
                for row in plan.target.items
            )
            != 1
            or prepared is None
            and os.path.lexists(path)
        ):
            continue
        scopes[path] = selector
    if set(imported) - set(scopes):
        raise ValueError("publication_config_relation_unverified")
    if not scopes:
        return scopes
    for selector in set(scopes.values()):
        binding = next(
            (row for row in profiles if row["selector"] == str(selector)), None
        )
        if (
            binding is None
            or registry is None
            or any(name not in registry for name in binding["namespaces"])
            or binding["roots"]
            != sorted(
                {
                    path
                    for name in binding["namespaces"]
                    for path in registry[name]["roots"]
                }
            )
            or not any(
                Path(path) == selector or Path(path) in selector.parents
                for path in binding["roots"]
            )
            or any(
                Path(row["selector"]) != selector
                and Path(row["selector"]).parent == selector.parent
                for row in profiles
            )
        ):
            raise ValueError("publication_config_binding_unverified")
        if prepared is None:
            if bootstrap._binding(selector, profiles, registry) != binding:
                raise ValueError("publication_config_binding_unverified")
        elif (
            prepared.publication is None
            or prepared.publication.plan_digest != _plan_digest(plan)
            or str(selector) not in prepared.publication.selectors
            or not set(binding["namespaces"]) <= set(prepared.publication.namespaces)
        ):
            raise ValueError("publication_config_binding_unverified")
        with pinned_directory(selector.parent) as parent:
            info = os.fstat(parent)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise ValueError("publication_config_parent_unsafe")
        foreign = [
            entry
            for name, entry in registry.items()
            if name not in binding["namespaces"]
        ]
        for path, config in scopes.items():
            if config != selector:
                continue
            if any(_overlap(path, control) for control in (root, *protected)):
                raise ValueError("publication_config_control_overlap")
            tokens = {"path:" + str(path), "path:" + str(path.resolve())}
            try:
                info = os.stat(path, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_nlink != 1
                    or info.st_uid != os.geteuid()
                    or info.st_mode & 0o077
                ):
                    raise ValueError("publication_config_source_unsafe")
                tokens.add(inode_token(info))
            if any(
                tokens.intersection(identity_view(entry["historical"]))
                or any(_overlap(path, Path(value)) for value in entry["roots"])
                or any(
                    _overlap(path, Path(value[5:]))
                    for value in entry["historical"]
                    if value.startswith("path:")
                )
                for entry in foreign
            ):
                raise ValueError("publication_config_foreign_scope")
    return scopes


def _recorded_config_scopes(journal, records, *, plan=None, bootstrap_root=None):
    """Read checked evidence under the caller's journal lock, without relocking."""
    from .plan_records import _load_plan

    checked = _load_plan(journal, records)
    if plan is not None and _plan_digest(plan) != _plan_digest(checked):
        raise ValueError("candidate_plan_mismatch")
    receipt = _CandidateReceipt.model_validate(records[0].evidence)
    with reader._regular(journal.root / "verified-manifest.json") as stream:
        encoded = stream.read(ArchiveLimits().manifest_bytes + 1)
    if hashlib.sha256(encoded).hexdigest() != receipt.manifest_digest:
        raise ValueError("verified_manifest_changed")
    document = reader._manifest(encoded, ArchiveLimits(), True)
    row = next((row for row in records if row.event == "prepared"), None)
    prepared = _Prepared.model_validate(row.evidence) if row else None
    from .bootstrap import default_bootstrap_root

    root = (
        Path(prepared.publication.bootstrap_root)
        if prepared and prepared.publication
        else Path(bootstrap_root)
        if bootstrap_root is not None
        else default_bootstrap_root()
    )
    if bootstrap_root is not None and root != Path(bootstrap_root):
        raise ValueError("publication_context_unverified")
    profiles = None
    if prepared is not None and _config_scope_candidates(checked, document):
        from .bootstrap import MAX_RECORDS

        with pinned_directory(root) as parent:
            names = os.listdir(parent)
        if len(names) > MAX_RECORDS:
            raise ValueError("too_many_records")
        if any(name.startswith("activation-update-") for name in names):
            from .control_records import _config_recovery_profiles

            profiles = _config_recovery_profiles(journal, prepared, checked, records)
    return _config_publication_scopes(
        checked,
        document,
        root,
        prepared=prepared,
        protected=(journal.root.parent, Path(receipt.stage.path)),
        profiles_override=profiles,
    )


def _publication_scope_path(path, *, items=(), prepared=None, config_scopes=()):
    """Project only checked config leaves and installed SQLite transients."""
    from .models import StorageItem
    from .owner_registry import install_adapters

    if path in config_scopes:
        return config_scopes[path]
    if prepared is not None:
        items = []
        for group in prepared.rollback_sources:
            items.append(
                StorageItem(
                    group.owner_id,
                    group.logical_id,
                    Path(group.source.path),
                    "included",
                    (),
                )
            )
            items.extend(
                StorageItem(
                    "sqlite.transient",
                    key,
                    Path(value.path),
                    "intentionally_excluded",
                    (group.logical_id,),
                )
                for key, value in group.sidecars.items()
            )
    matches = [
        item for item in items if item.path == path and item.owner == "sqlite.transient"
    ]
    if not matches:
        return path
    owners = {owner.owner_id: owner for owner in install_adapters()}
    mains = {_sidecar_main(item, items, owners).path for item in matches}
    if len(mains) != 1:
        raise ValueError("rollback_sidecar_unclassified")
    return mains.pop()


def _finalization_session(session, context, prepared, *, config_scopes=()):
    from .control_records import UNBOUND_NAMESPACE
    from .storage_admission import MaintenanceSession

    if type(session) is not MaintenanceSession:
        raise ValueError("maintenance_session_required")
    MaintenanceSession._check(session)
    session._refresh_roots()
    if UNBOUND_NAMESPACE not in session._names:
        raise ValueError("finalization_unbound_guard_required")
    if session._control != Path(context.bootstrap_root) / "admission":
        raise ValueError("conflicting_admission_authority")
    with pinned_directory(session._control) as fd:
        info = os.fstat(fd)
        if (info.st_dev, info.st_ino) != session._control_identity:
            raise ValueError("finalization_authority_changed")
    registry = _registry(Path(context.bootstrap_root))

    def covered(path):
        # Scope comes from native admission, not the inode the operation is
        # replacing. All move/parent/content checks still observe live objects.
        selected = _publication_scope_path(
            path, prepared=prepared, config_scopes=config_scopes
        ).resolve(strict=False)
        return any(
            selected == root or (directory and root in selected.parents)
            for root, directory in session._publication_roots
        )

    if (
        registry is None
        or not set(context.namespaces) <= set(session._names)
        or any(name not in registry for name in context.namespaces)
        or any(
            not covered(path)
            for path in (
                *map(Path, context.selectors),
                *_publication_targets(prepared),
                *(
                    Path(path)
                    for name in context.namespaces
                    for path in registry[name]["roots"]
                ),
            )
        )
    ):
        raise ValueError("finalization_scope_uncovered")


def _activation_proof(journal, context, generation, selectors, owners):
    """Read and flush the exact pair plus immutable requirements, never approvals."""
    from .activation import ActivationStore, _private
    from .bootstrap import _binding, _control_records

    root = Path(context.bootstrap_root)
    _, profiles, associations = _control_records(root)
    registry = _registry(root)
    from .effective_roots import check_redundant_profiles

    # Recheck exhaustive current ownership after paired writes and before this
    # operation can clear its fence; a newly foreign profile is not ignored.
    check_redundant_profiles(registry, profiles)
    store = ActivationStore(journal.root.parent / "activation")
    paths = []
    for selector in selectors:
        profile = next((p for p in profiles if p["selector"] == selector), None)
        association = next((a for a in associations if a["selector"] == selector), None)
        if (
            profile is None
            or association is None
            or _binding(Path(selector), [profile], registry) is None
        ):
            raise ValueError("finalization_activation_unverified")
        expected = {
            "operation_id": journal.operation_id,
            "generation": generation,
            "owners": owners,
            "namespaces": profile["namespaces"],
            "store_root": str(store.root),
        }
        if (
            profile.get("activation") != expected
            or association["activation"] != expected
            or not set(profile["namespaces"]) <= set(context.namespaces)
        ):
            raise ValueError("finalization_activation_unverified")
        with _private(root) as parent:
            for prefix, value in (("profile-", profile), ("activation-", association)):
                name = prefix + _key(selector) + ".json"
                journal._flush_record(parent, name, value)
                paths.append(root / name)
            flush_directory(parent)
    directory = store._generation(generation)
    with _private(directory) as parent:
        requirement = store._required(parent, generation)
        if requirement.owners != owners:
            raise ValueError("finalization_activation_unverified")
        journal._flush_record(parent, "required.json", requirement.model_dump())
        flush_directory(parent)
    paths.append(directory / "required.json")
    return [observe_artifact(path) for path in sorted(paths)]


def finalize_candidate(candidate: Path, plan: RestorePlan, journal, *, session) -> str:
    """Commit current installed proof and retire only its pending native fence.

    Internal executor composition: the caller retains the actual session through
    publication and completion, including bootstrap.unbound so new unbound storage
    users remain blocked after pointer retirement. That guard is not an affected
    profile namespace and does not enter the pending record or activation binding.
    Config-owned restored items are selectors; managed
    relocation directories are not. A restored config requires every installed
    activation-required capability, including omitted/preserved dependent stores.
    Existing per-owner reviews survive identical retries. No service is started.

    An absent pointer is accepted only with this operation's durable typed commit
    and freshly rechecked installed objects and paired activation identities. An
    unlink/barrier failure may be retried under fresh native recovery maintenance;
    this reestablishes the bootstrap barrier without recreating a pointer.
    """
    from .activation import bind_activation
    from .owner_registry import install_adapters
    from .plan_records import load_plan
    from .staging import _items

    checked_plan = load_plan(journal)
    if _plan_digest(checked_plan) != _plan_digest(plan):
        raise ValueError("publication_context_unverified")
    with journal._locked(exclusive=True) as parent:
        records = journal._records(parent)
        row = next((row for row in records if row.event == "prepared"), None)
        if row is None:
            raise ValueError("publication_incomplete")
        prepared = _Prepared.model_validate(row.evidence)
        context = prepared.publication
        if context is None or context.plan_digest != _plan_digest(plan):
            raise ValueError("publication_context_unverified")
        config_scopes = _recorded_config_scopes(journal, records)
        _finalization_session(session, context, prepared, config_scopes=config_scopes)
        if any(
            not _safety_source_matches(row.source) for row in prepared.safety_sources
        ):
            raise ValueError("safety_source_changed")
        committed = records[-1] if records[-1].event == "committed" else None
        _pending(
            journal,
            context,
            targets=_publication_targets(prepared),
            committed=committed,
            config_scopes=config_scopes,
        )
    root = Path(context.bootstrap_root)
    name = "pending-" + _key(journal.operation_id) + ".json"
    with pinned_directory(root) as parent:
        root_identity = (os.fstat(parent).st_dev, os.fstat(parent).st_ino)
        before = observe_artifact(root / name) if os.path.lexists(root / name) else None
    installed = _validate_installed(journal, candidate, plan, session=session)
    with journal._locked(exclusive=True) as parent:
        records = journal._records(parent)
        _finalization_session(session, context, prepared, config_scopes=config_scopes)
        with reader._regular(journal.root / "verified-manifest.json") as stream:
            manifest = stream.read(ArchiveLimits().manifest_bytes + 1)
        if hashlib.sha256(manifest).hexdigest() != installed["manifest_digest"]:
            raise ValueError("verified_manifest_changed")
        doc = reader._manifest(manifest, ArchiveLimits(), True)
        selectors = sorted(
            {
                str(item.path)
                for item in _items(doc, plan).values()
                if item.owner == "config" and item.status == "included"
            }
            | {str(row.config_path) for row in plan.retained_configs}
        )
        if not selectors or not set(selectors) <= set(context.selectors):
            raise ValueError("finalization_config_selector_required")
        owners = sorted(
            owner.owner_id for owner in install_adapters() if owner.activation_required
        )
        prior = next(
            (row for row in records if row.event == "activation_recorded"), None
        )
        if prior is None:
            for selector in selectors:
                bind_activation(
                    root,
                    journal.operation_id,
                    Path(selector),
                    prepared.generation,
                    tuple(owners),
                    session=session,
                    plan=checked_plan,
                )
        proof = {
            "generation": prepared.generation,
            "plan_digest": context.plan_digest,
            "installed_digest": _evidence_digest(installed),
            "selectors": selectors,
            "owners": owners,
            "records": _activation_proof(
                journal, context, prepared.generation, selectors, owners
            ),
        }

        def check_installed():
            recheck_retained_configs(plan)
            _check_preserved_settings(plan, session, candidate, context.descriptor)
            for item in prepared.artifacts:
                if item.action == "retire":
                    _check_parents(item)
                    if (
                        _states(prepared, logical_id=item.logical_id)[item.logical_id]
                        != "retired"
                    ):
                        raise ValueError("installed_objects_changed")
            if any(
                not _matches(_Object.model_validate(item), item["path"], metadata=True)
                for item in installed["artifacts"]
            ):
                raise ValueError("installed_evidence_changed")

        check_installed()
        if prior is None:
            journal._append(parent, "activation_recorded", proof)
        elif prior.evidence != proof:
            raise ValueError("finalization_activation_changed")
        check_installed()
        catalog_proof = None
        if prepared.isolated_profiles:
            catalog = next(
                (row for row in records if row.event == "catalog_registered"), None
            )
            catalog_proof = {
                "generation": prepared.generation,
                "activation_digest": _evidence_digest(proof),
                "records": _catalog_proof(journal, prepared, register=catalog is None),
            }
            if catalog is None:
                journal._append(parent, "catalog_registered", catalog_proof)
            elif catalog.evidence != catalog_proof:
                raise ValueError("finalization_catalog_changed")
        credential = next(
            (row for row in records if row.event == "credentials_completed"), None
        )
        if prepared.credential_scopes:
            from .replacement import _verify_applied_credentials

            _verify_applied_credentials(
                candidate, journal, session=session, records=records
            )
        if prepared.incoming_credentials and not _matches(
            prepared.incoming_credentials.ciphertext,
            prepared.incoming_credentials.ciphertext.path,
        ):
            raise ValueError("retained_ciphertext_changed")
        check_installed()
        if committed is None:
            journal._append(
                parent,
                "committed",
                {
                    "generation": prepared.generation,
                    "activation_digest": _evidence_digest(proof),
                    "credential_digest": _evidence_digest(credential.evidence)
                    if credential
                    else None,
                    "catalog_digest": _evidence_digest(catalog_proof)
                    if catalog_proof
                    else None,
                },
            )
        journal._flush_records(parent)
        _finalization_session(session, context, prepared, config_scopes=config_scopes)
        check_installed()
        if (
            catalog_proof
            and _catalog_proof(journal, prepared) != catalog_proof["records"]
        ):
            raise ValueError("finalization_catalog_changed")
        if (
            _activation_proof(journal, context, prepared.generation, selectors, owners)
            != proof["records"]
        ):
            raise ValueError("finalization_activation_changed")
        if any(
            not _safety_source_matches(row.source) for row in prepared.safety_sources
        ):
            raise ValueError("safety_source_changed")
        if prepared.incoming_credentials and not _matches(
            prepared.incoming_credentials.ciphertext,
            prepared.incoming_credentials.ciphertext.path,
        ):
            raise ValueError("retained_ciphertext_changed")
        if prepared.credential_scopes:
            _verify_applied_credentials(
                candidate, journal, session=session, records=journal._records(parent)
            )
        committed = journal._records(parent)[-1]
        _pending(
            journal,
            context,
            targets=_publication_targets(prepared),
            durable=True,
            committed=committed,
            config_scopes=config_scopes,
        )
        with pinned_directory(root) as bootstrap:
            info = os.fstat(bootstrap)
            if (info.st_dev, info.st_ino) != root_identity:
                raise ValueError("finalization_authority_changed")
            after = (
                observe_artifact(root / name) if os.path.lexists(root / name) else None
            )
            if after != before:
                raise ValueError("finalization_pending_changed")
            check_installed()
            if before is not None:
                os.unlink(name, dir_fd=bootstrap)
            flush_directory(bootstrap)
    return prepared.generation


def _catalog_proof(journal, prepared, *, register=False):
    """Register/recheck real catalog locators and retained encrypted material."""
    from .profile_catalog import ProfileCatalog, _name

    if prepared.retained_credentials is not None:
        item = prepared.retained_credentials.ciphertext
        if not _matches(item, item.path):
            raise ValueError("retained_ciphertext_changed")
    catalog = ProfileCatalog(journal.root.parent)
    records = []
    for entry in prepared.isolated_profiles:
        config, data = Path(entry.config), Path(entry.data)
        if register:
            catalog.register(entry.profile_id, config, data)
        if catalog.resolve(entry.profile_id) != (config, data):
            raise ValueError("catalog_mapping_changed")
        records.append(observe_artifact(catalog.root / _name(entry.profile_id)))
    return sorted(records, key=lambda row: row["path"])


def _pending(
    journal,
    context,
    *,
    targets=(),
    durable=False,
    committed=None,
    plan=None,
    config_scopes=(),
):
    raw_targets = tuple(targets)
    pending, _ = _records(Path(context.bootstrap_root))
    expected = {
        "version": 1,
        "operation_id": journal.operation_id,
        "namespaces": context.namespaces,
        "selectors": context.selectors,
        "control_root": str(journal.root.parent),
    }
    matching = [row for row in pending if row["operation_id"] == journal.operation_id]
    absent_commit = (
        not matching and committed is not None and committed.event == "committed"
    )
    if matching != [expected] and not absent_commit:
        raise ValueError("publication_pending_mismatch")
    if targets:
        with pinned_directory(journal.root) as parent:
            records = journal._records(parent)
        row = next((row for row in records if row.event == "prepared"), None)
        prepared = _Prepared.model_validate(row.evidence) if row else None
        targets = tuple(
            _publication_scope_path(
                path,
                items=plan.target.items if plan is not None and plan.target else (),
                prepared=prepared,
                config_scopes=config_scopes,
            )
            for path in targets
        )
    registry = _registry(Path(context.bootstrap_root))
    if registry is not None:
        if any(name not in registry for name in context.namespaces):
            raise ValueError("publication_scope_uncovered")
        fenced = [Path(path) for path in context.selectors] + [
            Path(path)
            for name in context.namespaces
            for path in registry[name]["roots"]
        ]
        if any(
            not any(_overlap(target, root) for root in fenced) for target in targets
        ):
            raise ValueError("publication_scope_uncovered")
        # A directory publication can encompass several independently enrolled
        # stores. Every affected store must be fenced, not merely one child.
        for name, entry in registry.items():
            roots = [Path(path) for path in entry["roots"]]
            if name not in context.namespaces and any(
                target in config_scopes and _overlap(target, root)
                for target in raw_targets
                for root in roots
            ):
                raise ValueError("publication_config_foreign_scope")
            if (
                name not in context.namespaces
                and any(_overlap(target, root) for target in targets for root in roots)
                and not any(_overlap(root, fence) for root in roots for fence in fenced)
            ):
                raise ValueError("publication_scope_uncovered")
    if durable:
        from .bootstrap import _validate_ancestry_record
        from .control_records import _ANCESTRY_RECORD, _require_settled_ancestry

        root = Path(context.bootstrap_root)
        _require_settled_ancestry(root)
        with pinned_directory(root) as parent:
            try:
                receipt = _read(parent, _ANCESTRY_RECORD)
            except FileNotFoundError:
                established = False
            else:
                _validate_ancestry_record(root, parent, receipt)
                established = True
            if not absent_commit:
                journal._flush_record(
                    parent, f"pending-{_key(journal.operation_id)}.json", expected
                )
            flush_directory(parent)
        # New registration certifies its creation barriers before the fence.
        # Unresolved older operations have no proof: retain their old barriers.
        if not established and not absent_commit:
            for ancestor in root.parents:
                if ancestor == Path(root.anchor):
                    break
                with pinned_directory(ancestor) as parent:
                    flush_directory(parent)


def _preserved_settings_digest(descriptor):
    """Require staging's finite preservation proof before accepting Settings."""
    expected = descriptor.get("preserved_settings_fingerprint")
    if (
        type(expected) is not str or len(expected) != 64
        or any(char not in "0123456789abcdef" for char in expected)
    ):
        raise ValueError("preserved_settings_proof_required")
    return expected


def _descriptor(candidate, plan):
    with pinned_directory(candidate) as fd:
        if os.fstat(fd).st_uid != os.geteuid() or os.fstat(fd).st_mode & 0o077:
            raise ValueError("private_candidate_required")
        document = _read(fd, "candidate.json", max_bytes=RECOVERY_RECORD_BYTES)
    if (
        document.get("archive_digest") != plan.archive_digest
        or document.get("target_fingerprint") != plan.target_fingerprint
    ):
        raise ValueError("candidate_plan_mismatch")
    if document.get("profile_names") != dict(plan.profile_names) or document.get(
        "issues"
    ) != list(plan.issues):
        raise ValueError("candidate_plan_mismatch")
    if document.get("local_snapshot") != (
        plan.local_snapshot.record() if plan.local_snapshot else None
    ):
        raise ValueError("candidate_plan_mismatch")
    if document.get("retained_configs", []) != [
        row.record() for row in plan.retained_configs
    ]:
        raise ValueError("candidate_plan_mismatch")
    if plan.mode == "replace" and "settings" in plan.effective_groups:
        _preserved_settings_digest(document)
    roots = [Path(value) for value in document["private_roots"]]
    for root in roots:
        with pinned_directory(root) as fd:
            if os.fstat(fd).st_uid != os.geteuid() or os.fstat(fd).st_mode & 0o077:
                raise ValueError("private_candidate_required")
    rows = document["artifacts"]
    if len(rows) != len(plan.restore) or {
        row["logical_id"]: Path(row["destination"]) for row in rows
    } != dict(plan.restore):
        raise ValueError("candidate_mapping_mismatch")
    for row in [*document.get("containers", []), *rows]:
        path = Path(row["candidate"])
        if not any(root in path.parents for root in roots):
            raise ValueError("candidate_root_mismatch")
        observed = observe_artifact(path)
        info = os.stat(path, follow_symlinks=False)
        if (
            row["identity"]
            != [info.st_dev, info.st_ino, info.st_mode, info.st_mtime_ns]
            or observed["kind"] != row["kind"]
        ):
            raise ValueError("candidate_identity_changed")
        if row["kind"] == "file" and (
            row["size"] != info.st_size or row["sha256"] != reader._hash(path, Event())
        ):
            raise ValueError("candidate_content_changed")
    containers = document.get("containers", [])
    if {row["logical_id"]: Path(row["destination"]) for row in containers} != dict(
        getattr(plan, "containers", ())
    ):
        raise ValueError("candidate_container_mismatch")
    return document


def _flush_original(fd, device):
    """Flush existing owned bytes without normalizing their supported metadata."""
    info = os.fstat(fd)
    if info.st_dev != device or info.st_uid != os.geteuid():
        raise ValueError("retirement_identity_changed")
    if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
        flush_file(fd)
    elif stat.S_ISDIR(info.st_mode):
        for name in os.listdir(fd):
            child = os.open(
                name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd
            )
            try:
                _flush_original(child, device)
            finally:
                os.close(child)
        flush_directory(fd)
    else:
        raise ValueError("retirement_object_unverified")


def _retire(item):
    source, destination = Path(item.target), Path(item.retained)
    with (
        pinned_directory(source.parent) as source_parent,
        pinned_directory(destination.parent) as target_parent,
    ):
        parents = {row.path: (row.device, row.inode) for row in item.parents}
        for path, fd in (
            (source.parent, source_parent),
            (destination.parent, target_parent),
        ):
            info = os.fstat(fd)
            if parents.get(str(path)) != (info.st_dev, info.st_ino):
                raise ValueError("publication_parent_changed")
        identity = native_identity(target_parent)
        for operation in (
            "publish_new",
            "publish_directory"
            if item.previous.kind == "directory"
            else "publish_file",
        ):
            allowed, reason = _qualified_identity(operation, identity)
            if not allowed:
                raise ValueError(reason)
        fd = os.open(
            source.name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=source_parent,
        )
        try:
            if os.fstat(fd).st_dev != os.fstat(target_parent).st_dev:
                raise ValueError("cross_volume_retirement_unqualified")
            _flush_original(fd, os.fstat(fd).st_dev)
            if not _matches(item.previous_metadata, item.target, metadata=True):
                raise ValueError("retirement_identity_changed")
            if os.stat(
                source.name, dir_fd=source_parent, follow_symlinks=False
            ) != os.fstat(fd):
                raise ValueError("retirement_identity_changed")
            _rename_new(source_parent, source.name, target_parent, destination.name)
            flush_directory(target_parent)
            flush_directory(source_parent)
        finally:
            os.close(fd)
    if not _matches(item.previous_metadata, item.retained, metadata=True):
        raise ValueError("retirement_identity_changed")


def _parent_evidence(path, containers):
    if str(path) in containers:
        candidate = Path(containers[str(path)])
    else:
        candidate = path
    with pinned_directory(candidate) as fd:
        info = os.fstat(fd)
        return {"path": str(path), "device": info.st_dev, "inode": info.st_ino}


def _check_parents(item):
    expected = {str(Path(item.target).parent)}
    if item.retained:
        expected.add(str(Path(item.retained).parent))
    if item.candidate:
        expected.add(str(Path(item.candidate.path).parent))
    if {row.path for row in item.parents} != expected:
        raise ValueError("publication_parent_unverified")
    try:
        for row in item.parents:
            with pinned_directory(Path(row.path)) as fd:
                info = os.fstat(fd)
                if (info.st_dev, info.st_ino) != (row.device, row.inode):
                    raise ValueError("publication_parent_changed")
    except (OSError, RuntimeError):
        raise ValueError("publication_parent_changed") from None


def _directory_state(path, *, _custody=None):
    pin = pinned_directory if _custody is None else _custody.pinned_directory
    with pin(Path(path)) as fd:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid():
            raise ValueError("directory_metadata_changed")
        return _DirectoryState(
            path=str(path),
            device=info.st_dev,
            inode=info.st_ino,
            mode=stat.S_IMODE(info.st_mode),
            mtime_ns=info.st_mtime_ns,
            ctime_ns=info.st_ctime_ns,
        )


def _observe_safety_source(path):
    """Observe explicit safety metadata without traversing unselected children."""
    path = Path(path)
    if not stat.S_ISDIR(os.stat(path, follow_symlinks=False).st_mode):
        return observe_artifact(path, metadata=True)
    return _observe_safety_directory(path)


def _observe_safety_directory(path, *, _custody=None):
    """Observe only a pinned directory; substitutions never trigger payload reads."""
    state = _directory_state(path, _custody=_custody)
    return _Object(
        path=state.path,
        device=state.device,
        inode=state.inode,
        kind="directory",
        size=0,
        sha256=_evidence_digest(
            {
                "safety_directory_metadata": state.model_dump(exclude={"path"}),
            }
        ),
    ).model_dump()


def _safety_source_matches(source):
    """Check the finite safety witness; ordinary artifact semantics stay intact."""
    try:
        actual = (
            _observe_safety_directory(source.path)
            if source.kind == "directory"
            else _observe_safety_source(source.path)
        )
        return actual == source.model_dump()
    except (OSError, ValueError, RecursionError):
        return False


def _builtin_safety_scope(plan, artifacts, directory_metadata):
    """Require whole declared trees for the two installed persona safety owners."""
    if not plan.safety_scope:
        return
    selected = {
        i.logical_id: i for i in plan.target.items if i.logical_id in plan.safety_scope
    }
    builtin = [
        i
        for i in selected.values()
        if i.owner in {"persona.visual_identity_builtin", "persona.assets"}
    ]
    if not builtin:
        return
    available = set(selected)
    for item in plan.target.items:
        if item.path is not None and (
            any(
                row["previous"] is not None
                and (
                    item.path == Path(row["target"])
                    or Path(row["target"]) in item.path.parents
                )
                for row in artifacts
            )
            or any(
                item.path == Path(row["previous"]["path"]) for row in directory_metadata
            )
        ):
            available.add(item.logical_id)
    for item in builtin:
        owner = item.owner
        meta = item.metadata
        root = selected.get(meta.root_id) if meta else None
        parent = selected.get(meta.parent_id) if meta and meta.parent_id else None
        if (
            root is None
            or root.owner != owner
            or root.metadata is None
            or root.status != "included_directory"
            or root.metadata.parent_id is not None
            or root.metadata.relative_path != ""
            or root.metadata.root_id != root.logical_id
            or item.path != root.path / meta.relative_path
            or meta.kind
            != ("directory" if item.status == "included_directory" else "file")
            or item is not root
            and (
                parent is None
                or parent.owner != owner
                or parent.status != "included_directory"
                or parent.path != item.path.parent
            )
            or not set(item.dependencies) <= available
            or any(
                other.logical_id not in selected
                for other in plan.target.items
                if other.owner == owner
                and other.metadata is not None
                and other.metadata.root_id == meta.root_id
            )
        ):
            raise ValueError("safety_scope_incomplete")


def _directory_expected(prepared, records):
    expected = {
        item.previous.path: item.previous for item in prepared.directory_metadata
    }
    for record in records:
        if record.event in {"artifact_retired", "artifact_published", "move_observed"}:
            for value in record.evidence.get("directories", []):
                state = _DirectoryState.model_validate(value)
                expected[state.path] = state
        elif record.event == "directory_metadata_applied":
            state = _DirectoryState.model_validate(record.evidence["observed"])
            expected[state.path] = state
    return expected


def _directory_transition_states(before, mode, mtime_ns):
    # The native sequence is fchmod, then utime; the fourth Cartesian pair
    # (old mode, new time) is not an interrupted operation when both differ.
    return {(before.mode, before.mtime_ns), (mode, before.mtime_ns), (mode, mtime_ns)}


def _check_directory_states(prepared, records):
    expected = _directory_expected(prepared, records)
    for item in prepared.directory_metadata:
        with pinned_directory(Path(item.parent.path)) as fd:
            info = os.fstat(fd)
            if (info.st_dev, info.st_ino) != (item.parent.device, item.parent.inode):
                raise ValueError("publication_parent_changed")
        state = _directory_state(item.previous.path)
        intent = next(
            (
                row
                for row in records
                if row.event == "directory_metadata_started"
                and row.evidence["logical_id"] == item.logical_id
            ),
            None,
        )
        applied = any(
            row.event == "directory_metadata_applied"
            and row.evidence["logical_id"] == item.logical_id
            for row in records
        )
        if intent is not None and not applied:
            before = _DirectoryState.model_validate(intent.evidence["before"])
            if (state.device, state.inode) != (before.device, before.inode) or (
                state.mode,
                state.mtime_ns,
            ) not in _directory_transition_states(
                before, item.applied.mode, item.applied.mtime_ns
            ):
                raise ValueError("directory_metadata_changed")
        elif state != expected[item.previous.path]:
            raise ValueError("directory_metadata_unproven")


def _directory_observations(prepared, item):
    observations = []
    for row in prepared.directory_metadata:
        if row.previous.path != str(Path(item.target).parent):
            continue
        state = _directory_state(row.previous.path)
        if (state.device, state.inode, state.mode) != (
            row.previous.device,
            row.previous.inode,
            row.previous.mode,
        ):
            raise ValueError("directory_metadata_changed")
        observations.append(state.model_dump())
    return observations


def _publication_targets(prepared):
    return (
        [Path(item.source.path) for item in prepared.safety_sources]
        + [Path(item.target) for item in prepared.artifacts]
        + [Path(item.previous.path) for item in prepared.directory_metadata]
    )


def _sidecar_main(item, items, owners):
    """Resolve only the exact locally classified transient main/WAL/SHM relation."""
    if item.owner != "sqlite.transient":
        return item
    main = next(
        (
            row
            for row in items
            if len(item.dependencies) == 1 and row.logical_id == item.dependencies[0]
        ),
        None,
    )
    adapter = owners.get(main.owner) if main else None
    policy = (
        _item_validator(adapter, main).schema_policy()
        if adapter and main.path
        else None
    )
    if (
        main is None
        or main.path is None
        or policy is None
        or not policy.schema_sql
        or item.status != "intentionally_excluded"
        or item.path
        not in {Path(str(main.path) + suffix) for suffix in ("-wal", "-shm")}
    ):
        raise ValueError("rollback_sidecar_unclassified")
    return main


def _rollback_sources(plan, artifacts, owners):
    """Bind installed SQLite ownership and physical groups before safety capture."""
    if plan.target is None:
        return []
    groups = []
    for item in plan.target.items:
        if item.path is None or item.owner not in owners:
            continue
        policy = _item_validator(owners[item.owner], item).schema_policy()
        if item.status != "included" or policy is None or not policy.schema_sql:
            continue
        sidecars = {}
        for row in sorted(plan.target.items, key=lambda value: value.logical_id):
            if row.owner != "sqlite.transient":
                continue
            main = _sidecar_main(row, plan.target.items, owners)
            # Semantic aliases at one declared path share the same live WAL/SHM.
            # A hardlink or another pathname never borrows that path's sidecars.
            if (
                row.path.exists()
                and not any(existing.path == row.path for existing in sidecars.values())
                and (
                    main.logical_id == item.logical_id
                    or item.shared_group
                    and main.shared_group == item.shared_group
                    and main.path == item.path
                )
            ):
                sidecars[row.logical_id] = row
        paths = [item.path, *(row.path for row in sidecars.values())]
        affected = sorted(
            row["logical_id"]
            for row in artifacts
            if row["previous"] is not None
            and any(
                path == Path(row["target"]) or Path(row["target"]) in path.parents
                for path in paths
            )
        )
        if not affected:
            continue
        if not any(
            row["previous"] is not None
            and (
                item.path == Path(row["target"])
                or Path(row["target"]) in item.path.parents
            )
            for row in artifacts
        ):
            raise ValueError("rollback_sidecar_main_unaffected")
        actual_sidecars = {
            Path(str(item.path) + suffix)
            for suffix in ("-wal", "-shm")
            if os.path.lexists(str(item.path) + suffix)
        }
        if actual_sidecars != {row.path for row in sidecars.values()}:
            raise ValueError("rollback_sidecar_unclassified")
        groups.append(
            {
                "logical_id": item.logical_id,
                "owner_id": item.owner,
                "source": observe_artifact(item.path, metadata=True),
                "sidecars": {
                    key: observe_artifact(row.path, metadata=True)
                    for key, row in sidecars.items()
                },
                "artifacts": affected,
            }
        )
    return sorted(groups, key=lambda row: row["logical_id"])


def _prepare(
    journal,
    candidate,
    plan,
    bootstrap_root,
    namespaces,
    selectors,
    generation,
    *,
    replacement_profiles=(),
    incoming_credentials=None,
    _source_archive=None,
    _source_read_budget=None,
    _source_journal=None,
    _source_session=None,
    _source_cancel=None,
):
    from .mobile_empty_history import _publication_source_context

    mobile_source = _publication_source_context(
        journal,
        plan,
        bootstrap_root,
        namespaces,
        _source_archive,
        _source_read_budget,
        _source_journal,
        _source_session,
        _source_cancel,
    )
    with journal._locked(exclusive=True) as parent:
        records = journal._records(parent)
        if len(records) != 1 or records[0].event != "candidate_staged":
            raise ValueError("candidate_receipt_required")
        receipt = _CandidateReceipt.model_validate(records[0].evidence)
        if (
            receipt.plan_digest != _plan_digest(plan)
            or receipt.archive_digest != plan.archive_digest
        ):
            raise ValueError("candidate_plan_mismatch")
        if (
            receipt.stage.path != str(candidate)
            or not _matches(receipt.stage, str(candidate))
            or not _matches(receipt.descriptor, str(candidate / "candidate.json"))
        ):
            raise ValueError("candidate_receipt_changed")
        context = _PublicationContext(
            bootstrap_root=str(bootstrap_root),
            namespaces=list(Admission._names(namespaces)),
            selectors=[str(path) for path in selectors],
            archive_digest=plan.archive_digest,
            plan_digest=_plan_digest(plan),
            descriptor=receipt.descriptor,
        )
        from .staging import _items

        with reader._regular(journal.root / "verified-manifest.json") as stream:
            manifest = stream.read(ArchiveLimits().manifest_bytes + 1)
        if hashlib.sha256(manifest).hexdigest() != receipt.manifest_digest:
            raise ValueError("verified_manifest_changed")
        doc = reader._manifest(manifest, ArchiveLimits(), True)
        # Managed DB/data relocation keys stay bound by the plan, not fingerprinted
        # as config selectors. Data-only primitives may retain a local selector.
        restored_selectors = {
            str(item.path)
            for item in _items(doc, plan).values()
            if item.owner == "config" and item.status == "included"
        }
        restored_selectors.update(
            str(item.path) for item in _retained_config_items(plan, doc).values()
        )
        if not restored_selectors <= set(context.selectors):
            raise ValueError("publication_selector_mismatch")
        config_scopes = _recorded_config_scopes(
            journal,
            records,
            plan=plan,
            bootstrap_root=bootstrap_root,
        )
        _pending(
            journal,
            context,
            targets=[path for _, path in (*plan.restore, *plan.retire)],
            plan=plan,
            config_scopes=config_scopes,
        )
        recheck_targets(plan)
        document = _descriptor(candidate, plan)
        isolated_profiles = [
            _IsolatedProfile.model_validate(row)
            for row in document.get("isolated_profiles", [])
        ]
        retained_credentials = document.get("retained_credentials")
        replacement_profiles = [
            _ReplacementProfile.model_validate(row) for row in replacement_profiles
        ]
        if replacement_profiles and (
            plan.mode != "replace"
            or isolated_profiles
            or {row.config for row in replacement_profiles} != restored_selectors
            or len(replacement_profiles) != len(restored_selectors)
            or len({row.installation_id for row in replacement_profiles})
            != len(replacement_profiles)
        ):
            raise ValueError("replacement_identity_mapping_invalid")

        if isolated_profiles:
            configs = {
                row.logical_id.split(":")[1]: str(dict(plan.restore)[row.logical_id])
                for row in doc.files
                if row.owner_id == "config" and row.logical_id in dict(plan.restore)
            }
            if (
                plan.mode != "isolated"
                or len({row.profile_id for row in isolated_profiles})
                != len(isolated_profiles)
                or len({row.installation_id for row in isolated_profiles})
                != len(isolated_profiles)
                or {row.source_profile: row.config for row in isolated_profiles}
                != configs
                or len(isolated_profiles) != len(configs)
                or any(
                    row.data
                    != str(
                        dict(plan.selectors).get(
                            f"profile:{row.source_profile}:paths.data_dir"
                        )
                    )
                    for row in isolated_profiles
                )
            ):
                raise ValueError("isolated_catalog_intent_invalid")
            if doc.credential_policy != "exclude" and retained_credentials is None:
                raise ValueError("encrypted_retention_required")
        if replacement_profiles:
            if doc.credential_policy != "exclude" and incoming_credentials is None:
                raise ValueError("encrypted_retention_required")
            if incoming_credentials is not None:
                retained = _RetainedCredentials.model_validate(incoming_credentials)
                if (
                    Path(retained.ciphertext.path)
                    != journal.root.parent
                    / ("replacement-" + journal.operation_id)
                    / "credentials.age"
                    or retained.plaintext_digest != receipt.archive_digest
                    or retained.manifest_digest != receipt.manifest_digest
                    or not _matches(retained.ciphertext, retained.ciphertext.path)
                ):
                    raise ValueError("encrypted_retention_unverified")
        if retained_credentials is not None:
            retained = _RetainedCredentials.model_validate(retained_credentials)
            if (
                not isolated_profiles
                or Path(retained.ciphertext.path)
                != journal.root.parent
                / ("isolated-" + journal.operation_id)
                / "credentials.age"
                or retained.plaintext_digest != receipt.archive_digest
                or retained.manifest_digest != receipt.manifest_digest
                or not _matches(retained.ciphertext, retained.ciphertext.path)
            ):
                raise ValueError("encrypted_retention_unverified")
        containers = {
            row["destination"]: row["candidate"]
            for row in document.get("containers", [])
        }
        from .owner_registry import install_adapters

        owners = {owner.owner_id: owner for owner in install_adapters()}
        target_items = (
            {item.path: item for item in plan.target.items} if plan.target else {}
        )
        roots = [Path(path) for path in document["private_roots"]]
        retained_roots = {}
        artifacts = []
        rows = [dict(row, action="container") for row in document.get("containers", [])]
        # A restored projection replaces its complete reviewed root as one unit.
        projection_units = {
            item.path
            for item in (plan.target.items if plan.target else ())
            if item.owner == "rag.projections"
            and item.metadata
            and item.logical_id == item.metadata.root_id
            and (item.logical_id, item.path) in plan.retire
        }
        restored_paths = {path for _, path in plan.restore}
        projection_replacements = projection_units & restored_paths
        # Retire only maximal reviewed objects; their exact subtrees are verified.
        for key, path in sorted(plan.retire, key=lambda row: len(row[1].parts)):
            if any(
                path == root or root in path.parents for root in projection_replacements
            ):
                continue
            if any(
                Path(row["destination"]) in path.parents
                for row in rows
                if row["action"] == "retire"
            ):
                continue
            repeated = next(
                (
                    row
                    for row in rows
                    if row["action"] == "retire" and row["destination"] == str(path)
                ),
                None,
            )
            if repeated is not None:
                aliases = {item.logical_id: item for item in plan.target.items}
                left, right = aliases[key], aliases[repeated["logical_id"]]
                if (
                    left.owner != "sqlite.transient"
                    and right.owner != "sqlite.transient"
                    and left.path == right.path
                    and left.shared_group
                    and left.shared_group == right.shared_group
                ):
                    # Two owners' rows on one shared database file retire once
                    # (the TTS profile store and its reference audio, TASK-41521).
                    continue
                if (
                    left.owner != "sqlite.transient"
                    or right.owner != "sqlite.transient"
                ):
                    raise ValueError("duplicate_retirement_target")
                left = _sidecar_main(left, plan.target.items, owners)
                right = _sidecar_main(right, plan.target.items, owners)
                if left.path != right.path or not (
                    left.logical_id == right.logical_id
                    or left.shared_group
                    and left.shared_group == right.shared_group
                ):
                    raise ValueError("rollback_sidecar_unclassified")
                continue
            rows.append(
                {
                    "logical_id": key,
                    "destination": str(path),
                    "candidate": None,
                    "action": "retire",
                }
            )
        rows.extend(
            dict(row, action="publish")
            for row in document["artifacts"]
            if (
                row["publication_unit"]
                or Path(row["destination"]) in projection_replacements
            )
            and not any(
                root in Path(row["destination"]).parents
                for root in projection_replacements
            )
        )
        for row in rows:
            target = Path(row["destination"])
            if any(
                target == path or target in path.parents for _, path in plan.preserve
            ):
                raise ValueError("publication_preserved_overlap")
            previous = metadata = retained = None
            requires_owner = False
            projection_roots = []
            try:
                os.stat(target, follow_symlinks=False)
            except FileNotFoundError:
                if row["action"] == "retire":
                    raise ValueError("retirement_target_missing") from None
            else:
                if plan.mode != "replace" or row["action"] == "container":
                    raise ValueError("publication_target_occupied")
                previous = observe_artifact(target)
                metadata = observe_artifact(target, metadata=True)
                device = previous["device"]
                if device not in retained_roots:
                    selected = next(
                        (root for root in roots if os.stat(root).st_dev == device), None
                    )
                    if selected is None:
                        raise ValueError("retirement_volume_unavailable")
                    retained_root = selected / (
                        "retained-"
                        + hashlib.sha256(journal.operation_id.encode()).hexdigest()
                    )
                    create_private_directory(retained_root)
                    retained_roots[device] = retained_root
                retained = str(
                    retained_roots[device]
                    / hashlib.sha256(row["logical_id"].encode()).hexdigest()
                )
                source = target_items.get(target)
                source = (
                    _sidecar_main(source, plan.target.items, owners) if source else None
                )
                owner = owners.get(source.owner) if source else None
                if owner is None:
                    raise ValueError("rollback_owner_unavailable")
                from .projection_publication import projection_groups

                projection_items = [
                    item
                    for item in plan.target.items
                    if item.path is not None
                    and (item.path == target or target in item.path.parents)
                    and item.owner == "rag.projections"
                ]
                for key, group in projection_groups(projection_items).items():
                    projection_root = next(
                        item.path for item in group if item.logical_id == key
                    )
                    evidence = observe_artifact(projection_root, metadata=True)
                    if evidence not in projection_roots:
                        projection_roots.append(evidence)
                for local_path, local_item in target_items.items():
                    if local_path is not None and (
                        local_path == target or target in local_path.parents
                    ):
                        main = _sidecar_main(local_item, plan.target.items, owners)
                        local_owner = owners.get(main.owner)
                        if local_owner is None:
                            raise ValueError("rollback_owner_unavailable")
                        policy = _item_validator(local_owner, main).schema_policy()
                        requires_owner |= policy is not None and bool(policy.schema_sql)
            artifacts.append(
                {
                    "logical_id": row["logical_id"],
                    "action": row["action"],
                    "candidate": observe_artifact(Path(row["candidate"]))
                    if row["candidate"]
                    else None,
                    "target": str(target),
                    "previous": previous,
                    "retained": retained,
                    "previous_metadata": metadata,
                    "rollback_requires_owner": requires_owner,
                    "rollback_projection_roots": projection_roots,
                    "parents": [
                        _parent_evidence(path, containers)
                        for path in sorted(
                            {target.parent}
                            | ({Path(retained).parent} if retained else set())
                            | (
                                {Path(row["candidate"]).parent}
                                if row["candidate"]
                                else set()
                            )
                        )
                    ],
                }
            )
        installed_paths = []
        directory_metadata = []
        from .restore_plan import _shared_directory_aliases, _tokenizer_container_owner

        tokenizer_directories = {}
        shared_directories = _shared_directory_aliases(doc)
        for row in [*document["artifacts"], *document.get("containers", [])]:
            target = Path(row["destination"])
            moved = any(
                item["candidate"] is not None
                and (
                    target == Path(item["target"])
                    or Path(item["target"]) in target.parents
                )
                and item["action"] != "container"
                for item in artifacts
            ) or row in document.get("containers", [])
            source = Path(row["candidate"]) if moved else target
            if row["kind"] == "directory" and not moved:
                local = target_items.get(target)
                owner = local.owner if local is not None else None
                tokenizer = None
                if (
                    plan.mode == "isolated"
                    and plan.target is None
                    and dict(plan.destinations).get(row["logical_id"]) == target
                    and dict(plan.restore).get(row["logical_id"]) == target
                ):
                    tokenizer = _tokenizer_container_owner(
                        doc, row["logical_id"], target, owners
                    )
                    owner = tokenizer
                if owner is None or owner not in owners:
                    raise ValueError("directory_metadata_owner_required")
                intent = {
                    "logical_id": row["logical_id"],
                    "owner_id": owner,
                    "previous": _directory_state(target).model_dump(),
                    "parent": _parent_evidence(target.parent, {}),
                    "applied": row["applied_metadata"],
                }
                previous = tokenizer_directories.get(target)
                if tokenizer is not None and previous is not None:
                    if (
                        row.get("alias_of") != previous["logical_id"]
                        or row["logical_id"] not in shared_directories
                        or shared_directories[row["logical_id"]]
                        != shared_directories.get(previous["logical_id"])
                        or any(
                            intent[key] != previous[key]
                            for key in ("owner_id", "previous", "parent", "applied")
                        )
                    ):
                        raise ValueError("directory_metadata_alias_changed")
                else:
                    directory_metadata.append(intent)
                    if tokenizer is not None:
                        tokenizer_directories[target] = intent
            info = os.stat(source, follow_symlinks=False)
            installed_paths.append(
                {"path": str(target), "device": info.st_dev, "inode": info.st_ino}
            )
        if plan.mode == "replace":
            credential_issues = (
                ["credential_isolated_retention_required"]
                if any(
                    json.loads(value)["action"] == "retain"
                    for value in document.get("credential_scopes", {}).values()
                )
                else []
            )
            if document.get("credential_issues", []) != credential_issues or not set(
                credential_issues
            ) <= set(plan.acknowledged_credential_issues):
                raise ValueError("credential_omission_acknowledgement_required")
        credential_material = (
            document.get("credential_material") if plan.mode == "replace" else None
        )
        if document.get("credential_scopes") and plan.mode == "replace":
            if credential_material is None:
                raise ValueError("credential_material_unverified")
            material = _Object.model_validate(credential_material)
            if material.path != str(
                candidate / "credential-recovery.json"
            ) or not _matches(material, material.path):
                raise ValueError("credential_material_unverified")
        safety_sources = []
        _builtin_safety_scope(plan, artifacts, directory_metadata)
        target_by_id = (
            {item.logical_id: item for item in plan.target.items} if plan.target else {}
        )
        history_candidates = []
        for key in plan.safety_scope:
            item = target_by_id[key]
            history_candidate = (
                mobile_source
                and item.owner == "agents.history"
                and item.status == "included_directory"
            )
            adapter = owners.get(item.owner)
            policy = _item_validator(adapter, item).schema_policy() if adapter else None
            if (
                item.status not in {"included", "included_directory"}
                or item.status == "included_directory"
                and item.owner
                not in {"persona.visual_identity_builtin", "persona.assets"}
                and not history_candidate
                or adapter is None
                or policy is None
                or policy.schema_sql
                or (item.logical_id, item.path) not in plan.preserve
                or item.shared_group
                and any(
                    other.logical_id not in plan.safety_scope
                    for other in plan.target.items
                    if other.shared_group == item.shared_group
                )
            ):
                raise ValueError("safety_scope_capability_unavailable")
            if history_candidate:
                from .mobile_empty_history import _publication_history_observation

                _source_read_budget.container(len(history_candidates) + 1)
                history_candidates.append(item)
                observation = _publication_history_observation(
                    item,
                    plan,
                    context,
                    _source_session,
                    _source_read_budget,
                    _source_cancel,
                )
            else:
                observation = _observe_safety_source(item.path)
            safety_sources.append(
                {"logical_id": key, "owner_id": item.owner, "source": observation}
            )
        if tokenizer_directories:
            recheck_targets(plan)
        from .journal import MAX_EVENTS

        # A replacement unit needs at most six forward move records and four
        # reverse move records. Reserve additional records for reconciliation,
        # directory metadata, credential recovery and activation before any
        # target or credential mutation. Count publication units: a new tree
        # containing many files is still published with one directory move.
        required_events = (
            len(records)
            + 100
            + 12 * len(artifacts)
            + 8 * len(directory_metadata)
            + 8 * len(document.get("credential_scopes", {}))
            + 12 * (len(isolated_profiles) + len(replacement_profiles))
        )
        if required_events >= MAX_EVENTS:
            raise ValueError("recovery_event_budget")
        evidence = {
            "generation": generation,
            "mode": plan.mode,
            "isolated_profiles": [row.model_dump() for row in isolated_profiles],
            "retained_credentials": retained_credentials,
            "replacement_profiles": [row.model_dump() for row in replacement_profiles],
            "safety_sources": safety_sources,
            "incoming_credentials": incoming_credentials,
            "credential_scopes": document.get("credential_scopes", {})
            if plan.mode == "replace"
            else {},
            "credential_material": credential_material,
            "artifacts": artifacts,
            "publication": context.model_dump(),
            "installed_paths": installed_paths,
            "rollback_sources": _rollback_sources(plan, artifacts, owners),
            "directory_metadata": directory_metadata,
        }
        if history_candidates:
            from .mobile_builtin_preservation import _mobile_safety_members

            # Price the extra validated clone before constructing it. The ordinary
            # journal evidence already exists; no replacement allowance is issued.
            _source_read_budget.value(evidence, text_copies=2)
            _source_read_budget.value(evidence)
            proposed = _Prepared.model_validate(evidence)
            members = _mobile_safety_members(
                plan,
                journal,
                parent,
                proposed,
                receipt,
                _source_session,
                _source_archive,
                _source_journal,
                _source_read_budget,
                _source_cancel,
            )
            if any(members.get(item.logical_id) != item for item in history_candidates):
                raise ValueError("mobile_safety_source_binding_unverified")
        journal._append(parent, "prepared", evidence)


def _archive_object(document, logical_id, *, metadata=False):
    """Compute exactly the raw file/subtree represented by a manifest record."""
    entries = {row.logical_id: row for row in (*document.directories, *document.files)}
    selected = entries.get(logical_id)
    if selected is None:
        raise ValueError("rollback_coverage_missing")
    directory_ids = {row.logical_id for row in document.directories}
    base = Path(selected.relative_path)
    chosen = [
        row
        for row in entries.values()
        if row.logical_id == logical_id
        or logical_id in directory_ids
        and row.root_id == selected.root_id
        and base in Path(row.relative_path).parents
    ]
    rows, total = [], 0
    for row in sorted(chosen, key=lambda row: Path(row.relative_path).parts):
        relative = (
            ""
            if row.logical_id == logical_id
            else "/" + Path(row.relative_path).relative_to(base).as_posix()
        )
        if row.logical_id in directory_ids:
            value = (relative, "directory")
        else:
            value = (relative, "file", row.size, row.sha256)
            total += row.size
        if metadata:
            if row.metadata is None:
                raise ValueError("rollback_metadata_unverified")
            value += (row.metadata.mode, row.metadata.mtime_ns)
        rows.append(value)
    # Filesystem traversal is depth-first; lexicographic path order matches it.
    return total, hashlib.sha256(
        json.dumps(rows, separators=(",", ":")).encode()
    ).hexdigest()


def _verify_rollback(journal, path, password, work_root, cancel, coverage):
    with journal._locked(exclusive=True) as parent:
        records = journal._records(parent)
        if not records or records[-1].event != "prepared":
            raise ValueError("rollback_preparation_required")
        prepared = _Prepared.model_validate(records[-1].evidence)
        if prepared.publication is None:
            raise ValueError("publication_context_unverified")
        config_scopes = _recorded_config_scopes(journal, records)
        _pending(
            journal,
            prepared.publication,
            targets=_publication_targets(prepared),
            config_scopes=config_scopes,
        )
        previous = {
            item.logical_id: item
            for item in prepared.artifacts
            if item.previous is not None
        }
        directory_metadata = {
            item.logical_id: item for item in prepared.directory_metadata
        }
        if prepared.safety_sources:
            raise ValueError("rollback_safety_held_capture_required")
        if set(coverage) != set(previous) | set(directory_metadata):
            raise ValueError("rollback_coverage_mismatch")
        if any(item.rollback_projection_roots for item in previous.values()):
            raise ValueError("rollback_projection_held_capture_required")
        if any(item.rollback_requires_owner for item in previous.values()):
            raise ValueError("rollback_sqlite_owner_receipt_required")
        before = observe_artifact(path)
        with reader._regular(path) as source:
            if not source.read(20).startswith(b"age-encryption.org/"):
                raise ValueError("encrypted_rollback_required")
        archive = reader.acquire(path, work_root, ArchiveLimits(), password, cancel)
        document = reader.verify_sealed(archive, cancel)
        if (
            document.credential_policy != "rollback"
            or document.consistency != "coherent"
        ):
            raise ValueError("rollback_policy_required")
        if observe_artifact(path) != before:
            raise ValueError("rollback_ciphertext_changed")
        for key, item in previous.items():
            if not _matches(item.previous_metadata, item.target, metadata=True):
                raise ValueError("rollback_source_changed")
            size, digest = _archive_object(document, coverage[key], metadata=True)
            if (size, digest) != (
                item.previous_metadata.size,
                item.previous_metadata.sha256,
            ):
                raise ValueError("rollback_coverage_mismatch")
        producers = {item.logical_id: item for item in document.producer_inventory}
        directories = {item.logical_id: item for item in document.directories}
        for key, item in directory_metadata.items():
            original = item.previous
            if _directory_state(original.path) != original:
                raise ValueError("rollback_source_changed")
            archived = directories.get(coverage[key])
            producer = producers.get(coverage[key])
            if (
                archived is None
                or archived.synthetic
                or producer is None
                or producer.owner_id != item.owner_id
                or producer.status != "included_directory"
                or (archived.metadata.mode, archived.metadata.mtime_ns)
                != (original.mode, original.mtime_ns)
            ):
                raise ValueError("rollback_coverage_mismatch")
        journal._append(
            parent,
            "rollback_verified",
            {
                "ciphertext": before,
                "sealed_digest": archive.digest,
                "manifest_digest": hashlib.sha256(archive.manifest_bytes).hexdigest(),
                "coverage": dict(coverage),
            },
        )


def _in_place(item):
    """Whether this artifact's recorded original lies at its live path."""
    return item.previous is not None and _matches(
        item.previous_metadata or item.previous,
        item.target,
        metadata=item.previous_metadata is not None,
    )


def _refuse_stray_sqlite_logs(prepared, *, logical_id=None, retiring=False):
    """Never part an original from its own log, nor join it with another's.

    SQLite replays any valid ``-wal`` or hot ``-journal`` it finds beside a
    database, even one written for the other copy. An empty log and a ``-shm``
    hold nothing to replay, but a program that still has the database open can
    write to an empty log later; no check here can see that.

    Args:
        prepared: The prepared publication, with every artifact.
        logical_id: Check only this artifact; the default checks them all.
        retiring: Check originals about to leave their live path. The default
            checks originals that have yet to return to it.

    Raises:
        ValueError: A non-empty log that this restore did not record lies
            beside such a path.
    """
    artifacts = {item.target: item for item in prepared.artifacts}
    for item in prepared.artifacts:
        # A log inside a directory changes that directory, which is refused as such.
        if (
            logical_id not in {None, item.logical_id}
            or item.previous is None
            or item.previous.kind != "file"
        ):
            continue
        for suffix in ("-wal", "-journal"):
            log = item.target + suffix
            try:
                found = os.stat(log, follow_symlinks=False)
            except OSError as error:
                # SQLite cannot create a log with a name too long to look up.
                if error.errno in {errno.ENOENT, errno.ENAMETOOLONG}:
                    continue
                raise
            known = artifacts.get(log)
            # The restore may publish a file of this name itself; it moves on its own.
            # SQLite cannot use a folder as a log.
            if (
                not found.st_size
                or stat.S_ISDIR(found.st_mode)
                or known
                and (
                    _in_place(known)
                    or known.candidate is not None
                    and _matches(known.candidate, log)
                )
            ):
                continue
            # Beside an original that is in place, the log is that original's own.
            if _in_place(item) is retiring:
                raise ValueError(
                    "publication_sqlite_sidecar_present"
                    if retiring
                    else "rollback_sqlite_sidecar_present"
                )


def publish_candidate(
    candidate: Path,
    plan: RestorePlan,
    journal,
    rollback_archive: Path | None,
    *,
    session=None,
) -> None:
    """Publish only fully verified local context; incomplete evidence stays fenced."""
    with journal._locked(exclusive=True) as parent:
        records = journal._records(parent)
        if not records or records[0].event != "candidate_staged":
            raise ValueError("candidate_receipt_required")
        receipt = _CandidateReceipt.model_validate(records[0].evidence)
        record = next((row for row in records if row.event == "prepared"), None)
        if record is None:
            raise ValueError("publication_preparation_required")
        prepared = _Prepared.model_validate(record.evidence)
        context = prepared.publication
        if (
            context is None
            or receipt.plan_digest != _plan_digest(plan)
            or receipt.descriptor != context.descriptor
            or receipt.stage.path != str(candidate)
            or context.plan_digest != _plan_digest(plan)
            or context.archive_digest != plan.archive_digest
        ):
            raise ValueError("publication_context_unverified")
        config_scopes = _recorded_config_scopes(journal, records)
        _pending(journal, context, config_scopes=config_scopes)
        if any(
            not _safety_source_matches(row.source) for row in prepared.safety_sources
        ):
            raise ValueError("safety_source_changed")
        if prepared.incoming_credentials and not _matches(
            prepared.incoming_credentials.ciphertext,
            prepared.incoming_credentials.ciphertext.path,
        ):
            raise ValueError("retained_ciphertext_changed")
        if context.descriptor.path != str(candidate / "candidate.json") or not _matches(
            context.descriptor, str(candidate / "candidate.json")
        ):
            raise ValueError("candidate_receipt_changed")
        if prepared.mode == "replace":
            proof = next(
                (row for row in records if row.event == "rollback_verified"), None
            )
            if proof is None or rollback_archive is None:
                raise ValueError("rollback_required")
            verified = _Rollback.model_validate(proof.evidence)
            if verified.ciphertext.path != str(rollback_archive) or not _matches(
                verified.ciphertext, str(rollback_archive)
            ):
                raise ValueError("rollback_ciphertext_changed")
        elif rollback_archive is not None:
            raise ValueError("unexpected_rollback_archive")
        if prepared.credential_scopes:
            from .replacement import _verify_applied_credentials

            _verify_applied_credentials(
                candidate, journal, session=session, records=records
            )
        from tldw_chatbook.Model_Artifacts.local_server_pins import (
            require_idle_for_replacement,
        )

        require_idle_for_replacement(Path(item.target) for item in prepared.artifacts)
        if any(row.event == "publication_started" for row in records):
            _reconcile_moves(journal, parent, prepared, finish=True)
            records = journal._records(parent)
        started = any(row.event == "publication_started" for row in records)
        if not started:
            _check_directory_states(prepared, records)
            recheck_targets(plan)
            _descriptor(candidate, plan)
            for item in prepared.artifacts:
                if item.candidate and not _matches(item.candidate, item.candidate.path):
                    raise ValueError("publication_objects_changed")
                if item.previous_metadata and not _matches(
                    item.previous_metadata, item.target, metadata=True
                ):
                    raise ValueError("publication_objects_changed")
            # Only extant services have caches. Importing RAG here would try to
            # start a new participant while the native publication fence is held.
            import sys

            generation = sys.modules.get("tldw_chatbook.RAG_Search.generation")
            if generation is not None:
                generation._clear_caches()
            journal._append(parent, "publication_started", {})
        _pending(
            journal,
            context,
            targets=_publication_targets(prepared),
            durable=True,
            config_scopes=config_scopes,
        )
        journal._flush_records(parent)
        # A log written since the interruption belongs to an original still in place.
        _refuse_stray_sqlite_logs(prepared, retiring=True)
        for item in prepared.artifacts:
            _check_parents(item)
            state = _states(prepared, logical_id=item.logical_id)[item.logical_id]
            if state == "uncertain":
                raise ValueError("publication_objects_changed")
            if state == "staged" and item.previous is not None:
                _check_directory_states(prepared, journal._records(parent))
                intent = _begin_move(journal, parent, item, "retire", prepared=prepared)
                _retire(item)
                _complete_move(journal, parent, prepared, intent, moved=True)
                journal._append(
                    parent,
                    "artifact_retired",
                    {
                        "logical_id": item.logical_id,
                        "observed": observe_artifact(
                            Path(item.retained), metadata=True
                        ),
                        "directories": _directory_observations(prepared, item),
                    },
                )
                state = "retired"
            if item.candidate is not None and state in {"staged", "retired"}:
                _check_directory_states(prepared, journal._records(parent))
                if not _matches(item.candidate, item.candidate.path):
                    raise ValueError("candidate_content_changed")
                parents = {row.path: (row.device, row.inode) for row in item.parents}
                intent = _begin_move(journal, parent, item, "publish")
                publish_new(
                    Path(item.candidate.path),
                    Path(item.target),
                    parent_identities=(
                        parents[str(Path(item.candidate.path).parent)],
                        parents[str(Path(item.target).parent)],
                    ),
                )
                if not _matches(item.candidate, item.target):
                    raise ValueError("publication_objects_changed")
                _complete_move(journal, parent, prepared, intent, moved=True)
                journal._append(
                    parent,
                    "artifact_published",
                    {
                        "logical_id": item.logical_id,
                        "observed": observe_artifact(Path(item.target)),
                        "directories": _directory_observations(prepared, item),
                    },
                )


def _installed_file_digest(path, size):
    with reader._regular(path) as stream:
        before = os.fstat(stream.fileno())
        if (
            before.st_size != size
            or before.st_nlink != 1
            or before.st_uid != os.geteuid()
        ):
            raise ValueError("installed_content_changed")
        remaining = size
        digest = hashlib.sha256()
        while remaining:
            block = stream.read(min(remaining, 64 * 1024))
            if not block:
                raise ValueError("installed_content_changed")
            digest.update(block)
            remaining -= len(block)
        if stream.read(1) or reader._identity(before) != reader._identity(
            os.fstat(stream.fileno())
        ):
            raise ValueError("installed_content_changed")
        return digest.hexdigest()


def _installed_metadata(
    path, expected, metadata, *, previous=None, parent_identity=None
):
    """Apply supported metadata only through the checked object's native handle."""
    with pinned_directory(path.parent) as parent:
        parent_info = os.fstat(parent)
        if (
            parent_identity is not None
            and (parent_info.st_dev, parent_info.st_ino) != parent_identity
        ):
            raise ValueError("publication_parent_changed")
        fd = os.open(
            path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
        )
        try:
            before = os.fstat(fd)
            if previous is not None and (
                (stat.S_IMODE(before.st_mode), before.st_mtime_ns)
                not in _directory_transition_states(
                    previous, metadata["mode"], metadata["mtime_ns"]
                )
            ):
                raise ValueError("directory_metadata_changed")
            if (
                before.st_dev,
                before.st_ino,
            ) != expected or before.st_uid != os.geteuid():
                raise ValueError("installed_identity_changed")
            if not (stat.S_ISREG(before.st_mode) or stat.S_ISDIR(before.st_mode)):
                raise ValueError("installed_kind_changed")
            os.fchmod(fd, metadata["mode"])
            os.utime(fd, ns=(before.st_atime_ns, metadata["mtime_ns"]))
            if stat.S_ISDIR(before.st_mode):
                flush_directory(fd)
            else:
                flush_file(fd)
            named = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if (named.st_dev, named.st_ino) != expected:
                raise ValueError("installed_identity_changed")
            flush_directory(parent)
        finally:
            os.close(fd)


def _check_preserved_settings(plan, session, candidate, descriptor_record):
    """Recheck authenticated staging proof while ordinary startup stays fenced."""
    if plan.mode != "replace" or "settings" not in plan.effective_groups:
        return
    if session is None:
        raise ValueError("preserved_group_native_scope_required")
    from .preserved_groups import preserved_settings_fingerprint

    path = candidate / "candidate.json"
    if descriptor_record.path != str(path) or not _matches(descriptor_record, str(path)):
        raise ValueError("candidate_receipt_changed")
    with pinned_directory(candidate) as parent:
        descriptor = _read(parent, path.name, max_bytes=RECOVERY_RECORD_BYTES)
    expected = _preserved_settings_digest(descriptor)
    with session._discovery_reads():
        if preserved_settings_fingerprint(plan) != expected:
            raise ValueError("preserved_group_state_changed")
    if not _matches(descriptor_record, str(path)):
        raise ValueError("candidate_receipt_changed")


def _installed_history_preservation(
    plan,
    document,
    manifest_digest,
    work,
    session,
    candidates,
    source,
    prepared,
    receipt,
    descriptor,
    records,
):
    """Bind private config bytes while the installed native owner holds its EX.

    Current publication evidence stays here. Only exact configuration bytes reach
    the fixed mapper; they grant neither source admission nor publication proof.
    """
    from .later_rollback import _preserved_builtin_validation
    from .mobile_canonical_copy import _CanonicalCopy

    needed = False
    if type(source) is _CanonicalCopy and plan.target is not None:
        for item in plan.target.items:
            if (
                item.owner != "agents.history"
                or item.status != "included_directory"
                or item.logical_id not in plan.safety_scope
            ):
                continue
            for key, _path in plan.restore:
                if key in item.dependencies:
                    needed = True
                    break
            if needed:
                break
    if not needed:
        return _preserved_builtin_validation(
            plan, document, manifest_digest, work, session, Event()
        )

    from .bootstrap import MAX_RECORD
    from .control_records import UNBOUND_NAMESPACE
    from .mobile_builtin_preservation import _preservation_budget
    from .mobile_consolidation import _selector_observation
    from .mobile_preview_budget import path_cost
    from .storage_admission import MaintenanceSession, _CaptureFileDescriptors

    if type(session) is not MaintenanceSession:
        raise ValueError("maintenance_session_required")
    session._check()
    # This is the one existing private-preservation allowance/custodian, moved
    # outwards so added selector/copy representations are paid before reading.
    budget = _preservation_budget()
    budget.reserve(4096)
    budget.container(len(session._scopes) + 1)
    budget.reserve(512)
    custody = _CaptureFileDescriptors(None)
    session._scopes.append(custody)
    try:
        if (
            type(prepared) is not _Prepared
            or type(receipt) is not _CandidateReceipt
            or type(plan) is not RestorePlan
            or plan.mode != "replace"
            or plan.local_snapshot is None
            or prepared.publication is None
            or receipt.manifest_digest != manifest_digest
            or source.manifest_digest != manifest_digest
            or source.evidence_digest != plan.local_snapshot.rollback_digest
            or receipt.archive_digest != plan.archive_digest
            or prepared.publication.archive_digest != receipt.archive_digest
            or prepared.publication.plan_digest != receipt.plan_digest
            or prepared.publication.descriptor != receipt.descriptor
            or descriptor.get("archive_digest") != receipt.archive_digest
            or descriptor.get("target_fingerprint") != plan.target_fingerprint
            or session._control
            != Path(prepared.publication.bootstrap_root) / "admission"
            or UNBOUND_NAMESPACE not in session._names
            or any(
                name not in session._names for name in prepared.publication.namespaces
            )
        ):
            raise ValueError("mobile_installed_config_context_changed")
        budget.container(2 * len(records))
        staged = [row for row in records if row.event == "candidate_staged"]
        prepared_rows = [row for row in records if row.event == "prepared"]
        if (
            len(staged) != 1
            or len(prepared_rows) != 1
            or records[0].operation_id == plan.local_snapshot.operation_id
            or not any(row.event == "publication_started" for row in records)
            or any(
                row.event
                in {"rollback_started", "rolled_back", "prepublication_aborted"}
                for row in records
            )
        ):
            raise ValueError("mobile_installed_config_context_changed")
        budget.value(staged[0].evidence, text_copies=4)
        budget.value(prepared_rows[0].evidence, text_copies=4)
        if (
            receipt.model_dump() != staged[0].evidence
            or prepared.model_dump() != prepared_rows[0].evidence
        ):
            raise ValueError("mobile_installed_config_context_changed")
        budget.container(8 * len(plan.target.items) + 2 * len(plan.restore))
        current = {item.logical_id: item for item in plan.target.items}
        restored = dict(plan.restore)
        if len(current) != len(plan.target.items) or len(restored) != len(plan.restore):
            raise ValueError("mobile_installed_config_context_changed")
        required = set()
        for item in plan.target.items:
            if (
                item.owner != "agents.history"
                or item.status != "included_directory"
                or item.logical_id not in plan.safety_scope
            ):
                continue
            budget.reserve(4096 + 16 * len(item.logical_id))
            key = ":".join(item.logical_id.split(":")[:2]) + ":config"
            if key not in restored:
                continue
            if (
                item.metadata is None
                or item.metadata.root_id != item.logical_id
                or item.metadata.parent_id is not None
                or item.metadata.relative_path != ""
                or item.dependencies != (key,)
                or item.logical_id not in plan.safety_scope
                or not any(
                    k == item.logical_id and path == item.path
                    for k, path in plan.preserve
                )
            ):
                raise ValueError("mobile_installed_config_context_changed")
            required.add(key)
        if not required:
            raise ValueError("mobile_installed_config_context_changed")
        budget.reserve(4096 + path_cost(work, copies=4))
        with custody.pinned_directory(work) as work_fd:
            work_info = os.fstat(work_fd)
            work_identity = (
                work_info.st_dev,
                work_info.st_ino,
                work_info.st_mode,
                work_info.st_uid,
            )
            if work_info.st_uid != os.geteuid() or work_info.st_mode & 0o077:
                raise ValueError("mobile_installed_config_copy_changed")
        budget.container(6 * len(required))
        config_data, checks = [], []
        for key in sorted(required):
            session._check()
            config = current.get(key)
            budget.container(
                len(source.prepared.selector_review)
                + len(descriptor["artifacts"])
                + len(prepared.artifacts)
                + len(prepared.installed_paths)
                + len(records)
            )
            if (
                config is None
                or config.owner != "config"
                or config.status != "included"
                or config.path is None
                or restored[key] != config.path
                or str(config.path)
                not in (
                    source.prepared.source_selector,
                    source.prepared.target_selector,
                )
            ):
                raise ValueError("mobile_installed_config_context_changed")
            reviewed = [
                row
                for row in source.prepared.selector_review
                if row.selector == str(config.path)
            ]
            rows = [row for row in descriptor["artifacts"] if row["logical_id"] == key]
            artifacts = [row for row in prepared.artifacts if row.logical_id == key]
            installed = [
                row for row in prepared.installed_paths if row.path == str(config.path)
            ]
            published = [
                row
                for row in records
                if row.event == "artifact_published"
                and row.evidence["logical_id"] == key
            ]
            if any(
                len(group) != 1
                for group in (reviewed, rows, artifacts, installed, published)
            ):
                raise ValueError("mobile_installed_config_context_changed")
            review, row, artifact, identity = (
                reviewed[0],
                rows[0],
                artifacts[0],
                installed[0],
            )
            progress = published[0].evidence["observed"]
            if (
                not review.witnesses
                or review.fingerprint is None
                or row["destination"] != str(config.path)
                or row["kind"] != "file"
                or row["sha256"] != review.fingerprint
                or artifact.action != "publish"
                or artifact.target != str(config.path)
                or artifact.candidate is None
                or artifact.candidate.path != row["candidate"]
                or (identity.device, identity.inode)
                != (artifact.candidate.device, artifact.candidate.inode)
                or tuple(row["identity"][:2]) != (identity.device, identity.inode)
                or progress["path"] != str(config.path)
                or progress["kind"] != "file"
                or (progress["device"], progress["inode"])
                != (identity.device, identity.inode)
                or progress["sha256"] != artifact.candidate.sha256
                or progress["size"] != row["size"]
                or not 0 <= row["size"] <= MAX_RECORD
            ):
                raise ValueError("mobile_installed_config_context_changed")
            budget.reserve(4096 + path_cost(config.path, copies=8))
            budget.container(3 * len(review.witnesses) + len(records))
            old_witnesses = tuple(
                (w.path, w.device, w.inode, w.mode) for w in review.witnesses
            )
            before = _selector_observation(
                config.path, _budget=budget, _custody=custody
            )
            prior = [r for r in records if r.event == "installed_validated"]
            applied = row["applied_metadata"]["mode"]
            if (
                before[0] != review.fingerprint
                or before[1][:-1] != old_witnesses[:-1]
                or before[1][-1][:3]
                != (str(config.path), identity.device, identity.inode)
                or before[1][-1][3]
                not in (stat.S_IFREG | 0o600, stat.S_IFREG | applied)
                or len(prior) > 1
            ):
                raise ValueError("mobile_canonical_selector_review_required")
            prior_object = None
            if prior:
                budget.container(len(prior[0].evidence["artifacts"]))
                prior_objects = [
                    r
                    for r in prior[0].evidence["artifacts"]
                    if r["path"] == str(config.path)
                ]
                if (
                    len(prior_objects) != 1
                    or before[1][-1][3] != stat.S_IFREG | applied
                ):
                    raise ValueError("mobile_canonical_selector_review_required")
                budget.value(prior_objects[0], text_copies=4)
                prior_object = _Object.model_validate(prior_objects[0])
                if not _matches(
                    prior_object,
                    str(config.path),
                    metadata=True,
                    _read_budget=budget,
                    _custody=custody,
                ):
                    raise ValueError("mobile_canonical_selector_review_required")
            private = candidates.get(key)
            if not isinstance(private, Path):
                # Native publication refusal codes intentionally use ValueError.
                raise ValueError("mobile_installed_config_copy_changed")  # noqa: TRY004
            from .admission import _price_paths

            budget.reserve(4096 + path_cost(private, copies=8))
            _price_paths((work, private), budget)
            if work not in private.parents or private == config.path:
                raise ValueError("mobile_installed_config_copy_changed")
            raw, private_identity = _installed_config_bytes(
                private, row, budget, custody
            )
            if (
                _selector_observation(config.path, _budget=budget, _custody=custody)
                != before
            ):
                raise ValueError("mobile_canonical_selector_review_required")
            config_data.append((key, raw))
            checks.append(
                (config.path, before, private, row, private_identity, prior_object)
            )
        budget.container(len(config_data))
        result = _preserved_builtin_validation(
            plan,
            document,
            manifest_digest,
            work,
            session,
            Event(),
            _config_data=tuple(config_data),
            _read_budget=budget,
            _custody=custody,
        )
        for path, before, private, row, private_identity, prior_object in checks:
            session._check()
            if _selector_observation(path, _budget=budget, _custody=custody) != before:
                raise ValueError("mobile_canonical_selector_review_required")
            _, after_private = _installed_config_bytes(private, row, budget, custody)
            if after_private != private_identity:
                raise ValueError("mobile_installed_config_copy_changed")
            if _selector_observation(path, _budget=budget, _custody=custody) != before:
                raise ValueError("mobile_canonical_selector_review_required")
            if prior_object is not None and not _matches(
                prior_object,
                str(path),
                metadata=True,
                _read_budget=budget,
                _custody=custody,
            ):
                raise ValueError("mobile_canonical_selector_review_required")
        with custody.pinned_directory(work) as work_fd:
            info = os.fstat(work_fd)
            if (info.st_dev, info.st_ino, info.st_mode, info.st_uid) != work_identity:
                raise ValueError("mobile_installed_config_copy_changed")
        return result
    finally:
        custody.retire()
        session._scopes.remove(custody)


def _installed_config_bytes(path, row, budget, custody):
    """Read only the native installed owner's exact disposable config copy."""
    with reader._regular(path, _custody=custody) as stream:
        before = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.geteuid()
            or before.st_nlink != 1
            or stat.S_IMODE(before.st_mode) != 0o600
            or before.st_size != row["size"]
        ):
            raise ValueError("mobile_installed_config_copy_changed")
        budget.reserve(1024 + before.st_size + 1)
        raw = stream.read(before.st_size + 1)
        identity = (
            reader._identity(before),
            before.st_mode,
            before.st_uid,
            before.st_nlink,
        )
        for info in (os.fstat(stream.fileno()), os.stat(path, follow_symlinks=False)):
            if (
                reader._identity(info),
                info.st_mode,
                info.st_uid,
                info.st_nlink,
            ) != identity:
                raise ValueError("mobile_installed_config_copy_changed")
        if (
            len(raw) != before.st_size
            or hashlib.sha256(raw).hexdigest() != row["sha256"]
        ):
            raise ValueError("mobile_installed_config_copy_changed")
        return raw, identity


def _validate_installed(journal, candidate, plan, *, session=None):
    """Recheck published objects, validate disposable copies, then persist proof."""
    import shutil
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace

    from .owner_registry import install_adapters
    from .staging import _items

    with journal._locked(exclusive=True) as parent:
        records = journal._records(parent)
        committed = (
            records[-1] if records and records[-1].event == "committed" else None
        )
        receipt_row = next(
            (row for row in records if row.event == "candidate_staged"), None
        )
        prepared_row = next((row for row in records if row.event == "prepared"), None)
        if (
            receipt_row is None
            or prepared_row is None
            or not any(row.event == "publication_started" for row in records)
        ):
            raise ValueError("publication_incomplete")
        receipt = _CandidateReceipt.model_validate(receipt_row.evidence)
        prepared = _Prepared.model_validate(prepared_row.evidence)
        context = prepared.publication
        if (
            context is None
            or receipt.plan_digest != _plan_digest(plan)
            or context.plan_digest != receipt.plan_digest
            or receipt.stage.path != str(candidate)
            or context.descriptor != receipt.descriptor
        ):
            raise ValueError("publication_context_unverified")
        if not _matches(receipt.descriptor, str(candidate / "candidate.json")):
            raise ValueError("candidate_receipt_changed")
        with pinned_directory(candidate) as fd:
            descriptor = _read(fd, "candidate.json", max_bytes=RECOVERY_RECORD_BYTES)
        with reader._regular(journal.root / "verified-manifest.json") as stream:
            info = os.fstat(stream.fileno())
            if (
                info.st_uid != os.geteuid()
                or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) != 0o600
            ):
                raise ValueError("verified_manifest_changed")
            manifest = stream.read(ArchiveLimits().manifest_bytes + 1)
            if reader._identity(info) != reader._identity(os.fstat(stream.fileno())):
                raise ValueError("verified_manifest_changed")
        if (
            len(manifest) > ArchiveLimits().manifest_bytes
            or hashlib.sha256(manifest).hexdigest() != receipt.manifest_digest
        ):
            raise ValueError("verified_manifest_changed")
        doc = reader._manifest(manifest, ArchiveLimits(), True)
        config_scopes = _recorded_config_scopes(journal, records, plan=plan)
        raw_configs = {}
        snapshot_source = None
        if plan.local_snapshot is not None:
            from .later_rollback import verify_snapshot_source

            _, snapshot_source = verify_snapshot_source(plan)
            if snapshot_source.manifest_digest != receipt.manifest_digest:
                raise ValueError("local_snapshot_source_changed")
            raw_configs = {
                row.logical_id: row
                for row in doc.files
                if row.owner_id == "config" and row.logical_id in dict(plan.restore)
            }
        rows = [*descriptor["artifacts"], *descriptor.get("containers", [])]
        expected = {
            item.path: (item.device, item.inode) for item in prepared.installed_paths
        }
        if set(expected) != {row["destination"] for row in rows}:
            raise ValueError("installed_identity_required")

        owners = {owner.owner_id: owner for owner in install_adapters()}
        items = _items(doc, plan)
        sqlite_paths = []
        for key, item in items.items():
            owner = owners[item.owner]
            role_check = getattr(owner, "restore_role", None)
            policy = owner.schema_policy()
            role = (
                role_check(item)
                if callable(role_check)
                else "sqlite"
                if policy is not None and policy.schema_sql
                else "file"
            )
            if item.metadata.kind == "file" and role == "sqlite":
                sqlite_paths.append(dict(plan.restore)[key])

        def verify():
            recheck_retained_configs(plan)
            _check_directory_states(prepared, journal._records(parent))
            for path in sqlite_paths:
                if any(
                    os.path.lexists(str(path) + suffix)
                    for suffix in ("-wal", "-shm", "-journal")
                ):
                    raise ValueError("installed_sqlite_sidecar_present")
            _pending(
                journal,
                context,
                targets=_publication_targets(prepared),
                committed=committed,
                config_scopes=config_scopes,
            )
            states = _states(prepared)
            for item in prepared.artifacts:
                _check_parents(item)
                required = "retired" if item.action == "retire" else "published"
                if states[item.logical_id] != required:
                    raise ValueError("installed_objects_changed")
            for row in rows:
                path = Path(row["destination"])
                info = os.stat(path, follow_symlinks=False)
                if (info.st_dev, info.st_ino) != expected[str(path)]:
                    raise ValueError("installed_identity_changed")
                if row["kind"] == "file" and (
                    info.st_size != row["size"]
                    or _installed_file_digest(path, row["size"]) != row["sha256"]
                ):
                    raise ValueError("installed_content_changed")

        verify()
        metadata_paths = {item.previous.path for item in prepared.directory_metadata}
        if any(
            row["kind"] == "directory"
            and expected[row["destination"]] != tuple(row["identity"][:2])
            and row["destination"] not in metadata_paths
            for row in rows
        ):
            raise ValueError("installed_directory_rollback_required")
        if metadata_paths:
            if plan.mode == "isolated" and plan.target is None:
                from .restore_plan import _tokenizer_root_owner

                selected_roots = dict(plan.destinations)
                restored = dict(plan.restore)
                applied = {key: value for key, _, value in plan.metadata}
                for item in prepared.directory_metadata:
                    path = Path(item.previous.path)
                    if (
                        selected_roots.get(item.logical_id) != path
                        or restored.get(item.logical_id) != path
                        or _tokenizer_root_owner(doc, item.logical_id, path, owners)
                        != item.owner_id
                        or item.previous.mode & 0o077
                        or expected.get(str(path))
                        != (item.previous.device, item.previous.inode)
                        or applied.get(item.logical_id) != item.applied
                    ):
                        raise ValueError("installed_directory_rollback_required")
            else:
                rollback = next(
                    (row for row in records if row.event == "rollback_verified"), None
                )
                if rollback is None or not {
                    item.logical_id for item in prepared.directory_metadata
                } <= set(rollback.evidence["coverage"]):
                    raise ValueError("installed_directory_rollback_required")
            _check_directory_states(prepared, records)
        prior_validation = next(
            (row for row in reversed(records) if row.event == "installed_validated"),
            None,
        )
        if prior_validation is not None:
            from .journal import _Object

            for evidence in prior_validation.evidence["artifacts"]:
                if not _matches(
                    _Object.model_validate(evidence), evidence["path"], metadata=True
                ):
                    raise ValueError("installed_metadata_changed")
        _pending(
            journal,
            context,
            targets=_publication_targets(prepared),
            durable=True,
            committed=committed,
            config_scopes=config_scopes,
        )
        journal._flush_records(parent)
        # The existing SQLite seam accepts disposable candidates, never live WAL
        # readers. Copy exact installed bytes, then check installed evidence again.
        work = Path(tempfile.mkdtemp(prefix="installed-check-", dir=candidate))
        try:
            candidates = {}
            physical_candidates = {}
            restored = dict(plan.restore)
            topology = {}
            directories = {row.logical_id for row in doc.directories}
            for record in (*doc.directories, *doc.files):
                kind = "directory" if record.logical_id in directories else "file"
                topology[record.logical_id] = (
                    record.root_id,
                    record.parent_id,
                    record.relative_path,
                    kind,
                )
                if record.logical_id not in restored:
                    continue
                source = restored[record.logical_id]
                physical_key = (str(source), expected[str(source)])
                if physical_key in physical_candidates:
                    candidates[record.logical_id] = physical_candidates[physical_key]
                    continue
                # Logical root IDs contain colons; use the same portable physical
                # key as staging while retaining IDs in the validation topology.
                destination = (
                    work
                    / hashlib.sha256(record.root_id.encode()).hexdigest()
                    / record.relative_path
                )
                destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                if kind == "directory":
                    destination.mkdir(mode=0o700, exist_ok=True)
                else:
                    row = next(
                        row for row in rows if row["logical_id"] == record.logical_id
                    )
                    remaining = row["size"]
                    digest = hashlib.sha256()
                    with (
                        reader._regular(source) as stream,
                        destination.open("xb") as output,
                    ):
                        while remaining:
                            block = stream.read(min(remaining, 64 * 1024))
                            if not block:
                                raise ValueError("installed_content_changed")
                            output.write(block)
                            digest.update(block)
                            remaining -= len(block)
                        if stream.read(1) or digest.hexdigest() != row["sha256"]:
                            raise ValueError("installed_content_changed")
                    destination.chmod(0o600)
                candidates[record.logical_id] = destination
                physical_candidates[physical_key] = destination
            if plan.local_snapshot is not None:
                retained_items, retained_candidates = _installed_history_preservation(
                    plan,
                    doc,
                    receipt.manifest_digest,
                    work,
                    session,
                    candidates,
                    snapshot_source,
                    prepared,
                    receipt,
                    descriptor,
                    records,
                )
                items.update(retained_items)
                candidates.update(retained_candidates)
            from .staging import _retained_config_validation

            retained_items, retained_candidates = _retained_config_validation(
                plan,
                doc,
                work,
                session,
                Event(),
                installed=True,
            )
            items.update(retained_items)
            candidates.update(retained_candidates)
            topology.update(
                {
                    key: (
                        item.metadata.root_id,
                        item.metadata.parent_id,
                        item.metadata.relative_path,
                        "file",
                    )
                    for key, item in retained_items.items()
                }
            )
            verify()
            synthetic = {row.logical_id for row in doc.directories if row.synthetic}
            # A fresh worker owns only private read probes. Executor shutdown
            # waits even if result() is interrupted, keeping native maintenance
            # and these private files alive until every callback has retired.
            private_items = {
                key: replace(item, path=candidates[key]) for key, item in items.items()
            }
            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(
                    _validate_installed_copies,
                    private_items,
                    candidates,
                    topology,
                    synthetic,
                    owners,
                    raw_configs,
                    plan,
                    receipt.manifest_digest,
                ).result()
            if plan.mode != "isolated":
                verify()
            _check_preserved_settings(plan, session, candidate, receipt.descriptor)
            verify()
            for row in sorted(
                rows,
                key=lambda row: (
                    row["kind"] == "directory",
                    -len(Path(row["destination"]).parts),
                ),
            ):
                directory = next(
                    (
                        item
                        for item in prepared.directory_metadata
                        if item.previous.path == row["destination"]
                    ),
                    None,
                )
                if directory is not None:
                    _apply_directory_metadata(journal, parent, prepared, directory)
                else:
                    _installed_metadata(
                        Path(row["destination"]),
                        expected[row["destination"]],
                        row["applied_metadata"],
                    )
            verify()
            for row in rows:
                info = os.stat(Path(row["destination"]), follow_symlinks=False)
                applied = row["applied_metadata"]
                if (
                    stat.S_IMODE(info.st_mode) != applied["mode"]
                    or info.st_mtime_ns != applied["mtime_ns"]
                ):
                    raise ValueError("installed_metadata_changed")
            evidence = [
                observe_artifact(Path(path), metadata=True) for path in sorted(expected)
            ]
            proof = {
                "plan_digest": receipt.plan_digest,
                "descriptor_digest": receipt.descriptor.sha256,
                "manifest_digest": receipt.manifest_digest,
                "artifacts": evidence,
            }
            if prior_validation is None:
                journal._append(parent, "installed_validated", proof)
            elif prior_validation.evidence != proof:
                raise ValueError("installed_evidence_changed")
            return proof
        finally:
            shutil.rmtree(work)


def _apply_directory_metadata(journal, parent, prepared, item):
    records = journal._records(parent)
    _check_directory_states(prepared, records)
    if any(
        row.event == "directory_metadata_applied"
        and row.evidence["logical_id"] == item.logical_id
        for row in records
    ):
        return
    if not any(
        row.event == "directory_metadata_started"
        and row.evidence["logical_id"] == item.logical_id
        for row in records
    ):
        journal._append(
            parent,
            "directory_metadata_started",
            {
                "logical_id": item.logical_id,
                "before": _directory_state(item.previous.path).model_dump(),
                "applied": item.applied.model_dump(),
            },
        )
    journal._flush_records(parent)
    intent = next(
        row
        for row in journal._records(parent)
        if row.event == "directory_metadata_started"
        and row.evidence["logical_id"] == item.logical_id
    )
    _installed_metadata(
        Path(item.previous.path),
        (item.previous.device, item.previous.inode),
        item.applied.model_dump(),
        previous=_DirectoryState.model_validate(intent.evidence["before"]),
        parent_identity=(item.parent.device, item.parent.inode),
    )
    state = _directory_state(item.previous.path)
    if (state.mode, state.mtime_ns) != (item.applied.mode, item.applied.mtime_ns):
        raise ValueError("directory_metadata_changed")
    journal._append(
        parent,
        "directory_metadata_applied",
        {"logical_id": item.logical_id, "observed": state.model_dump()},
    )


def _validate_installed_copies(
    items,
    candidates,
    topology,
    synthetic,
    owners,
    raw_configs=None,
    plan=None,
    manifest_digest=None,
):
    """Validate operation-private copies without receiving live native authority."""
    from types import MappingProxyType

    from .sqlite_validation import validate_candidate
    from .storage_admission import _preview_reads

    with _preview_reads():
        for key, item in items.items():
            owner = owners[item.owner]
            if item.metadata.kind == "file":
                role_check = getattr(owner, "restore_role", None)
                policy = owner.schema_policy()
                role = (
                    role_check(item)
                    if callable(role_check)
                    else "sqlite"
                    if policy is not None and policy.schema_sql
                    else "file"
                )
                if role == "sqlite":
                    issues = validate_candidate(
                        owner, candidates[key], Event(), migrate=False
                    )
                elif item.owner == "config" and key in (raw_configs or {}):
                    from .later_rollback import validate_snapshot_config

                    issues = validate_snapshot_config(raw_configs[key], candidates[key])
                else:
                    validator = getattr(owner, "validate_restore", None)
                    issues = (
                        validator(item, candidates[key])
                        if callable(validator)
                        else owner.validate(candidates[key])
                    )
                if issues:
                    raise ValueError(issues[0])
            if key in synthetic:
                continue
            from .later_rollback import validate_snapshot_builtin_restore

            if validate_snapshot_builtin_restore(
                plan, manifest_digest, item, candidates, topology
            ):
                continue
            validator = getattr(owner, "validate_restore_dependencies", None)
            legacy = getattr(owner, "validate_dependencies", None)
            from .rag_inventory import _Definitions

            if type(owner) is _Definitions:
                issues = validator(
                    item,
                    candidates[key],
                    MappingProxyType(candidates),
                    topology=MappingProxyType(topology),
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
            elif callable(validator):
                issues = validator(
                    item,
                    candidates[key],
                    MappingProxyType(candidates),
                    topology=MappingProxyType(topology),
                )
            elif callable(legacy):
                issues = legacy(item, candidates[key], MappingProxyType(candidates))
            else:
                issues = ()
            if issues:
                raise ValueError(issues[0])


def _move_child(parent, path):
    """Observe an immediate sibling without reading its payload or following links."""
    from .journal import _MoveChild

    info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
    return _MoveChild(
        path=str(path),
        device=info.st_dev,
        inode=info.st_ino,
        mode=info.st_mode,
        owner=info.st_uid,
        size=info.st_size,
        links=info.st_nlink,
        mtime_ns=info.st_mtime_ns,
        ctime_ns=info.st_ctime_ns,
    )


def _move_topology(source, destination):
    """Pin both parents and record unaffected immediate entries, without capture."""
    from .journal import MAX_EVENTS

    parents = []
    for path in sorted({source.parent, destination.parent}):
        excluded = {p.name for p in (source, destination) if p.parent == path}
        state = _directory_state(path)
        with pinned_directory(path) as fd:
            names = sorted(os.listdir(fd))
            if len(names) > MAX_EVENTS:
                raise ValueError("move_topology_limit")
            children = {
                name: _move_child(fd, path / name).model_dump()
                for name in names
                if name not in excluded
            }
            if _directory_state(path) != state or names != sorted(os.listdir(fd)):
                raise ValueError("move_parent_changed")
            if any(
                _move_child(fd, path / name).model_dump() != value
                for name, value in children.items()
            ):
                raise ValueError("move_parent_changed")
        parents.append({"state": state.model_dump(), "children": children})
    return parents


def _move_position(intent):
    """Only the exact before/after name transition can reconcile an interrupted move."""
    from .journal import _absent

    source, target = Path(intent.source.path), Path(intent.destination)
    before = _matches(intent.source, str(source)) and _absent(str(target))
    after = _absent(str(source)) and _matches(intent.source, str(target))
    if before == after:
        raise ValueError("move_state_uncertain")
    for entry in intent.parents:
        path = Path(entry.state.path)
        current = _directory_state(path)
        if (current.device, current.inode, current.mode) != (
            entry.state.device,
            entry.state.inode,
            entry.state.mode,
        ):
            raise ValueError("move_parent_changed")
        if before and current != entry.state:
            raise ValueError("move_parent_changed")
        excluded = {p.name for p in (source, target) if p.parent == path}
        with pinned_directory(path) as fd:
            names = set(os.listdir(fd))
            if names - excluded != set(entry.children):
                raise ValueError("move_topology_changed")
            for name, child in entry.children.items():
                if _move_child(fd, path / name) != child:
                    raise ValueError("move_topology_changed")
    return "after" if after else "before"


def _complete_move(journal, parent, prepared, intent, *, moved):
    from .journal import _evidence_digest

    if _move_position(intent) != ("after" if moved else "before"):
        raise ValueError("move_state_uncertain")
    directories = [
        _directory_state(item.previous.path).model_dump()
        for item in prepared.directory_metadata
    ]
    journal._append(
        parent,
        "move_observed",
        {
            "intent_digest": _evidence_digest(intent.model_dump()),
            "moved": moved,
            "directories": directories,
        },
    )
    journal._flush_records(parent)


def _begin_move(journal, parent, item, step, *, prepared=None):
    """Record one move; ``prepared`` also checks the logs beside an original."""
    from .journal import _MoveIntent

    if step == "retire":
        source, destination = Path(item.target), Path(item.retained)
    elif step == "publish":
        source, destination = Path(item.candidate.path), Path(item.target)
    elif step == "unpublish":
        source, destination = Path(item.target), Path(item.candidate.path)
    else:
        source, destination = Path(item.retained), Path(item.target)
    proof = {
        "logical_id": item.logical_id,
        "step": step,
        "source": observe_artifact(source),
        "destination": str(destination),
        "parents": _move_topology(source, destination),
    }
    intent = _MoveIntent.model_validate(proof)
    if _move_position(intent) != "before":
        raise ValueError("move_state_uncertain")
    if prepared is not None:
        # Last look: once the intent is recorded, any new neighbour refuses the
        # move for good, while a refusal here can be retried.
        _refuse_stray_sqlite_logs(
            prepared, logical_id=item.logical_id, retiring=step == "retire"
        )
    journal._append(parent, "move_intended", proof)
    journal._flush_records(parent)
    return intent


def _reverse_native_move(intent):
    """Preserve checked original bytes and metadata through native no-replace."""
    source, destination = Path(intent.source.path), Path(intent.destination)
    if _move_position(intent) != "before":
        raise ValueError("move_state_uncertain")
    with (
        pinned_directory(source.parent) as left,
        pinned_directory(destination.parent) as right,
    ):
        parents = {
            entry.state.path: (entry.state.device, entry.state.inode)
            for entry in intent.parents
        }
        for path, fd in ((source.parent, left), (destination.parent, right)):
            info = os.fstat(fd)
            if (info.st_dev, info.st_ino) != parents[str(path)]:
                raise ValueError("move_parent_changed")
        info = os.fstat(left)
        if info.st_dev != os.fstat(right).st_dev:
            raise ValueError("cross_volume_retirement_unqualified")
        for operation in (
            "publish_new",
            "publish_directory"
            if intent.source.kind == "directory"
            else "publish_file",
        ):
            allowed, reason = _qualified_identity(operation, native_identity(right))
            if not allowed:
                raise ValueError(reason)
        fd = os.open(
            source.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=left
        )
        try:
            _flush_original(fd, info.st_dev)
            if _move_position(intent) != "before" or os.stat(
                source.name, dir_fd=left, follow_symlinks=False
            ) != os.fstat(fd):
                raise ValueError("move_state_uncertain")
            _rename_new(left, source.name, right, destination.name)
            flush_directory(right)
            flush_directory(left)
        finally:
            os.close(fd)
    if _move_position(intent) != "after":
        raise ValueError("move_state_uncertain")


def _reconcile_moves(journal, parent, prepared, *, finish):
    """Reconcile actual intent boundaries, never infer a missing move from labels."""
    from .journal import _MoveIntent

    records = journal._records(parent)
    if records[-1].event == "move_intended":
        intent = _MoveIntent.model_validate(records[-1].evidence)
        position = _move_position(intent)
        if position == "before" and finish:
            _reverse_native_move(intent)
            position = "after"
        _complete_move(journal, parent, prepared, intent, moved=position == "after")
    records = journal._records(parent)
    if any(row.event == "rollback_started" for row in records):
        return
    for index, record in enumerate(records):
        if record.event != "move_observed" or not record.evidence["moved"]:
            continue
        intent = _MoveIntent.model_validate(records[index - 1].evidence)
        event = {"retire": "artifact_retired", "publish": "artifact_published"}.get(
            intent.step
        )
        if event is None or any(
            row.event == event and row.evidence["logical_id"] == intent.logical_id
            for row in records
        ):
            continue
        item = next(
            item for item in prepared.artifacts if item.logical_id == intent.logical_id
        )
        journal._append(
            parent,
            event,
            {
                "logical_id": item.logical_id,
                "observed": observe_artifact(
                    Path(intent.destination), metadata=event == "artifact_retired"
                ),
                "directories": [
                    row
                    for row in record.evidence["directories"]
                    if row["path"] == str(Path(item.target).parent)
                ],
            },
        )
        journal._flush_records(parent)
