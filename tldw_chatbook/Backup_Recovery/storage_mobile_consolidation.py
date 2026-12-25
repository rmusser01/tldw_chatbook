"""Journaled mobile consolidation under the existing maintenance session."""

from pathlib import Path

from tldw_chatbook.Utils.platform_files import os

from . import bootstrap, control_records
from . import storage_admission as storage
from .control_records import UNBOUND_NAMESPACE
from .profile_paths import lexical_path


def _mobile_publish_creation(session, journal):
    """Finish only an empty native creation whose inode was durably witnessed."""
    from .journal import _mobile_state
    from .native_files import publish_new

    session._check()
    with journal._locked(exclusive=True) as parent:
        records = journal._records(parent)
        prepared, witnesses = _mobile_state(records)
        control_records._mobile_pending(session, journal, prepared)
        if records[-1].event != "mobile_path_staged":
            raise bootstrap.RecoveryRequired("mobile_transition_unsettled")
        evidence = records[-1].evidence
        target, temporary = (
            Path(evidence["target"]),
            Path(evidence["temporary"]["path"]),
        )
        expected = {**evidence["temporary"], "path": str(target)}
        if (
            any(
                storage._mobile_witness(Path(path)) != row
                for path, row in witnesses.items()
                if path != str(target)
            )
            or storage._mobile_witness(target.parent) != evidence["parent"]
        ):
            raise bootstrap.RecoveryRequired("mobile_object_changed")
        current, staged = (
            storage._mobile_witness(target),
            storage._mobile_witness(temporary),
        )
        if current["inode"] is None and staged == evidence["temporary"]:
            if temporary.is_dir():
                if any(temporary.iterdir()):
                    raise bootstrap.RecoveryRequired("mobile_creation_changed")
            elif temporary.stat().st_size:
                raise bootstrap.RecoveryRequired("mobile_creation_changed")
            journal._flush_records(parent)
            identity = (evidence["parent"]["device"], evidence["parent"]["inode"])
            publish_new(temporary, target, parent_identities=(identity, identity))
        elif current != expected or staged["inode"] is not None:
            raise bootstrap.RecoveryRequired("mobile_creation_ambiguous")
        if (
            storage._mobile_witness(target) != expected
            or storage._mobile_witness(temporary)["inode"] is not None
        ):
            raise bootstrap.RecoveryRequired("mobile_creation_ambiguous")
        # No constructor is allowed before this observation, so the witnessed
        # object must still be the native empty file/directory.
        if target.is_dir():
            if any(target.iterdir()):
                raise bootstrap.RecoveryRequired("mobile_creation_changed")
        elif target.stat().st_size:
            raise bootstrap.RecoveryRequired("mobile_creation_changed")
        journal._append(parent, "mobile_path_observed", {"after": expected})


def _mobile_create_path(session, journal, path, kind, witnesses):
    """Publish an empty fixed native target; unknown temporaries remain evidence."""
    import hashlib
    from uuid import uuid4

    from .native_files import flush_directory
    from .native_platform import flush_file

    session._check()
    temporary = path.with_name(
        ".mobile-create-"
        + hashlib.sha256(journal.operation_id.encode()).hexdigest()
        + "-"
        + uuid4().hex
    )
    custody = storage._CaptureFileDescriptors(None)
    session._scopes.append(custody)
    try:
        with journal._locked(exclusive=True) as journal_fd:
            journal._append(
                journal_fd,
                "mobile_path_intended",
                {
                    "before": witnesses[str(path)],
                    "kind": kind,
                    "temporary": str(temporary),
                },
            )
            with custody.pinned_directory(path.parent) as parent:
                if any(
                    storage._mobile_witness(Path(name)) != row
                    for name, row in witnesses.items()
                ):
                    raise bootstrap.RecoveryRequired("mobile_object_changed")
                info = os.fstat(parent)
                expected_parent = witnesses[str(path.parent)]
                if (info.st_dev, info.st_ino, info.st_mode) != (
                    expected_parent["device"],
                    expected_parent["inode"],
                    expected_parent["mode"],
                ):
                    raise bootstrap.RecoveryRequired("mobile_object_changed")
                if kind == "directory":
                    os.mkdir(temporary.name, mode=0o700, dir_fd=parent)
                    created = os.stat(
                        temporary.name, dir_fd=parent, follow_symlinks=False
                    )
                else:
                    fd = os.open(
                        temporary.name,
                        os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=parent,
                    )
                    custody.fds.append(fd)
                    created = os.fstat(fd)
                    flush_file(fd)
                    custody.close_descriptor(fd)
                    custody.fds.remove(fd)
                flush_directory(parent)
                observed = storage._mobile_witness(temporary)
                if (observed["device"], observed["inode"], observed["mode"]) != (
                    created.st_dev,
                    created.st_ino,
                    created.st_mode,
                ):
                    raise bootstrap.RecoveryRequired("mobile_object_changed")
                journal._append(
                    journal_fd,
                    "mobile_path_staged",
                    {
                        "target": str(path),
                        "temporary": observed,
                        "parent": expected_parent,
                    },
                )
    finally:
        custody.retire()
    _mobile_publish_creation(session, journal)


def _prepare_mobile_consolidation(
    self,
    journal,
    *,
    source_config,
    target_config,
    selections,
    approved_scope,
    source_fingerprint,
    destination_witnesses,
    destination_sidecars,
    reviewed_preview,
):
    """Bind reviewed selectors under native gates, then persist the startup fence.

    This initial preparation grants no owner access. Reopening the same journal
    uses its typed witnesses and the same checked selectors; batch recovery is
    the importer owner's responsibility.
    """
    from dataclasses import replace

    from .inventory import read_profile_config
    from .journal import Journal, _mobile_state, _MobilePrepared
    from .mobile_consolidation import (
        CanonicalConsoleStores,
        MobileConsolidationPreview,
        _credential_review_evidence,
        _preview,
        _preview_selected_mobile,
        _selector_evidence,
    )
    from .profile_paths import canonical_console_paths, legacy_mobile_dir

    self._check()
    if type(journal) is not Journal:
        raise TypeError("mobile_native_journal_required")
    selectors = tuple(lexical_path(path) for path in (source_config, target_config))
    if (
        type(reviewed_preview) is not MobileConsolidationPreview
        or not reviewed_preview.selector_provenance
        or (reviewed_preview.source_selector, reviewed_preview.target_selector)
        != selectors
    ):
        raise ValueError("mobile_selector_review_required")
    reviewed_selectors = _selector_evidence(reviewed_preview)
    credential_review = _credential_review_evidence(reviewed_preview)
    root = self._control.parent
    if (
        root != bootstrap.default_bootstrap_root()
        or UNBOUND_NAMESPACE not in self._names
    ):
        raise bootstrap.RecoveryRequired("mobile_session_scope_changed")
    pending, profiles = bootstrap._records(root)
    registry = bootstrap._registry(root)
    bindings = [bootstrap._binding(path, profiles, registry) for path in selectors]
    if any(
        row is None or not set(row["namespaces"]) <= set(self._names)
        for row in bindings
    ):
        raise bootstrap.RecoveryRequired(
            "mobile_close_old_instance_enrollment_required"
        )
    with journal._locked(exclusive=False) as parent:
        records = journal._records(parent)
    if records:
        if records[0].event != "mobile_prepared":
            raise ValueError("mobile_journal_operation_changed")
        prepared, witnesses = _mobile_state(records)
        if pending or len(records) != 1:
            control_records._mobile_pending(self, journal, prepared)
        if selectors != (
            Path(prepared.source_selector),
            Path(prepared.target_selector),
        ):
            raise ValueError("mobile_selector_changed")
    else:
        if pending:
            raise bootstrap.RecoveryRequired("recovery_pending")
        self._discover_capture_inventory(
            tuple(dict.fromkeys(selectors)),
            selections,
            approved_scope,
            private_sqlite=True,
        )
    coordinator = (
        storage._mobile_coordinator_budget(self)
        if storage._mobile_admission(self)[4] is not None
        else None
    )
    with self._discovery_reads(private_sqlite=True, _read_budget=coordinator):
        current_review = _preview_selected_mobile(
            *selectors, review_destination=not records, _read_budget=coordinator
        )
    authoritative_review = replace(
        current_review,
        credential_acknowledgements=reviewed_preview.credential_acknowledgements,
    )
    if records:
        # Only journal-governed destination observations may have changed.
        # Their original/current witnesses are independently checked below.
        # Collision hints are advisory; source identity/mapping/count evidence
        # and every field that drives this lifecycle remain native-derived.
        authoritative_review = replace(
            authoritative_review,
            destination_witnesses=reviewed_preview.destination_witnesses,
            destination_sidecars=reviewed_preview.destination_sidecars,
            selector_provenance=reviewed_preview.selector_provenance,
            identity_conflicts=reviewed_preview.identity_conflicts,
        )
    current_selectors = _selector_evidence(current_review)
    if records:
        if [
            row.model_dump() for row in prepared.credential_review
        ] != credential_review:
            raise ValueError("mobile_credential_review_changed")
        if [row.model_dump() for row in prepared.selector_review] != reviewed_selectors:
            raise ValueError("mobile_selector_review_changed")
        # Native owner transitions govern this destination; other candidates
        # retain their original strict physical review.
        for current, original in zip(
            current_selectors, reviewed_selectors, strict=False
        ):
            if current["destination_identity"] == current_review.destination.identity:
                current["targets"] = original["targets"]
    if current_selectors != reviewed_selectors:
        raise ValueError("mobile_selector_review_changed")
    if (
        reviewed_preview != authoritative_review
        or reviewed_preview.destination_witnesses != destination_witnesses
        or reviewed_preview.destination_sidecars != destination_sidecars
    ):
        raise ValueError("mobile_preview_authority_changed")
    with self._discovery_reads(private_sqlite=True, _read_budget=coordinator):
        source = read_profile_config(selectors[0])
        target = CanonicalConsoleStores(
            *canonical_console_paths(read_profile_config(selectors[1]))
        )
        preview = _preview(
            legacy_mobile_dir(source),
            target,
            source,
            review_destination=False,
            _read_budget=coordinator,
            _selector=selectors[0],
        )
    if preview.issues or preview.source_fingerprint != source_fingerprint:
        raise ValueError("mobile_source_changed")
    for binding, paths in zip(
        bindings, (preview.capture_scope, target.paths), strict=True
    ):
        roots = bootstrap.effective_roots(
            binding["roots"], (registry[name] for name in binding["namespaces"])
        )
        if any(not storage._contains_capture_path(roots, path) for path in paths):
            raise bootstrap.RecoveryRequired("mobile_path_outside_scope")
    if records:
        reviewed_witnesses = tuple(
            (
                row.witnesses[-1].path,
                tuple(
                    (item.path, item.device, item.inode, item.mode)
                    for item in row.witnesses
                ),
            )
            for row in prepared.targets
        )
        if (
            prepared.inventory_digest != approved_scope
            or reviewed_witnesses != destination_witnesses
        ):
            raise ValueError("mobile_review_changed")
        original_sidecars = tuple(
            (
                row.witnesses[-1].path,
                tuple(
                    (item.path, item.device, item.inode, item.mode)
                    for item in row.sidecars
                ),
            )
            for row in prepared.targets
        )
        if original_sidecars != destination_sidecars:
            raise ValueError("mobile_review_changed")
        if prepared.source_fingerprint != source_fingerprint or tuple(
            row.witnesses[-1].path for row in prepared.targets
        ) != tuple(map(str, target.paths)):
            raise ValueError("mobile_review_changed")
        if records[-1].event == "mobile_path_staged":
            _mobile_publish_creation(self, journal)
            with journal._locked(exclusive=False) as parent:
                records = journal._records(parent)
            prepared, witnesses = _mobile_state(records)
        storage._mobile_check_witnesses(records, witnesses, recovering_mode=True)
        if records[-1].event == "mobile_path_intended":
            raise bootstrap.RecoveryRequired("mobile_transition_unsettled")
    else:
        if (
            preview.destination_witnesses != destination_witnesses
            or preview.destination_sidecars != destination_sidecars
        ):
            raise ValueError("mobile_destination_changed")
        from .mobile_lineage import _prepared_predecessor

        prepared = _MobilePrepared(
            predecessor=_prepared_predecessor(self, journal, reviewed_preview),
            bootstrap_root=str(root),
            namespaces=sorted({name for row in bindings for name in row["namespaces"]}),
            source_selector=str(selectors[0]),
            target_selector=str(selectors[1]),
            source_fingerprint=source_fingerprint,
            inventory_digest=approved_scope,
            selector_fingerprints=[row["fingerprint"] for row in bindings],
            selector_review=reviewed_selectors,
            credential_review=credential_review,
            targets=[
                {
                    "owner_id": owner,
                    "sidecars": [
                        dict(
                            zip(
                                ("path", "device", "inode", "mode"),
                                item,
                                strict=True,
                            )
                        )
                        for item in dict(destination_sidecars)[chain[-1][0]]
                    ],
                    "witnesses": [
                        dict(
                            zip(
                                ("path", "device", "inode", "mode"),
                                witness,
                                strict=True,
                            )
                        )
                        for witness in chain
                    ],
                }
                for owner, (_, chain) in zip(
                    ("db.chachanotes.primary", "db.workspaces", "db.agent_runs"),
                    destination_witnesses,
                    strict=True,
                )
            ],
        )
        with journal._locked(exclusive=True) as parent:
            journal._append(parent, "mobile_prepared", prepared.model_dump())
        control_records.register_pending(
            root,
            journal.operation_id,
            tuple(prepared.namespaces),
            journal.root.parent,
            tuple(dict.fromkeys(selectors)),
        )
    if records and not pending and len(records) == 1:
        if (
            prepared.bootstrap_root != str(root)
            or prepared.namespaces
            != sorted({name for row in bindings for name in row["namespaces"]})
            or prepared.selector_fingerprints
            != [row["fingerprint"] for row in bindings]
        ):
            raise bootstrap.RecoveryRequired("mobile_pending_scope_changed")
        # Only the prepared-before-effects gap can recreate the missing pair.
        with journal._locked(exclusive=True) as parent:
            journal._flush_record(parent, "000000.json", records[0].model_dump())
            control_records.register_pending(
                root,
                journal.operation_id,
                tuple(prepared.namespaces),
                journal.root.parent,
                tuple(dict.fromkeys(selectors)),
            )
    control_records._mobile_pending(self, journal, prepared)
    self._mobile_journal = journal


def _mobile_consolidation_owner(self, journal, owner_id):
    """Construct one exact installed owner; retire physical handles before return."""
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.console_execution_owner import ConsoleExecutionOwner
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

    from .journal import _mobile_active_owner, _mobile_sidecar_state, _mobile_state
    from .mobile_native_operation import _acquire_run_owner

    self._check()
    if journal is not getattr(self, "_mobile_journal", None) or any(
        getattr(storage._local, name, None) is not None
        for name in (
            "mobile_scope",
            "capture_scope",
            "discovery_scope",
            "mobile_history_scope",
            "mobile_sqlite_scope",
        )
    ):
        raise bootstrap.RecoveryRequired("mobile_native_preparation_required")
    from .mobile_native_operation import _require_readers_retired

    _require_readers_retired(self)
    from .mobile_consolidation_apply import _CapturedMobile
    from .mobile_native_operation import _native_preopen

    captured = None
    for candidate in self._scopes:
        if type(candidate) is _CapturedMobile and candidate.active:
            if captured is not None or candidate.journal is not journal:
                raise ValueError("mobile_native_capture_cohort_changed")
            _native_preopen(candidate, candidate.cancel)
            captured = candidate
    classes = {
        "db.chachanotes.primary": CharactersRAGDB,
        "db.workspaces": WorkspaceDB,
        "db.agent_runs": AgentRunsDB,
    }
    if owner_id not in classes:
        raise ValueError("mobile_owner_scope_invalid")
    with journal._locked(exclusive=False) as parent:
        records = journal._records(parent)
    prepared, witnesses = _mobile_state(records)
    control_records._mobile_pending(self, journal, prepared)
    if records[-1].event not in {
        "mobile_prepared",
        "mobile_capture_verified",
        "mobile_history_verified",
        "mobile_path_observed",
        "mobile_owner_retired",
        "mobile_owner_opened",
        "mobile_mode_observed",
        "mobile_mode_intended",
        "mobile_sidecars_observed",
    }:
        raise bootstrap.RecoveryRequired("mobile_owner_not_retired")
    if (
        _mobile_active_owner(records) is not None
        and _mobile_active_owner(records)["owner_id"] != owner_id
    ):
        raise bootstrap.RecoveryRequired("mobile_owner_not_retired")
    recovering_owner = _mobile_active_owner(records) is not None
    target = next(row for row in prepared.targets if row.owner_id == owner_id)
    for witness in target.witnesses:
        storage._mobile_check_witnesses(records, witnesses, recovering_mode=True)
        current = witnesses[witness.path]
        if current["inode"] is not None:
            continue
        path = Path(witness.path)
        kind = "database" if witness is target.witnesses[-1] else "directory"
        _mobile_create_path(self, journal, path, kind, witnesses)
        witnesses[str(path)] = storage._mobile_witness(path)
    owner = {"owner_id": owner_id, "path": target.witnesses[-1].path}
    scope = object.__new__(storage._MobileScope)
    scope.session, scope.journal, scope.owner = self, journal, owner
    scope.captured = captured
    scope.witnesses, scope.resources = witnesses, []
    scope.sidecars = _mobile_sidecar_state(records, owner_id)
    scope.handed_off = False
    scope.recovering_owner = recovering_owner
    scope.recovering_mode = records[-1].event == "mobile_mode_intended"
    scope.active, scope.close_failed = True, False
    scope.execution_owner = None
    scope.mode_fd = None
    scope.execution_use = None
    scope.execution_stream = None
    scope.execution_fd = None
    scope.repository = object.__new__(classes[owner_id])
    scope.repository._mobile_consolidation_scope = scope
    self._scopes.append(scope)
    storage._mobile_admission(self)[1].append(scope)
    if not recovering_owner:
        with journal._locked(exclusive=True) as parent:
            journal._append(parent, "mobile_owner_opened", owner)
    storage._local.mobile_scope = scope
    owner_admitted = False
    try:
        kwargs = {}
        if owner_id == "db.agent_runs":
            scope.execution_owner = _acquire_run_owner(ConsoleExecutionOwner, scope)
            kwargs = {
                "execution_owner": scope.execution_owner,
                "reconcile_on_init": False,
            }
        if owner_id != "db.agent_runs":
            scope.recover_mode()
        owner_admitted = True
        if recovering_owner and owner_id != "db.agent_runs":
            scope.observe_sidecars("recovered")
        if recovering_owner:
            with journal._locked(exclusive=True) as parent:
                journal._append(parent, "mobile_owner_retired", owner)
                journal._append(parent, "mobile_owner_opened", owner)
        if owner_id != "db.agent_runs":
            scope.harden_store()
        classes[owner_id].__init__(
            scope.repository, Path(owner["path"]), "mobile-consolidation", **kwargs
        )
        yield scope.repository
    finally:
        try:
            scope.retire()
            if not recovering_owner or owner_admitted:
                with journal._locked(exclusive=True) as parent:
                    if journal._records(parent)[-1].event != "mobile_mode_intended":
                        journal._append(parent, "mobile_owner_retired", owner)
        finally:
            storage._local.mobile_scope = None
