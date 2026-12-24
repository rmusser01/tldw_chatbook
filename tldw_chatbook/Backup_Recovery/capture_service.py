"""Local backup preview and capture through installed owners and native admission."""

import hashlib
import json
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

from tldw_chatbook.Utils.platform_files import os

from . import bootstrap
from .capture import (
    CaptureResult,
    CaptureReviewRequired,
    _capture_options,
    _capture_under_maintenance,
)
from .control_records import UNBOUND_NAMESPACE, admission_authority
from .inventory import discover
from .journal import share_parsed_records
from .owner_registry import install_adapters
from .pause_refusals import refusable_pause
from .profile_paths import default_config_path, effective_config_path, lexical_path
from .storage_admission import _preview_reads


class RegisteredStorageMissing(bootstrap.RecoveryRequired):
    """A root the admission registry lists no longer exists (TASK-34100.16.1).

    ADR-126 keeps an absent root without already-owned coverage strict, so
    capture and the next start refuse until it is back (TASK-34100.16.1.4 holds
    the owner decision on treating it as absent). The text stays the bounded
    code; ``path`` lets the service name the location in its own result row.
    """

    def __init__(self, path: Path):
        super().__init__("registered_storage_missing")
        self.path = path


def _selectors(
    config_paths, *, include_known_profiles=False, _budget=None, _custody=None
):
    """Use checked local selectors as source locators, never saved root authority."""
    if type(config_paths) is not tuple or type(include_known_profiles) is not bool:
        raise TypeError("invalid_capture_selection")
    if config_paths and not include_known_profiles:
        return tuple(lexical_path(path) for path in config_paths)
    _, profiles = bootstrap._records(
        bootstrap.default_bootstrap_root(), _budget=_budget, _custody=_custody
    )
    if _budget is not None:
        _budget.value(config_paths, text_copies=8)
        for row in profiles:
            _budget.value(row["selector"], text_copies=8)
        _budget.reserve(8192)
    selected = [effective_config_path()]
    selected.extend(sorted(row["selector"] for row in profiles))
    canonical = default_config_path()
    try:
        os.stat(canonical, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        selected.append(canonical)
    return tuple(
        dict.fromkeys(lexical_path(path) for path in (*selected, *config_paths))
    )


def _review_digest(inventory, settings, selections, limits, budget):
    """Bind reviewed scope to the exact policy and budgets, not record contents."""
    document = {
        "scope": inventory.scope_digest,
        "limits": asdict(limits),
        "budget": budget,
        "credential_mode": settings["credential_mode"],
        "encrypted": settings["encrypted"],
        "allow_partial": settings["allow_partial"],
        "acknowledged_credential_issues": settings.get(
            "acknowledged_credential_issues", ()
        ),
        "selections": asdict(selections),
    }
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, default=str).encode()
    ).hexdigest()


@share_parsed_records()
def preview_capture(
    config_paths: tuple[Path, ...], *, options, include_known_profiles=False
):
    """Discover sources; empty selection includes all known local profiles.

    Nonempty selection is exact unless include_known_profiles adds the defaults.
    No services are started or paused during this read-only review.
    """
    settings, selections, limits, budget = _capture_options(options)
    selectors = _selectors(config_paths, include_known_profiles=include_known_profiles)
    install_adapters()
    with _preview_reads(limits=limits, byte_budget=budget):
        inventory = discover(selectors, selections=selections)
    return replace(
        inventory,
        scope_digest=_review_digest(inventory, settings, selections, limits, budget),
    )


def _capture_names(
    authority,
    inventory,
    *,
    include_absent_sqlite=False,
    _read_budget=None,
    _custody=None,
    cancel=None,
):
    """Reuse existing physical scopes; register only disjoint new local roots."""
    from .mobile_preview_budget import path_cost, read_options
    from .storage_admission import (
        _config_capture_bindings,
        _config_capture_item,
        _config_capture_sources,
    )

    _read_budget, _custody = read_options(_read_budget, _custody)
    if _read_budget is not None:
        from tldw_chatbook.Backup_Recovery.models import _TraceReadBudget

        from .storage_admission import _CaptureFileDescriptors

        if (
            type(_read_budget) is not _TraceReadBudget
            or type(_custody) is not _CaptureFileDescriptors
        ):
            raise ValueError("capture_registration_accounting_changed")
        _read_budget.reserve(2048)
        _read_budget.container(6 * len(inventory.items))
        if include_absent_sqlite:
            # Preserve the existing complete absence-path forecast.
            for item in inventory.items:
                if item.path is not None:
                    _read_budget.reserve(
                        path_cost(item.path, copies=8 * (len(item.path.parts) + 1))
                    )
    if cancel is not None:
        from .archive_reader import _check

        _check(cancel)
    selectors = tuple(
        item.path
        for item in inventory.items
        if item.owner == "config" and item.path is not None
    )
    bindings = _config_capture_bindings(
        authority.control_root.parent,
        selectors,
        _read_budget=_read_budget,
        _custody=_custody,
    )
    siblings = _config_capture_sources(
        authority.control_root.parent,
        selectors,
        bindings,
        _read_budget=_read_budget,
        _custody=_custody,
    )
    registry = bootstrap._registry(
        authority.control_root.parent, _budget=_read_budget, _custody=_custody
    )
    roots = set()
    for item in inventory.items:
        if (
            item.path is not None
            and not _config_capture_item(item, inventory, siblings)
            and (
                item.status in {"included", "included_directory"}
                # These exact unused trees need bounded control-file reads during
                # maintained discovery. Hold their namespace without enrolling any
                # scaffold as an included capture source.
                or item.status == "unused"
                and item.owner in {"research.paste_staging", "collections.archives"}
                and item.metadata is not None
                and item.metadata.kind == "directory"
                and item.metadata.relative_path == ""
            )
        ):
            if _read_budget is not None and not include_absent_sqlite:
                from .admission import _price_paths

                _read_budget.container(1)
                _price_paths((item.path,), _read_budget)
            roots.add(item.path.resolve(strict=True))
    names = {UNBOUND_NAMESPACE} | {
        name for row, _ in bindings for name in row["namespaces"]
    }
    if _read_budget is not None:
        _read_budget.container(len(names))
    if include_absent_sqlite:
        from .preserved_groups import _absence_names
        from .restore_plan import _absent_sqlite_paths

        owners = {owner.owner_id: owner for owner in install_adapters()}
        for item in inventory.items:
            if paths := _absent_sqlite_paths(item, owners.get(item.owner)):
                # Absence needs exclusion of existing writers, not enrollment
                # of a nonexistent source or a broader parent directory.
                names.update(_absence_names(registry, paths))
    from .effective_roots import check_redundant_profiles, deleted_file_roots

    _, profiles = bootstrap._records(
        authority.control_root.parent, _budget=_read_budget, _custody=_custody
    )
    omitted = check_redundant_profiles(
        registry, profiles, _read_budget=_read_budget, _custody=_custody
    )
    # TASK-42115: a deleted file root covers nothing.
    omitted |= deleted_file_roots(
        (root for entry in registry.values() for root in entry["roots"]),
        registry.values(),
        _read_budget=_read_budget,
        _custody=_custody,
    )
    if _read_budget is not None:
        _read_budget.container(3 * len(roots))
    for root in sorted(roots, key=lambda path: (len(path.parts), str(path))):
        if _read_budget is not None:
            _read_budget.reserve(1024 + path_cost(root, copies=3))
        if cancel is not None:
            _check(cancel)
        if _read_budget is not None:
            from .admission import _price_paths

            # Price the actual singleton and native ancestor tuple before creating them.
            _read_budget.container(1)
            _price_paths((root,), _read_budget)
            _read_budget.container(len(root.parts))
        root_parents = tuple(root.parents)
        covered = False
        narrower = False
        for name, entry in registry.items():
            if _read_budget is not None and not include_absent_sqlite:
                # One native parse/strict-resolve/parent pipeline per current row.
                _price_paths(entry["roots"], _read_budget)
            for raw in entry["roots"]:
                if _read_budget is not None and include_absent_sqlite:
                    _read_budget.reserve((raw.count("/") + 2) * (2048 + 128 * len(raw)))
                lexical = Path(raw)
                if lexical in omitted:
                    continue
                try:
                    registered = lexical.resolve(strict=True)
                except FileNotFoundError:
                    # Name the location instead of backup_operation_failed;
                    # admission refuses it the same way (ADR-126).
                    raise RegisteredStorageMissing(lexical) from None
                if registered == root or registered in root_parents:
                    names.add(name)
                    covered = True
                elif root in registered.parents:
                    # Introducing an overlapping broader scope would invalidate
                    # live clients. Reuse descendants and consider files below.
                    names.add(name)
                    narrower = True
        if covered or narrower:
            continue
        name = "backup.source." + hashlib.sha256(str(root).encode()).hexdigest()
        authority.register(
            name, (root,), _read_budget=_read_budget, _custody=_custody, cancel=cancel
        )
        registry[name] = {"roots": [str(root)]}
        names.add(name)
    if _read_budget is not None:
        _read_budget.container(2 * len(names))
    return tuple(sorted(names))


def _validate_backup_suffix(destination: Path, *, encrypted: bool) -> None:
    """Reject mismatched archive names before source discovery or capture."""
    suffix = ".tldw-backup.zip.age" if encrypted else ".tldw-backup.zip"
    if not destination.name.endswith(suffix):
        raise ValueError("invalid_backup_suffix")


@share_parsed_records()
def capture(
    config_paths,
    approved_scope,
    destination,
    *,
    options,
    cancel,
    include_known_profiles=False,
):
    """Capture on the caller's worker thread, releasing admission before packaging.

    Default profile locators are rediscovered just as in preview_capture; adding
    a known selector after review therefore requires a new review.
    Live clients respond through their retained app monitor. Clients that cannot
    settle keep their native leases and cause a bounded refusal, never a forced
    close or a partial claim of complete capture.
    """
    from .archive_reader import _check
    from .archive_writer import _output
    from .space import require_capacity

    settings, selections, limits, budget = _capture_options(options)
    selectors = _selectors(config_paths, include_known_profiles=include_known_profiles)
    destination = lexical_path(destination)
    _validate_backup_suffix(destination, encrypted=settings["encrypted"])
    _check(cancel)
    install_adapters()
    with _preview_reads(limits=limits, byte_budget=budget):
        inventory = discover(selectors, selections=selections)
    if (
        _review_digest(inventory, settings, selections, limits, budget)
        != approved_scope
    ):
        raise CaptureReviewRequired(("scope_changed",))
    external = any(
        item.owner.startswith("external.") and item.status == "included"
        for item in inventory.items
    )
    if (not inventory.complete or external) and not settings["allow_partial"]:
        raise CaptureReviewRequired(
            inventory.issues
            or (("partial_archive",) if external else ("incomplete_inventory",))
        )
    stage_parent = Path(
        settings.get("staging_parent", Path(tempfile.gettempdir()).resolve())
    )
    _output(
        CaptureResult(stage_parent / "capture-preflight", inventory, b""), destination
    )
    estimate = sum(
        os.stat(item.path).st_size
        for item in inventory.items
        if item.path is not None and item.status == "included"
    )
    if estimate > budget:
        raise CaptureReviewRequired(("capture_budget_changed",))
    require_capacity(
        {
            stage_parent: estimate * 2,
            destination: estimate * (5 if settings["encrypted"] else 3),
        }
    )
    authority = admission_authority(bootstrap.default_bootstrap_root())
    from .storage_admission import _config_capture_bindings

    config_bindings = _config_capture_bindings(authority.control_root.parent, selectors)
    maintenance_inventory = inventory
    if selections.data_groups is not None:
        # Maintained discovery still inspects all installed owners to detect
        # aliases and dependencies; selection narrows captured payloads, not the
        # native read/exclusion scope needed for that discovery.
        with _preview_reads(limits=limits, byte_budget=budget):
            maintenance_inventory = discover(
                selectors, selections=replace(selections, data_groups=None)
            )
    names = _capture_names(authority, maintenance_inventory)
    _check(cancel)
    # TASK-43700: this app's refusal to pause for unsaved work or a speech
    # model in use ends the wait at once, as that refusal, not at 60 s.
    with refusable_pause(cancel), authority.maintenance(
        names, 60, cancel=cancel
    ) as session:
        session._discover_capture_inventory(
            selectors,
            selections,
            inventory.scope_digest,
            config_bindings=config_bindings,
        )
        return _capture_under_maintenance(
            session,
            selectors,
            inventory.scope_digest,
            destination,
            options=settings,
            cancel=cancel,
        )
