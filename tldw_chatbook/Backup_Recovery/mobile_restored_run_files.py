"""Find legacy run files in the review folders of a committed local restore.

The legacy ``runs.db`` keeps the absolute run folders of the original computer
and must not be rewritten, while a restore puts run files in inert folders. The
restore's own private, digest-bound evidence connects the two (ADR-434). Reading
it grants no authority to run or change anything.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from tldw_chatbook.Utils.platform_files import os

from . import bootstrap
from .archive_reader import _regular
from .journal import Journal, _artifact_digest, _CandidateReceipt
from .limits import ArchiveLimits
from .mobile_preview_budget import read_options
from .native_files import pinned_directory
from .recovery_copies import _journal

_OWNER = "agents.history"
_LEGACY_RUNS = "db.agent_runs:legacy-mobile"


class _Uncommitted(Exception):
    """This restore is unfinished, or was undone and put the earlier files back."""


def restored_run_roots(selector: Path, runs_path: Path) -> tuple[Path, ...] | None:
    """Return the run-file folders restored together with this legacy ``runs.db``.

    Args:
        selector: The profile's own configuration file.
        runs_path: The legacy ``runs.db`` whose run files are needed.

    Returns:
        The restored folders, for the caller to match with the database's runs;
        ``None`` when no committed restore put this file here.

    Raises:
        ValueError: If the restore did not bring back every run file, a restored
            file is gone, or the evidence of the restore changed.
        OSError: If the evidence cannot be read.
    """
    associations = bootstrap._control_records(bootstrap.default_bootstrap_root())[2]
    activation = next(
        (row["activation"] for row in associations if row["selector"] == str(selector)),
        None,
    )
    if activation is None:
        return None
    control_root = Path(activation["store_root"]).parent
    undone = set()
    for operation_id in _operations(control_root, activation["operation_id"]):
        if operation_id in undone:
            continue
        try:
            paths = _committed_restore(control_root, operation_id, str(runs_path))
        except _Uncommitted:
            continue
        if isinstance(paths, str):
            undone.add(paths)
            continue
        if paths is None:
            continue
        if not all(path.exists() for path in paths):
            raise ValueError("mobile_restored_run_files_missing")
        return tuple(sorted(path for path in paths if path.parent not in paths))
    return None


def _operations(control_root, newest):
    """Yield the profile's newest restore, then the earlier operations.

    A later restore of other data, or one that was undone, leaves the files of an
    earlier restore in place. Records are never rewritten, so their time is the order.
    """
    yield newest
    first_records = control_root.glob("operation-*/000000.json")
    for first in sorted(
        first_records, key=lambda path: path.stat().st_mtime_ns, reverse=True
    ):
        record = json.loads(_read(first, *read_options())[0])
        operation_id = record.get("operation_id") if isinstance(record, dict) else None
        if not isinstance(operation_id, str):
            raise ValueError("journal_record_invalid")
        if operation_id != newest:
            yield operation_id


# A committed restore never changes, and a consolidation asks several times under
# one read allowance. An exception is not cached.
@lru_cache(maxsize=64)
def _committed_restore(control_root, operation_id, runs_path):
    """Return every run file this restore put back, or ``None`` for other restores.

    A later rollback put back the ``runs.db`` and the run files that were here before
    another restore. For it, the ID of that undone restore is returned.
    """
    budget, custody = read_options()
    pin = pinned_directory if custody is None else custody.pinned_directory
    if budget is None:
        journal = _journal(control_root, operation_id)
    else:
        journal = Journal._open_existing(
            control_root, operation_id, _budget=budget, _custody=custody
        )
    # Discovery also runs while a consolidation or a replacement holds its own
    # journal lock. A committed journal is final, so it is read without one.
    with pin(journal.root) as parent:
        records = journal._parse_records(parent, _budget=budget, _custody=custody)
        if not records or records[-1].event != "committed":
            raise _Uncommitted
        if records[0].event != "candidate_staged":
            return None
        receipt = _CandidateReceipt.model_validate(records[0].evidence)
        if receipt.local_plan is None:
            raise ValueError("recovery_plan_missing")
        raw, digest = _read(journal.root / "restore-plan.json", budget, custody)
        if (
            _artifact_digest([("", "file", len(raw), digest)])
            != receipt.local_plan.sha256
        ):
            raise ValueError("recovery_plan_changed")
        plan = json.loads(raw)
        restored = dict(plan["restore"])
        profile = next(
            (
                key.removesuffix(_LEGACY_RUNS)
                for key, path in restored.items()
                if key.endswith(":" + _LEGACY_RUNS) and path == runs_path
            ),
            None,
        )
        if profile is None:
            return None
        if plan.get("local_snapshot") is not None:
            return plan["local_snapshot"]["operation_id"]
        raw, digest = _read(journal.root / "verified-manifest.json", budget, custody)
        if digest != receipt.manifest_digest:
            raise ValueError("verified_manifest_changed")
    run_files = [
        row
        for row in json.loads(raw).get("producer_inventory", ())
        if row["owner_id"] == _OWNER and row["logical_id"].startswith(profile)
    ]
    # Discovery always lists this owner, at least as unused.
    if not run_files or any(
        row["status"] != "unused" and row["logical_id"] not in restored
        for row in run_files
    ):
        raise ValueError("mobile_restored_run_files_incomplete")
    return frozenset(
        Path(restored[row["logical_id"]])
        for row in run_files
        if row["logical_id"] in restored
    )


def _read(path, budget, custody):
    """Return one evidence file and its digest, charging the allowance if any."""
    limit = ArchiveLimits().manifest_bytes
    with _regular(path, _custody=custody) as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > limit:
            raise ValueError("mobile_restored_evidence_limit")
        if budget is not None:
            budget.reserve(size + 256)
        raw = stream.read(size + 1)
    if len(raw) != size:
        raise ValueError("mobile_restored_evidence_changed")
    if budget is not None:
        budget.json(raw)
    return raw, hashlib.sha256(raw).hexdigest()
