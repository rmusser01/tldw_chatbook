"""Stateful Hypothesis model-checking suites for Backup & Recovery (Protocol 3).

Drives real ``Admission`` cross-owner OS locks and real ``Journal`` durable
event-chain inspection against temporary filesystem roots, enforcing invariants
BR-1 through BR-6 documented in ``Docs/Architecture/protocol-invariants.md``
(ADR-126).

Both suites inherit Hypothesis profile scaling from ``Tests/conftest.py``
(``TLDW_HYPOTHESIS_PROFILE``) and assert non-vacuity counters once across the
entire property run inside ``runTest()``.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ContextManager, Literal

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from tldw_chatbook.Backup_Recovery.admission import (
    Admission,
    AdmissionCancelled,
    AdmissionError,
    AdmissionTimeout,
)
from tldw_chatbook.Backup_Recovery.journal import (
    Journal,
    observe_artifact,
    parse_event_records,
)
from tldw_chatbook.Backup_Recovery.native_files import create_private_directory

pytestmark = [
    pytest.mark.property,
    pytest.mark.stateful,
    pytest.mark.bootstrap_profile,
]

_NAMESPACES: tuple[str, ...] = ("a", "b", "c")
_OWNERS: tuple[str, ...] = ("owner_0", "owner_1", "owner_2")
_CONTENTION_TIMEOUT_SECONDS = 0.03
_UNCONTENDED_TIMEOUT_SECONDS = 1.0

_FORBIDDEN_RECOVERY_EVENTS: tuple[str, ...] = (
    "prepublication_aborted",
    "move_intended",
    "move_observed",
    "rollback_started",
    "originals_validated",
    "rollback_activation_recorded",
    "rolled_back",
    "rollback_metadata_started",
    "rollback_metadata_applied",
    "rollback_credentials_planned",
    "rollback_credential_applied",
)

_JOURNAL_FAULT_KINDS: tuple[str, ...] = (
    "truncate",
    "append_malformed",
    "broken_chain",
    "sequence_gap",
    "unknown_event",
)

_admission_counters: dict[str, int] = {
    "normal_entries": 0,
    "maintenance_entries": 0,
    "timeout_refusals": 0,
    "cancel_refusals": 0,
    "incompatible_entries": 0,
    "remaps": 0,
}

_journal_counters: dict[str, int] = {
    "prepared_clean": 0,
    "partial_moves": 0,
    "truncations": 0,
    "rollbacks": 0,
    "forbidden_record_refusals": 0,
}


@dataclass(frozen=True)
class _ActiveLease:
    mode: Literal["normal", "maintenance", "incompatible"]
    namespaces: frozenset[str]


@dataclass
class _BlockedNormalProbe:
    namespaces: frozenset[str]
    thread: threading.Thread
    entered: threading.Event
    errors: list[Exception]


class _OwnerWorker:
    """Dedicated OS thread owning one independent Admission handle and ExitStack.

    ``Admission._nonnested()`` and ``MaintenanceSession`` are thread-local by
    design, so each simulated owner executes its lease entry and exit on its
    own OS thread with an independent ``Admission.open_existing`` handle.
    """

    def __init__(self, control_root: Path) -> None:
        self._commands: queue.Queue[tuple[str, Any] | None] = queue.Queue()
        self._results: queue.Queue[tuple[bool, Any]] = queue.Queue()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        try:
            self._handle: Admission = self.call(
                lambda: Admission.open_existing(control_root)
            )
        except BaseException:
            self.shutdown()
            raise

    def _loop(self) -> None:
        stack = ExitStack()
        try:
            while True:
                item = self._commands.get()
                if item is None:
                    stack.close()
                    self._results.put((True, None))
                    return
                op, payload = item
                try:
                    if op == "enter":
                        stack.enter_context(payload())
                        self._results.put((True, None))
                    elif op == "exit":
                        stack.close()
                        self._results.put((True, None))
                    elif op == "call":
                        self._results.put((True, payload()))
                    else:
                        raise ValueError(f"unknown_worker_op:{op}")
                except (
                    AdmissionError,
                    OSError,
                    ValueError,
                    RuntimeError,
                    AssertionError,
                ) as exc:
                    self._results.put((False, exc))
        finally:
            stack.close()

    def _request(self, op: str, payload: Any = None) -> Any:
        self._commands.put((op, payload))
        ok, value = self._results.get(timeout=10.0)
        if not ok:
            raise value
        return value

    def enter(self, cm_factory: Callable[[Admission], ContextManager[Any]]) -> None:
        self._request("enter", lambda: cm_factory(self._handle))

    def exit(self) -> None:
        self._request("exit")

    def call(self, fn: Callable[[], Any]) -> Any:
        return self._request("call", fn)

    def shutdown(self) -> None:
        if not self._thread.is_alive():
            return
        self._commands.put(None)
        try:
            self._results.get(timeout=5.0)
        except queue.Empty:
            pass
        self._thread.join(timeout=5.0)


def _select_namespaces(registered: dict[str, Path], mask: int) -> tuple[str, ...]:
    ordered = sorted(registered)
    picked = tuple(
        name for idx, name in enumerate(ordered) if (mask >> idx) & 1
    )
    return picked or (ordered[0],)


class AdmissionProtocolStateMachine(RuleBasedStateMachine):
    """Stateful model checker for ``Admission`` cross-owner fences (BR-1..BR-3)."""

    def __init__(self) -> None:
        super().__init__()
        self._tmp_dir = Path(
            tempfile.mkdtemp(prefix="tldw_br_stateful_")
        ).resolve(strict=True)
        self._control_root = self._tmp_dir / "control"
        self._workers: dict[str, _OwnerWorker] = {}
        self._active_leases: dict[str, _ActiveLease] = {}
        self._blocked_normal_probes: list[_BlockedNormalProbe] = []
        self._roots: dict[str, Path] = {}
        self._root_seq = 0
        try:
            self._admin = Admission(self._control_root)
            initial_root = self._new_root_file("a")
            self._admin.register("a", (initial_root,))
            self._roots["a"] = initial_root
            for owner in _OWNERS:
                self._workers[owner] = _OwnerWorker(self._control_root)
        except BaseException:
            self.teardown()
            raise

    def teardown(self) -> None:
        try:
            # Release maintenance holders first so any blocked normal probe can
            # acquire and exit cleanly before worker shutdown.
            for owner, lease in list(self._active_leases.items()):
                if lease.mode == "maintenance":
                    try:
                        self._workers[owner].exit()
                    finally:
                        self._active_leases.pop(owner, None)
            for owner in list(self._active_leases):
                try:
                    self._workers[owner].exit()
                finally:
                    self._active_leases.pop(owner, None)
            for probe in self._blocked_normal_probes:
                probe.thread.join(timeout=2.0)
            self._blocked_normal_probes.clear()
            for worker in self._workers.values():
                worker.shutdown()
            self._workers.clear()
        finally:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _new_root_file(self, namespace: str) -> Path:
        self._root_seq += 1
        root = self._tmp_dir / f"ns_{namespace}_{self._root_seq}.dat"
        root.write_bytes(f"{namespace}:{self._root_seq}".encode("utf-8"))
        return root

    def _has_active_mode(
        self, mode: Literal["normal", "maintenance", "incompatible"]
    ) -> bool:
        return any(lease.mode == mode for lease in self._active_leases.values())

    def _held_namespaces(
        self, mode: Literal["normal", "maintenance", "incompatible"]
    ) -> set[str]:
        result: set[str] = set()
        for lease in self._active_leases.values():
            if lease.mode == mode:
                result.update(lease.namespaces)
        return result

    def _timeout_contendable_namespaces(self) -> list[str]:
        maint = self._held_namespaces("maintenance")
        normal = self._held_namespaces("normal")
        incompat = self._held_namespaces("incompatible")
        return sorted(maint | (normal - incompat))

    def _read_registry_json(self) -> dict[str, Any]:
        return json.loads(
            (self._control_root / "registry.json").read_text(encoding="utf-8")
        )

    def _spawn_blocked_normal_probe(
        self, namespaces: tuple[str, ...]
    ) -> None:
        entered = threading.Event()
        errors: list[Exception] = []

        def _waiter() -> None:
            try:
                handle = Admission.open_existing(self._control_root)
                with handle.normal(namespaces):
                    entered.set()
            except (AdmissionError, OSError, ValueError, RuntimeError) as exc:
                errors.append(exc)

        thread = threading.Thread(target=_waiter, daemon=True)
        probe = _BlockedNormalProbe(
            namespaces=frozenset(namespaces),
            thread=thread,
            entered=entered,
            errors=errors,
        )
        thread.start()
        assert not entered.wait(0.025), (
            f"normal({namespaces!r}) entered while maintenance held gate"
        )
        assert not probe.errors, f"unexpected waiter failure: {probe.errors!r}"
        self._blocked_normal_probes.append(probe)

    def _reap_unblocked_probes(self) -> None:
        maint_ns = self._held_namespaces("maintenance")
        remaining: list[_BlockedNormalProbe] = []
        for probe in self._blocked_normal_probes:
            if probe.namespaces & maint_ns:
                assert not probe.entered.is_set(), (
                    f"blocked normal probe {probe.namespaces!r} entered early"
                )
                remaining.append(probe)
                continue
            probe.thread.join(timeout=2.0)
            assert not probe.thread.is_alive(), (
                f"normal probe {probe.namespaces!r} remained wedged after "
                "maintenance exit"
            )
            assert not probe.errors, f"normal probe failed: {probe.errors!r}"
            assert probe.entered.is_set(), (
                f"normal probe {probe.namespaces!r} did not enter after "
                "maintenance exit"
            )
        self._blocked_normal_probes = remaining

    @precondition(lambda self: not self._has_active_mode("maintenance"))
    @rule(ns=st.sampled_from(_NAMESPACES))
    def register_namespace(self, ns: str) -> None:
        if ns in self._roots:
            # Registration with the identical root is idempotent.
            self._admin.register(ns, (self._roots[ns],))
            return
        root = self._new_root_file(ns)
        self._admin.register(ns, (root,))
        self._roots[ns] = root

    @precondition(lambda self: bool(self._roots))
    @rule(
        owner=st.sampled_from(_OWNERS),
        ns_mask=st.integers(min_value=1, max_value=7),
    )
    def enter_normal(self, owner: str, ns_mask: int) -> None:
        namespaces = _select_namespaces(self._roots, ns_mask)
        ns_set = frozenset(namespaces)
        worker = self._workers[owner]
        if owner in self._active_leases:
            with pytest.raises(
                AdmissionError, match="nested_admission_forbidden"
            ):
                worker.enter(lambda adm: adm.normal(namespaces))
            return
        if ns_set & self._held_namespaces("maintenance"):
            probe_handle = Admission.open_existing(self._control_root)
            assert probe_handle.pause_requested(namespaces) is True
            if len(self._blocked_normal_probes) < 2:
                self._spawn_blocked_normal_probe(namespaces)
            return
        worker.enter(lambda adm: adm.normal(namespaces))
        self._active_leases[owner] = _ActiveLease(
            mode="normal", namespaces=ns_set
        )
        _admission_counters["normal_entries"] += 1

    @precondition(lambda self: self._has_active_mode("normal"))
    @rule(owner=st.sampled_from(_OWNERS))
    def exit_normal(self, owner: str) -> None:
        lease = self._active_leases.get(owner)
        if lease is None or lease.mode != "normal":
            owner = next(
                key
                for key, item in self._active_leases.items()
                if item.mode == "normal"
            )
        self._workers[owner].exit()
        self._active_leases.pop(owner)

    @precondition(lambda self: bool(self._roots))
    @rule(
        owner=st.sampled_from(_OWNERS),
        ns_mask=st.integers(min_value=1, max_value=7),
    )
    def enter_maintenance(self, owner: str, ns_mask: int) -> None:
        namespaces = _select_namespaces(self._roots, ns_mask)
        ns_set = frozenset(namespaces)
        worker = self._workers[owner]
        if owner in self._active_leases:
            with pytest.raises(
                AdmissionError, match="nested_admission_forbidden"
            ):
                worker.enter(
                    lambda adm: adm.maintenance(
                        namespaces, timeout=_CONTENTION_TIMEOUT_SECONDS
                    )
                )
            return
        maint_overlap = bool(ns_set & self._held_namespaces("maintenance"))
        incompat_overlap = bool(ns_set & self._held_namespaces("incompatible"))
        normal_overlap = bool(ns_set & self._held_namespaces("normal"))
        if incompat_overlap and not maint_overlap:
            with pytest.raises(
                AdmissionError, match="known_incompatible_client"
            ):
                worker.enter(
                    lambda adm: adm.maintenance(
                        namespaces, timeout=_UNCONTENDED_TIMEOUT_SECONDS
                    )
                )
            return
        if maint_overlap or normal_overlap:
            with pytest.raises(AdmissionTimeout):
                worker.enter(
                    lambda adm: adm.maintenance(
                        namespaces, timeout=_CONTENTION_TIMEOUT_SECONDS
                    )
                )
            _admission_counters["timeout_refusals"] += 1
            return
        worker.enter(
            lambda adm: adm.maintenance(
                namespaces, timeout=_UNCONTENDED_TIMEOUT_SECONDS
            )
        )
        self._active_leases[owner] = _ActiveLease(
            mode="maintenance", namespaces=ns_set
        )
        _admission_counters["maintenance_entries"] += 1

    @precondition(lambda self: self._has_active_mode("maintenance"))
    @rule(owner=st.sampled_from(_OWNERS))
    def exit_maintenance(self, owner: str) -> None:
        lease = self._active_leases.get(owner)
        if lease is None or lease.mode != "maintenance":
            owner = next(
                key
                for key, item in self._active_leases.items()
                if item.mode == "maintenance"
            )
        self._workers[owner].exit()
        self._active_leases.pop(owner)
        self._reap_unblocked_probes()

    @precondition(lambda self: bool(self._timeout_contendable_namespaces()))
    @rule(ns_mask=st.integers(min_value=1, max_value=7))
    def contend_maintenance_timeout(self, ns_mask: int) -> None:
        candidates = self._timeout_contendable_namespaces()
        chosen = _select_namespaces(
            {name: self._roots[name] for name in candidates}, ns_mask
        )
        probe = Admission.open_existing(self._control_root)
        with pytest.raises(AdmissionTimeout):
            with probe.maintenance(chosen, timeout=_CONTENTION_TIMEOUT_SECONDS):
                pytest.fail(
                    f"maintenance({chosen!r}) entered under contention"
                )
        _admission_counters["timeout_refusals"] += 1
        expected_paused = bool(
            set(chosen) & self._held_namespaces("maintenance")
        )
        assert (
            Admission.open_existing(self._control_root).pause_requested(chosen)
            is expected_paused
        )

    @precondition(lambda self: bool(self._roots))
    @rule(ns_mask=st.integers(min_value=1, max_value=7))
    def contend_maintenance_cancelled(self, ns_mask: int) -> None:
        namespaces = _select_namespaces(self._roots, ns_mask)
        cancel = threading.Event()
        cancel.set()
        probe = Admission.open_existing(self._control_root)
        started = time.monotonic()
        with pytest.raises(AdmissionCancelled):
            with probe.maintenance(
                namespaces,
                timeout=_UNCONTENDED_TIMEOUT_SECONDS,
                cancel=cancel,
            ):
                pytest.fail(
                    f"cancelled maintenance({namespaces!r}) entered"
                )
        elapsed = time.monotonic() - started
        assert elapsed < 0.5, f"cancelled maintenance stalled for {elapsed:.3f}s"
        _admission_counters["cancel_refusals"] += 1
        expected_paused = bool(
            set(namespaces) & self._held_namespaces("maintenance")
        )
        assert (
            Admission.open_existing(self._control_root).pause_requested(
                namespaces
            )
            is expected_paused
        )

    @precondition(lambda self: bool(self._roots))
    @rule(ns_mask=st.integers(min_value=1, max_value=7))
    def probe_pause_requested(self, ns_mask: int) -> None:
        namespaces = _select_namespaces(self._roots, ns_mask)
        registry_before = (self._control_root / "registry.json").read_bytes()
        probe = Admission.open_existing(self._control_root)
        started = time.monotonic()
        paused = probe.pause_requested(namespaces)
        elapsed = time.monotonic() - started
        expected = bool(set(namespaces) & self._held_namespaces("maintenance"))
        assert paused is expected
        assert elapsed < 0.5, f"pause_requested blocked for {elapsed:.3f}s"
        assert (
            self._control_root / "registry.json"
        ).read_bytes() == registry_before

    @precondition(lambda self: bool(self._roots))
    @rule(
        owner=st.sampled_from(_OWNERS),
        ns_mask=st.integers(min_value=1, max_value=7),
    )
    def enter_incompatible(self, owner: str, ns_mask: int) -> None:
        namespaces = _select_namespaces(self._roots, ns_mask)
        ns_set = frozenset(namespaces)
        worker = self._workers[owner]
        if owner in self._active_leases:
            with pytest.raises(
                AdmissionError, match="nested_admission_forbidden"
            ):
                worker.enter(lambda adm: adm.incompatible(namespaces))
            return
        if ns_set & self._held_namespaces("maintenance"):
            assert (
                Admission.open_existing(self._control_root).pause_requested(
                    namespaces
                )
                is True
            )
            return
        worker.enter(lambda adm: adm.incompatible(namespaces))
        self._active_leases[owner] = _ActiveLease(
            mode="incompatible", namespaces=ns_set
        )
        _admission_counters["incompatible_entries"] += 1
        # Verify maintenance is refused fast with known_incompatible_client and
        # leaves no wedged gate lock behind.
        probe = Admission.open_existing(self._control_root)
        with pytest.raises(AdmissionError, match="known_incompatible_client"):
            with probe.maintenance(
                namespaces, timeout=_UNCONTENDED_TIMEOUT_SECONDS
            ):
                pytest.fail(
                    f"maintenance({namespaces!r}) entered over incompatible"
                )
        assert (
            Admission.open_existing(self._control_root).pause_requested(
                namespaces
            )
            is False
        )

    @precondition(lambda self: self._has_active_mode("incompatible"))
    @rule(owner=st.sampled_from(_OWNERS))
    def exit_incompatible(self, owner: str) -> None:
        lease = self._active_leases.get(owner)
        if lease is None or lease.mode != "incompatible":
            owner = next(
                key
                for key, item in self._active_leases.items()
                if item.mode == "incompatible"
            )
        self._workers[owner].exit()
        self._active_leases.pop(owner)

    @precondition(lambda self: bool(self._roots))
    @rule(ns=st.sampled_from(_NAMESPACES))
    def remap_namespace(self, ns: str) -> None:
        if ns not in self._roots:
            ns = sorted(self._roots)[0]
        new_root = self._new_root_file(ns)
        if self._has_active_mode("maintenance"):
            # Maintenance holds LOCK_SH on registry.lock, so remap fails with
            # AdmissionTimeout before writing a pending reservation.
            probe = Admission.open_existing(self._control_root)
            with pytest.raises(AdmissionTimeout):
                probe.remap(ns, (new_root,), _CONTENTION_TIMEOUT_SECONDS)
            _admission_counters["timeout_refusals"] += 1
            assert self._read_registry_json()["entries"][ns]["pending"] is None
            return
        busy = self._held_namespaces("normal") | self._held_namespaces(
            "incompatible"
        )
        if ns in busy:
            idle_candidates = [
                name for name in sorted(self._roots) if name not in busy
            ]
            if not idle_candidates:
                return
            ns = idle_candidates[0]
            new_root = self._new_root_file(ns)
        Admission.open_existing(self._control_root).remap(
            ns, (new_root,), _UNCONTENDED_TIMEOUT_SECONDS
        )
        self._roots[ns] = new_root
        _admission_counters["remaps"] += 1
        entry = self._read_registry_json()["entries"][ns]
        assert entry["roots"] == [str(new_root)]
        assert entry["pending"] is None

    @invariant()
    def no_conflicting_active_leases(self) -> None:
        normal_ns = self._held_namespaces("normal")
        maint_ns = self._held_namespaces("maintenance")
        incompat_ns = self._held_namespaces("incompatible")
        assert not (normal_ns & maint_ns), (
            f"BR-1 violation: normal and maintenance overlap on "
            f"{normal_ns & maint_ns!r}"
        )
        assert not (incompat_ns & maint_ns), (
            f"BR-1 violation: incompatible and maintenance overlap on "
            f"{incompat_ns & maint_ns!r}"
        )
        seen_maint: set[str] = set()
        for owner, lease in self._active_leases.items():
            if lease.mode == "maintenance":
                overlap = seen_maint & lease.namespaces
                assert not overlap, (
                    f"BR-1 violation: two maintenance leases overlap on "
                    f"{overlap!r} (owner={owner!r})"
                )
                seen_maint.update(lease.namespaces)
        for probe in self._blocked_normal_probes:
            assert not probe.entered.is_set(), (
                f"BR-1 violation: blocked normal probe {probe.namespaces!r} "
                "entered while maintenance remained active"
            )

    @invariant()
    def no_wedged_locks_when_idle(self) -> None:
        if self._active_leases or not self._roots:
            return
        all_ns = tuple(sorted(self._roots))
        probe = Admission.open_existing(self._control_root)
        assert probe.pause_requested(all_ns) is False
        with probe.normal(all_ns):
            pass


class TestAdmissionProtocolStateMachine(
    AdmissionProtocolStateMachine.TestCase
):
    """Unittest runner asserting non-vacuity across all Admission transitions."""

    def runTest(self) -> None:
        for key in _admission_counters:
            _admission_counters[key] = 0
        super().runTest()
        for key, count in _admission_counters.items():
            assert count > 0, (
                f"AdmissionProtocolStateMachine counter {key!r} stayed 0 "
                f"(counters={_admission_counters!r})"
            )


class JournalRecoveryStateMachine(RuleBasedStateMachine):
    """Stateful model checker for ``Journal`` recovery & rollback (BR-4..BR-6)."""

    def __init__(self) -> None:
        super().__init__()
        self._tmp_dir = Path(
            tempfile.mkdtemp(prefix="tldw_br_stateful_")
        ).resolve(strict=True)
        self._control_root = self._tmp_dir / "control"
        self._work_root = self._tmp_dir / "work"
        self._cleanup_stack = ExitStack()
        self._op_seq = 0
        self._operation_id = ""
        self._journal: Journal | None = None
        self._candidate: Path = self._work_root / "uninitialized_candidate"
        self._target: Path = self._work_root / "uninitialized_target"
        self._retained: Path = self._work_root / "uninitialized_retained"
        self._candidate_bytes = b""
        self._original_bytes = b""
        self._original_sha256 = ""
        self._original_artifact_sha256 = ""
        self._artifact_phase: Literal["staged", "retired", "published"] = (
            "staged"
        )
        self._journal_tampered = False
        try:
            create_private_directory(self._control_root)
            self._work_root.mkdir(mode=0o700)
            self._prepare_operation(b"initial-candidate", b"initial-original")
        except BaseException:
            self.teardown()
            raise

    def teardown(self) -> None:
        try:
            self._cleanup_stack.close()
        finally:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    @staticmethod
    def _file_digest(path: Path) -> tuple[bool, str | None]:
        if not path.exists():
            return False, None
        return True, hashlib.sha256(path.read_bytes()).hexdigest()

    def _snapshot_state(
        self,
    ) -> tuple[dict[str, tuple[bool, str | None]], dict[str, bytes]]:
        assert self._journal is not None
        files = {
            "candidate": self._file_digest(self._candidate),
            "target": self._file_digest(self._target),
            "retained": self._file_digest(self._retained),
        }
        journal_bytes = {
            entry.name: entry.read_bytes()
            for entry in sorted(self._journal.root.iterdir())
        }
        return files, journal_bytes

    def _prepare_operation(
        self, candidate_bytes: bytes, original_bytes: bytes
    ) -> None:
        if candidate_bytes == original_bytes:
            candidate_bytes = candidate_bytes + b"!"
        self._op_seq += 1
        op_id = f"op-{self._op_seq}"
        op_dir = self._work_root / op_id
        op_dir.mkdir(mode=0o700)
        candidate = op_dir / "candidate.bin"
        target = op_dir / "target.bin"
        retained = op_dir / "retained.bin"
        candidate.write_bytes(candidate_bytes)
        target.write_bytes(original_bytes)
        observed_candidate = observe_artifact(candidate)
        observed_original = observe_artifact(target)
        journal = Journal(self._control_root, op_id)
        journal.record(
            "prepared",
            {
                "generation": f"gen-{self._op_seq}",
                "mode": "replace",
                "artifacts": [
                    {
                        "logical_id": "primary",
                        "candidate": observed_candidate,
                        "target": str(target),
                        "previous": observed_original,
                        "retained": str(retained),
                    }
                ],
            },
        )
        self._operation_id = op_id
        self._journal = journal
        self._candidate = candidate
        self._target = target
        self._retained = retained
        self._candidate_bytes = candidate_bytes
        self._original_bytes = original_bytes
        self._original_sha256 = hashlib.sha256(original_bytes).hexdigest()
        self._original_artifact_sha256 = str(observed_original["sha256"])
        self._artifact_phase = "staged"
        self._journal_tampered = False

    @rule(
        candidate_bytes=st.binary(min_size=1, max_size=128),
        original_bytes=st.binary(min_size=1, max_size=128),
    )
    def prepare_fresh_journal(
        self, candidate_bytes: bytes, original_bytes: bytes
    ) -> None:
        self._prepare_operation(candidate_bytes, original_bytes)
        assert self._journal is not None
        assert self._journal.artifact_states() == {"primary": "staged"}
        assert self._journal.recover() == "prepared"
        _journal_counters["prepared_clean"] += 1

    @rule()
    def probe_recover_and_states(self) -> None:
        assert self._journal is not None
        before = self._snapshot_state()
        verdict = self._journal.recover()
        fresh = Journal(self._control_root, self._operation_id)
        fresh_verdict = fresh.recover()
        assert verdict == fresh_verdict
        if not self._journal_tampered:
            states = self._journal.artifact_states()
            assert states == fresh.artifact_states() == {
                "primary": self._artifact_phase
            }
            if self._artifact_phase == "staged":
                assert verdict == "prepared"
                _journal_counters["prepared_clean"] += 1
            else:
                assert verdict == "recovery_required"
        else:
            assert verdict == "recovery_required"
            with pytest.raises((OSError, ValueError, RuntimeError)):
                self._journal.artifact_states()
        assert self._snapshot_state() == before

    @precondition(lambda self: self._artifact_phase in {"staged", "retired"})
    @rule()
    def simulate_partial_move(self) -> None:
        assert self._journal is not None
        if self._artifact_phase == "staged":
            os.replace(self._target, self._retained)
            self._artifact_phase = "retired"
        else:
            os.replace(self._candidate, self._target)
            self._artifact_phase = "published"
        _journal_counters["partial_moves"] += 1
        before = self._snapshot_state()
        assert self._journal.recover() == "recovery_required"
        assert (
            Journal(self._control_root, self._operation_id).recover()
            == "recovery_required"
        )
        if not self._journal_tampered:
            assert self._journal.artifact_states() == {
                "primary": self._artifact_phase
            }
        assert self._snapshot_state() == before

    @precondition(lambda self: self._artifact_phase in {"retired", "published"})
    @rule()
    def simulate_precommit_rollback(self) -> None:
        assert self._journal is not None
        if self._artifact_phase == "published":
            os.replace(self._target, self._candidate)
        os.replace(self._retained, self._target)
        self._artifact_phase = "staged"
        _journal_counters["rollbacks"] += 1
        restored = self._target.read_bytes()
        assert restored == self._original_bytes
        assert hashlib.sha256(restored).hexdigest() == self._original_sha256
        assert (
            observe_artifact(self._target)["sha256"]
            == self._original_artifact_sha256
        )
        assert not self._retained.exists()
        assert self._candidate.read_bytes() == self._candidate_bytes
        if not self._journal_tampered:
            assert self._journal.artifact_states() == {"primary": "staged"}
        else:
            assert self._journal.recover() == "recovery_required"

    @precondition(lambda self: not self._journal_tampered)
    @rule(fault_kind=st.sampled_from(_JOURNAL_FAULT_KINDS))
    def corrupt_or_truncate_journal_tail(self, fault_kind: str) -> None:
        assert self._journal is not None
        record_path = self._journal.root / "000000.json"
        if fault_kind == "truncate":
            record_path.write_bytes(b'{"version":1,')
        elif fault_kind == "append_malformed":
            record_path.write_bytes(
                record_path.read_bytes() + b"\n{corrupt_tail"
            )
        elif fault_kind == "broken_chain":
            bad_record = self._journal.root / "000001.json"
            payload = {
                "version": 1,
                "operation_id": self._operation_id,
                "sequence": 1,
                "previous": "0" * 64,
                "event": "publication_started",
                "evidence": {},
            }
            bad_record.write_bytes(
                json.dumps(payload, separators=(",", ":")).encode("utf-8")
            )
            if os.name != "nt":
                os.chmod(bad_record, 0o600)
            with pytest.raises(ValueError, match="journal_sequence_invalid"):
                parse_event_records(
                    self._operation_id,
                    [
                        ("000000.json", json.loads(record_path.read_text("utf-8"))),
                        ("000001.json", payload),
                    ],
                )
        elif fault_kind == "sequence_gap":
            gap_record = self._journal.root / "000002.json"
            payload = {
                "version": 1,
                "operation_id": self._operation_id,
                "sequence": 2,
                "previous": "0" * 64,
                "event": "publication_started",
                "evidence": {},
            }
            gap_record.write_bytes(
                json.dumps(payload, separators=(",", ":")).encode("utf-8")
            )
            if os.name != "nt":
                os.chmod(gap_record, 0o600)
        else:
            parsed = json.loads(record_path.read_text(encoding="utf-8"))
            parsed["event"] = "invented_committed"
            record_path.write_bytes(
                json.dumps(parsed, separators=(",", ":")).encode("utf-8")
            )
        self._journal_tampered = True
        _journal_counters["truncations"] += 1
        before = self._snapshot_state()
        assert self._journal.recover() == "recovery_required"
        assert (
            Journal(self._control_root, self._operation_id).recover()
            == "recovery_required"
        )
        assert self._snapshot_state() == before

    @rule(event=st.sampled_from(_FORBIDDEN_RECOVERY_EVENTS))
    def attempt_forbidden_direct_record(self, event: str) -> None:
        assert self._journal is not None
        before = self._snapshot_state()
        with pytest.raises(ValueError, match="^recovery_execution_required$"):
            self._journal.record(event, {})
        _journal_counters["forbidden_record_refusals"] += 1
        assert self._snapshot_state() == before

    @invariant()
    def original_target_integrity(self) -> None:
        if self._artifact_phase == "staged":
            assert self._target.exists()
            assert not self._retained.exists()
            actual = self._target.read_bytes()
            assert actual == self._original_bytes
            assert hashlib.sha256(actual).hexdigest() == self._original_sha256
            assert (
                observe_artifact(self._target)["sha256"]
                == self._original_artifact_sha256
            )
        else:
            assert self._retained.exists()
            assert (
                hashlib.sha256(self._retained.read_bytes()).hexdigest()
                == self._original_sha256
            )

    @invariant()
    def non_mutating_fail_closed_recovery(self) -> None:
        assert self._journal is not None
        before = self._snapshot_state()
        verdict = self._journal.recover()
        if self._journal_tampered or self._artifact_phase != "staged":
            assert verdict == "recovery_required"
        else:
            assert verdict == "prepared"
        assert self._snapshot_state() == before


class TestJournalRecoveryStateMachine(JournalRecoveryStateMachine.TestCase):
    """Unittest runner asserting non-vacuity across all Journal transitions."""

    def runTest(self) -> None:
        for key in _journal_counters:
            _journal_counters[key] = 0
        super().runTest()
        for key, count in _journal_counters.items():
            assert count > 0, (
                f"JournalRecoveryStateMachine counter {key!r} stayed 0 "
                f"(counters={_journal_counters!r})"
            )
