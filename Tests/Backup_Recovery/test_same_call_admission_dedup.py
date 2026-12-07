"""Regression tests for same-call control-record and hold-probe deduplication.

Verifies that ADR-126 freshness, permission, refusal, and monkeypatch contracts
remain intact with zero cross-call caching or POSIX observation window while
eliminating redundant identical disk walks and hold probes within one call.
"""

# Imported fixture names intentionally match pytest parameter names.
# ruff: noqa: F811

from __future__ import annotations

import inspect
import os
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager

import pytest

from Tests.Backup_Recovery.test_bootstrap import local_scope  # noqa: F401
from tldw_chatbook.Backup_Recovery import (
    activation,
    admission_runtime,
    bootstrap,
    persona_visual_participants,
    storage_admission as storage,
)
from tldw_chatbook.Backup_Recovery.admission import Admission, AdmissionCancelled
from tldw_chatbook.Backup_Recovery.control_records import (
    bind_profile,
    register_pending,
)

# On Windows the control readers are wrapped by a verified snapshot that may
# serve a warm result without entering the inner reader, so exact inner-call
# counts are a POSIX contract only.
_POSIX_COUNTS = pytest.mark.skipif(
    os.name == "nt", reason="Windows control-record snapshot serves warm reads"
)


@contextmanager
def _count_calls(*targets: tuple[str, object]):
    """Count exact calls via sys.monitoring without monkeypatching any seam."""
    counts: Counter[str] = Counter()
    by_code = {inspect.unwrap(fn).__code__: label for label, fn in targets}
    mon = sys.monitoring
    tool = next(i for i in range(1, 6) if mon.get_tool(i) is None)
    mon.use_tool_id(tool, "same-call-dedup-test")
    try:
        def on_start(code, _offset):
            label = by_code.get(code)
            if label is not None:
                counts[label] += 1

        mon.register_callback(tool, mon.events.PY_START, on_start)
        for code in by_code:
            mon.set_local_events(tool, code, mon.events.PY_START)
        yield counts
    finally:
        for code in by_code:
            mon.set_local_events(tool, code, 0)
        mon.register_callback(tool, mon.events.PY_START, None)
        mon.free_tool_id(tool)


class _GuardDenied(PermissionError):
    pass


@_POSIX_COUNTS
def test_activation_permission_reads_control_records_and_registry_once(
    local_scope,
):
    root, selected, _, _ = local_scope
    bind_profile(root, selected, ("profile",), root / "admission")
    with _count_calls(
        ("control_records", bootstrap._control_records),
        ("registry", bootstrap._registry),
    ) as counts:
        assert activation.activation_permission(
            "agents.history",
            config_selector=selected,
            bootstrap_root=root,
            namespaces=("profile",),
        )
    assert counts["control_records"] == 1
    assert counts["registry"] == 1


@_POSIX_COUNTS
def test_execution_scope_reads_control_records_and_registry_once_for_multiple_owners(
    local_scope,
):
    root, selected, data, _ = local_scope
    bind_profile(root, selected, ("profile",), root / "admission")
    target = data / "agents.json"
    with storage.acquire_storage(target) as lease:
        with _count_calls(
            ("control_records", bootstrap._control_records),
            ("registry", bootstrap._registry),
        ) as counts:
            with activation.execution_scope(
                ("config", "agents.history", "db.workspaces"),
                target,
                retained=lease,
            ) as allowed:
                assert allowed is True
    assert counts["control_records"] == 1
    assert counts["registry"] == 1


@_POSIX_COUNTS
def test_recovery_admission_guard_reads_control_records_once_across_all_sources(
    local_scope, monkeypatch
):
    root, selected, data, _ = local_scope
    bind_profile(root, selected, ("profile",), root / "admission")
    monkeypatch.setattr(storage, "_EVIDENCE_SETTLE_NS", 0)
    sources = (
        ("db.chachanotes", data / "a.db"),
        ("db.workspaces", data / "b.db"),
        ("agents.history", data / "c"),
        ("mcp.permissions", data / "d.json"),
        ("agents.history", data / "e"),
    )
    guard = admission_runtime.RecoveryAdmissionGuard(
        "test-batch",
        error=_GuardDenied,
        sources=lambda _svc: sources,
        owners=lambda owner: ("config", owner),
    )
    # Hold the process scope open (matching live startup) and warm storage
    # admission evidence so acquire_storage reuses confirmed stamps;
    # guard.execution() itself must still read control records fresh, once total.
    with storage.acquire_storage(data / "keepalive"):
        for _ in range(3):
            with guard.execution():
                pass
        with storage.fresh_observation():
            with _count_calls(
                ("control_records", bootstrap._control_records),
                ("registry", bootstrap._registry),
            ) as counts:
                with guard.execution():
                    pass
    # All 5 sources share the same bootstrap root; after acquiring leases,
    # scope validation must read control records and registry once total.
    assert counts["control_records"] == 1
    assert counts["registry"] == 1


def test_guard_execution_has_no_cross_call_cache_and_sees_new_pending_immediately(
    local_scope, tmp_path
):
    root, selected, data, _ = local_scope
    bind_profile(root, selected, ("profile",), root / "admission")
    sources = (
        ("db.chachanotes", data / "a.db"),
        ("agents.history", data / "b"),
    )
    guard = admission_runtime.RecoveryAdmissionGuard(
        "test-freshness",
        error=_GuardDenied,
        sources=lambda _svc: sources,
        owners=lambda owner: ("config", owner),
    )
    with guard.execution():
        pass

    control = tmp_path / "restore-control"
    control.mkdir(mode=0o700)
    register_pending(root, "op-fresh", ("profile",), control, (selected,))
    with pytest.raises(_GuardDenied):
        with guard.execution():
            pass


def test_guard_execution_enforces_each_owner_in_restored_activation(
    local_scope, tmp_path
):
    root, selected, data, authority = local_scope
    control = tmp_path / "control"
    control.mkdir(mode=0o700)
    register_pending(root, "restore-1", ("profile",), control, (selected,))
    with authority.maintenance(("profile",), 2) as session:
        activation.bind_activation(
            root,
            "restore-1",
            selected,
            "gen-1",
            ("config", "db.chachanotes", "agents.history"),
            session=session,
        )
    (root / ("pending-" + bootstrap._key("restore-1") + ".json")).unlink()

    store = activation.ActivationStore(control / "activation")
    sources = (
        ("db.chachanotes", data / "a.db"),
        ("agents.history", data / "b"),
    )
    guard = admission_runtime.RecoveryAdmissionGuard(
        "test-owners",
        error=_GuardDenied,
        sources=lambda _svc: sources,
        owners=lambda owner: ("config", owner),
    )
    # Neither owner approved -> refused.
    with pytest.raises(_GuardDenied):
        with guard.execution():
            pass
    # Only "config" and "db.chachanotes" approved -> "agents.history" still unapproved -> refused.
    store.approve("gen-1", "config")
    store.approve("gen-1", "db.chachanotes")
    with pytest.raises(_GuardDenied):
        with guard.execution():
            pass
    # All required owners approved -> allowed.
    store.approve("gen-1", "agents.history")
    with guard.execution():
        pass


def test_monkeypatched_activation_readers_bypass_fast_path(
    local_scope, monkeypatch
):
    root, selected, data, _ = local_scope
    bind_profile(root, selected, ("profile",), root / "admission")
    seen_owners: list[str] = []

    def fake_activation_permission(owner, **kwargs):
        seen_owners.append(owner)
        return False

    monkeypatch.setattr(activation, "activation_permission", fake_activation_permission)
    guard = admission_runtime.RecoveryAdmissionGuard(
        "test-monkeypatch",
        error=_GuardDenied,
        sources=lambda _svc: (("agents.history", data / "a"),),
        owners=lambda owner: ("config", owner),
    )
    with pytest.raises(_GuardDenied):
        with guard.execution():
            pass
    assert seen_owners == ["config"]


_DIFF_OWNERS = ("config", "db.chachanotes", "agents.history")


def _restore(root, selected, authority, control):
    register_pending(root, "restore-1", ("profile",), control, (selected,))
    with authority.maintenance(("profile",), 2) as session:
        activation.bind_activation(
            root, "restore-1", selected, "gen-1", _DIFF_OWNERS, session=session
        )
    (root / ("pending-" + bootstrap._key("restore-1") + ".json")).unlink()
    return activation.ActivationStore(control / "activation")


def _setup_semantic_scenario(name, root, selected, authority, control):
    if name == "unbound":
        return
    if name == "bound":
        bind_profile(root, selected, ("profile",), root / "admission")
    elif name == "pending_overlap":
        bind_profile(root, selected, ("profile",), root / "admission")
        register_pending(root, "op-overlap", ("profile",), control, (selected,))
    else:
        store = _restore(root, selected, authority, control)
        approved = {
            "restored_unapproved": (),
            "restored_partial": ("config", "db.chachanotes"),
            "restored_approved": _DIFF_OWNERS,
        }[name]
        for owner in approved:
            store.approve("gen-1", owner)


def _permission_outcomes(root, selected):
    return (
        tuple(
            activation.activation_permission(
                owner,
                config_selector=selected,
                bootstrap_root=root,
                namespaces=("profile",),
            )
            for owner in _DIFF_OWNERS
        ),
        tuple(
            activation.activation_permission(
                owner,
                config_selector=selected,
                bootstrap_root=root,
                ordinary_only=True,
            )
            for owner in _DIFF_OWNERS
        ),
    )


def _semantic_outcomes(root, selected, data):
    with activation.execution_scope(_DIFF_OWNERS, data / "agents.json") as scoped:
        scope_allowed = scoped
    guard = admission_runtime.RecoveryAdmissionGuard(
        "test-differential",
        error=_GuardDenied,
        sources=lambda _svc: (
            ("db.chachanotes", data / "a.db"),
            ("agents.history", data / "b"),
            ("db.chachanotes", data / "c.db"),
        ),
        owners=lambda owner: ("config", owner),
    )
    try:
        with guard.execution():
            guard_allowed = True
    except _GuardDenied:
        guard_allowed = False
    return (*_permission_outcomes(root, selected), scope_allowed, guard_allowed)


def _force_fallback(monkeypatch):
    monkeypatch.setattr(activation, "_control_readers_stock", lambda: False)
    monkeypatch.setattr(activation, "_execution_scope_readers_stock", lambda: False)


@pytest.mark.parametrize(
    "scenario",
    [
        "unbound",
        "bound",
        "pending_overlap",
        "restored_unapproved",
        "restored_partial",
        "restored_approved",
    ],
)
def test_fast_path_matches_original_route_for_admission_scenarios(
    local_scope, tmp_path, monkeypatch, scenario
):
    root, selected, data, authority = local_scope
    control = tmp_path / "control"
    control.mkdir(mode=0o700)
    _setup_semantic_scenario(scenario, root, selected, authority, control)

    with _count_calls(("batch", activation._check_execution_scopes)) as fast_calls:
        fast = _semantic_outcomes(root, selected, data)
    with monkeypatch.context() as patched:
        _force_fallback(patched)
        with _count_calls(
            ("batch", activation._check_execution_scopes)
        ) as fallback_calls:
            fallback = _semantic_outcomes(root, selected, data)

    # An overlapping pending record already refuses storage acquisition, so
    # neither route reaches the retained-scope checks in that scenario.
    if scenario != "pending_overlap":
        assert fast_calls["batch"] > 0
    assert fallback_calls["batch"] == 0
    assert fast == fallback
    expected_scope = {
        "bound": True,
        "pending_overlap": False,
        "restored_unapproved": False,
        "restored_partial": False,
        "restored_approved": True,
    }.get(scenario)
    if expected_scope is not None:
        assert fast[2:] == (expected_scope, expected_scope)


def _write_private(path, text="{}"):
    from tldw_chatbook.Utils import platform_files

    fd = platform_files.os.open(
        path, platform_files.os.O_WRONLY | platform_files.os.O_CREAT | platform_files.os.O_EXCL, 0o600
    )
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)


@pytest.mark.parametrize(
    "damage",
    [
        "unknown_record",
        "activation_update_intent",
        "registry_pending",
        "pending_after_lease",
    ],
)
def test_fast_path_refuses_damaged_control_evidence_like_original_route(
    local_scope, tmp_path, monkeypatch, damage
):
    root, selected, data, _ = local_scope
    bind_profile(root, selected, ("profile",), root / "admission")
    target = data / "agents.json"

    def apply_damage():
        if damage == "pending_after_lease":
            control = tmp_path / "late-control"
            control.mkdir(mode=0o700)
            register_pending(root, "op-late", ("profile",), control, (selected,))
            return root / ("pending-" + bootstrap._key("op-late") + ".json")
        path = {
            "unknown_record": root / "unexpected.json",
            "activation_update_intent": root / "activation-update-intent.json",
            "registry_pending": root / "admission" / "registry.pending.json",
        }[damage]
        _write_private(path)
        return path

    def outcomes(lease):
        with activation.execution_scope(
            _DIFF_OWNERS, target, retained=lease
        ) as scoped:
            return (*_permission_outcomes(root, selected), scoped)

    with storage.acquire_storage(target) as lease:
        assert outcomes(lease) == ((True,) * 3, (True,) * 3, True)
        damaged = apply_damage()
        try:
            with storage.fresh_observation():
                fast = outcomes(lease)
                with monkeypatch.context() as patched:
                    _force_fallback(patched)
                    fallback = outcomes(lease)
        finally:
            damaged.unlink()

    assert fast == fallback
    assert fast == ((False,) * 3, (False,) * 3, False)


def test_persona_visual_files_acquires_and_probes_once_for_multi_path_batch(
    local_scope, monkeypatch
):
    root, selected, data, _ = local_scope
    bind_profile(root, selected, ("profile",), root / "admission")
    monkeypatch.setattr(
        persona_visual_participants,
        "_check_producer",
        lambda _frame: ("publication", "publish_persona_visual"),
    )
    dirs = (
        data,
        data / "persona_visual",
        data / "persona_visual" / "packs",
    )
    files = tuple(data / "persona_visual" / f"f{i}.png" for i in range(8))

    with _count_calls(
        ("acquire_storage", storage.acquire_storage),
        ("pause_requested", Admission.pause_requested),
    ) as counts:
        with persona_visual_participants.files(None, files, dirs, writing=files):
            pass

    assert counts["acquire_storage"] == 1
    assert counts["pause_requested"] == 1


def test_persona_visual_files_still_refuses_outside_scope_and_live_pause(
    local_scope, tmp_path, monkeypatch
):
    root, selected, data, authority = local_scope
    bind_profile(root, selected, ("profile",), root / "admission")
    monkeypatch.setattr(
        persona_visual_participants,
        "_check_producer",
        lambda _frame: ("publication", "publish_persona_visual"),
    )
    inside = data / "inside.png"
    outside = tmp_path / "outside-profile" / "escape.png"
    outside.parent.mkdir(mode=0o700)

    # Companion path outside enrolled roots must still be refused.
    with pytest.raises(bootstrap.RecoveryRequired):
        with persona_visual_participants.files(None, (inside, outside), (data,)):
            pass

    # Active native maintenance wait on the hold must still refuse promptly.
    with storage.acquire_storage(inside) as lease:
        hold = storage._holds[lease._key]
        cancelled = threading.Event()
        entered = threading.Event()

        def request_maintenance():
            try:
                with authority.maintenance(hold.names, 5, cancel=cancelled):
                    entered.set()
            except AdmissionCancelled:
                pass

        worker = threading.Thread(target=request_maintenance)
        worker.start()
        try:
            deadline = time.monotonic() + 3.0
            while not hold.authority.pause_requested(hold.names):
                assert time.monotonic() < deadline
                time.sleep(0.01)
            with pytest.raises(
                bootstrap.RecoveryRequired, match="storage_locally_paused"
            ):
                with persona_visual_participants.files(
                    None, (inside, data / "second.png"), (data,)
                ):
                    pass
        finally:
            cancelled.set()
            worker.join(5)
        assert not entered.is_set()


def test_personal_context_bootstrap_reuses_read_connection_for_startup_checks(
    local_scope,
):
    from tldw_chatbook.Personal_Context.bootstrap import (
        bootstrap_personal_context_service,
    )
    from tldw_chatbook.Personal_Context.key_protector import (
        InMemoryProfileKeyProtector,
    )
    from tldw_chatbook.Personal_Context.repository import PersonalContextRepository

    _, _, data, _ = local_scope
    db_path = data / "personal_context.db"

    with _count_calls(
        ("connect", PersonalContextRepository._connect),
    ) as counts:
        service = bootstrap_personal_context_service(
            db_path=db_path, key_protector=InMemoryProfileKeyProtector()
        )
    assert service.status().locked is False
    # One connection initializes the schema; one shared operation() connection
    # serves both is_destroyed() and read_compatibility() (down from three).
    assert counts["connect"] == 2


def test_execution_scopes_do_not_exhaust_single_use_owner_iterables(
    local_scope, tmp_path
):
    root, selected, data, authority = local_scope
    control = tmp_path / "control-gen"
    control.mkdir(mode=0o700)
    register_pending(root, "restore-gen", ("profile",), control, (selected,))
    with authority.maintenance(("profile",), 2) as session:
        activation.bind_activation(
            root,
            "restore-gen",
            selected,
            "gen-iter",
            ("config", "db.chachanotes"),
            session=session,
        )
    (root / ("pending-" + bootstrap._key("restore-gen") + ".json")).unlink()
    store = activation.ActivationStore(control / "activation")
    store.approve("gen-iter", "config")
    # "db.chachanotes" is still unapproved; a single-use generator must not
    # be exhausted during identifier validation and silently skip approval.
    with activation.execution_scope(
        (owner for owner in ("config", "db.chachanotes")), data / "a.db"
    ) as allowed:
        assert allowed is False
    store.approve("gen-iter", "db.chachanotes")
    with activation.execution_scope(
        (owner for owner in ("config", "db.chachanotes")), data / "a.db"
    ) as allowed:
        assert allowed is True


def test_execution_scope_refuses_selector_switch_between_entry_and_context(
    local_scope, tmp_path, monkeypatch
):
    """Fast path preserves the entry selector across lease validation like fallback."""
    root, selected, data, _ = local_scope
    bind_profile(root, selected, ("profile",), root / "admission")
    target = data / "agents.json"
    other_selector = tmp_path / "other-config.toml"
    other_selector.write_text("", encoding="utf-8")

    with storage.acquire_storage(target) as lease:
        def run_with_switch(*, use_fallback: bool) -> bool:
            calls = 0

            def switching_selector():
                nonlocal calls
                calls += 1
                # First call is at execution_scope entry; switch before context check.
                return selected if calls == 1 else other_selector

            with monkeypatch.context() as patched:
                if use_fallback:
                    _force_fallback(patched)
                patched.setattr(bootstrap, "effective_config_path", switching_selector)
                with activation.execution_scope(
                    _DIFF_OWNERS, target, retained=lease
                ) as allowed:
                    return allowed

        fast_allowed = run_with_switch(use_fallback=False)
        fallback_allowed = run_with_switch(use_fallback=True)
    assert fast_allowed is False
    assert fallback_allowed is False


def test_visual_identity_files_batches_and_refuses_outside_scope_and_live_pause(
    local_scope, tmp_path, monkeypatch
):
    """visual_identity_participants.files mirrors multi-path batching and refusal gates."""
    import tldw_chatbook.Character_Chat.visual_identity  # noqa: F401
    from tldw_chatbook.Backup_Recovery import visual_identity_participants

    root, selected, data, authority = local_scope
    bind_profile(root, selected, ("profile",), root / "admission")
    monkeypatch.setattr(
        visual_identity_participants,
        "_check_producer",
        lambda _frame: ("publication", "publish_visual_identity"),
    )
    dirs = (data, data / "visual_identity")
    files = tuple(data / "visual_identity" / f"v{i}.png" for i in range(6))

    with _count_calls(
        ("acquire_storage", storage.acquire_storage),
        ("pause_requested", Admission.pause_requested),
    ) as counts:
        with visual_identity_participants.files(None, files, dirs, writing=files):
            pass
    assert counts["acquire_storage"] == 1
    assert counts["pause_requested"] == 1

    # Empty path batch still acquires the default (None,) hold once.
    with _count_calls(
        ("acquire_storage", storage.acquire_storage),
    ) as empty_counts:
        with visual_identity_participants.files(None, (), ()):
            pass
    assert empty_counts["acquire_storage"] == 1

    inside = data / "inside-vi.png"
    outside = tmp_path / "outside-vi" / "escape.png"
    outside.parent.mkdir(mode=0o700)
    with pytest.raises(bootstrap.RecoveryRequired):
        with visual_identity_participants.files(None, (inside, outside), (data,)):
            pass

    with storage.acquire_storage(inside) as lease:
        hold = storage._holds[lease._key]
        cancelled = threading.Event()
        entered = threading.Event()

        def request_maintenance():
            try:
                with authority.maintenance(hold.names, 5, cancel=cancelled):
                    entered.set()
            except AdmissionCancelled:
                pass

        worker = threading.Thread(target=request_maintenance)
        worker.start()
        try:
            deadline = time.monotonic() + 3.0
            while not hold.authority.pause_requested(hold.names):
                assert time.monotonic() < deadline
                time.sleep(0.01)
            with pytest.raises(
                bootstrap.RecoveryRequired, match="storage_locally_paused"
            ):
                with visual_identity_participants.files(
                    None, (inside, data / "second-vi.png"), (data,)
                ):
                    pass
        finally:
            cancelled.set()
            worker.join(5)
        assert not entered.is_set()
