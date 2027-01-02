"""Real terminal codec; prefix doubles prove pricing mechanics, not authority."""

import json
import sqlite3
import sys
from contextlib import closing, nullcontext
from threading import Event
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tldw_chatbook.Backup_Recovery import journal
from tldw_chatbook.Backup_Recovery import mobile_terminal_pricing as pricing
from tldw_chatbook.Backup_Recovery.bootstrap import _key
from tldw_chatbook.Backup_Recovery.journal import (
    _MOBILE_OWNERS,
    _MOBILE_RECORDED_VERSIONS,
    _Event,
    _MobileCommitted,
    _MobileTargetFinal,
    _validate_mobile_committed,
)
from tldw_chatbook.Chat.console_trace_read_budget import (
    _TraceReadBudget,
    _TraceReadLimit,
)


def _local_inputs(monkeypatch, suffix, imported):
    budget = _TraceReadBudget()
    root = "/tmp/terminal-local/" + suffix
    targets = [
        SimpleNamespace(
            owner_id=owner,
            witnesses=[
                SimpleNamespace(path=root + "/parent"),
                SimpleNamespace(path=root + "/" + family),
            ],
            sidecars=[
                SimpleNamespace(path=root + "/" + family + tail)
                for tail in ("", "-wal", "-shm")
            ],
        )
        for owner, family in (
            ("db.chachanotes.primary", "chat"),
            ("db.workspaces", "workspaces"),
            ("db.agent_runs", "runs"),
        )
    ]
    prepared = SimpleNamespace(bootstrap_root=root, targets=targets)
    captured = SimpleNamespace(
        session=object(),
        journal=SimpleNamespace(operation_id="local-terminal"),
        preview=SimpleNamespace(
            source_fingerprint="a" * 64, destination=SimpleNamespace(identity="b" * 64)
        ),
        claim=SimpleNamespace(custody=object()),
        cancel=Event(),
    )
    row = _Event(
        operation_id="local-terminal",
        sequence=0,
        previous="0" * 64,
        event="mobile_capture_verified",
        evidence={"purpose": "canonical"},
    )
    monkeypatch.setattr(pricing, "_mobile_coordinator_budget", lambda session: budget)
    monkeypatch.setattr(
        pricing,
        "observation",
        lambda path, *args: {
            "path": str(path),
            "device": 1,
            "inode": 2,
            "kind": "file",
            "size": 1,
            "sha256": "c" * 64,
        },
    )
    receipts = (
        {
            family: [
                (
                    family,
                    json.dumps(
                        {
                            "entry_count": 1,
                            "entries_sha256": "d" * 64,
                            "command_history_count": None,
                        }
                    ),
                )
            ]
            for family in ("chat", "workspaces", "runs")
        }
        if imported
        else None
    )
    return (
        captured,
        {
            "native_inputs": ([row], prepared),
            "receipts": receipts,
            "history_location": None,
        },
        budget,
    )


def _observe(monkeypatch, budget, *, fail=None):
    seen = {
        "trees": [],
        "mobile_dumps": 0,
        "event_dumps": [],
        "roundtrips": [],
        "encoded": [],
    }
    native_value = _TraceReadBudget.value
    native_container = _TraceReadBudget.container
    mobile_dump = _MobileCommitted.model_dump
    event_dump = _Event.model_dump
    decode = _Event.model_validate_json
    encode = pricing._encoded

    def value(actual, data, *, text_copies=1):
        caller = sys._getframe(1)
        stage = None
        if (
            actual is budget
            and caller.f_code.co_name == "_preprice_terminal"
            and isinstance(data, dict)
        ):
            if data.get("kind") in ("imported", "no_data") and "targets" in data:
                stage = "terminal"
            elif data.get("event") == "mobile_committed":
                stage = "event"
        if stage:
            occurrence = sum(row[0] == stage for row in seen["trees"]) + 1
            if fail == (stage, occurrence):
                actual.reserve(actual._remaining)
            before = actual._remaining
            result = native_value(actual, data, text_copies=text_copies)
            seen["trees"].append((stage, text_copies, before - actual._remaining, data))
            return result
        return native_value(actual, data, text_copies=text_copies)

    def container(actual, count=0):
        caller = sys._getframe(1)
        if (
            actual is budget
            and fail == "view"
            and count == 6
            and caller.f_code.co_name == "_preprice_terminal"
            and "event" in caller.f_locals
            and "event_data" not in caller.f_locals
        ):
            actual.reserve(actual._remaining)
        return native_container(actual, count)

    def dumped_mobile(model, *args, **kwargs):
        seen["mobile_dumps"] += 1
        assert [row[1] for row in seen["trees"] if row[0] == "terminal"] == [8, 1, 1]
        return mobile_dump(model, *args, **kwargs)

    def dumped_event(model, *args, **kwargs):
        if model.event == "mobile_committed":
            assert [row[1] for row in seen["trees"] if row[0] == "event"] == [1, 1]
            result = event_dump(model, *args, **kwargs)
            seen["event_dumps"].append(result)
            return result
        return event_dump(model, *args, **kwargs)

    def encoded(model):
        result = encode(model)
        seen["encoded"].append(result)
        return result

    def decoded(cls, raw, *args, **kwargs):
        result = decode(raw, *args, **kwargs)
        seen["roundtrips"].append((raw, event_dump(result)))
        return result

    monkeypatch.setattr(_TraceReadBudget, "value", value)
    monkeypatch.setattr(_TraceReadBudget, "container", container)
    monkeypatch.setattr(_MobileCommitted, "model_dump", dumped_mobile)
    monkeypatch.setattr(_Event, "model_dump", dumped_event)
    monkeypatch.setattr(_Event, "model_validate_json", classmethod(decoded))
    monkeypatch.setattr(pricing, "_encoded", encoded)
    return seen


@pytest.mark.parametrize("imported", [False, True], ids=["no-data", "imported"])
@pytest.mark.parametrize("suffix", ["ascii", '😀/escaped-"-\\'])
def test_each_actual_dump_has_independent_full_tree_reservation(
    monkeypatch, imported, suffix
):
    captured, kwargs, budget = _local_inputs(monkeypatch, suffix, imported)
    seen = _observe(monkeypatch, budget)
    assert pricing._preprice_terminal(captured, **kwargs) is None
    assert seen["mobile_dumps"] == 1
    first, second = seen["event_dumps"]
    assert tuple(
        target["schema_version"] for target in first["evidence"]["targets"]
    ) == (101, 18, 34)
    for stale_version in (87, 88, 89, 90, 91, 92):
        stale = {
            **first["evidence"],
            "targets": [
                {**target, "schema_version": stale_version} if index == 0 else target
                for index, target in enumerate(first["evidence"]["targets"])
            ],
        }
        with pytest.raises(ValueError):
            _MobileCommitted.model_validate(stale)
    # An import finished before queued agents (runs schema 33) still reads back.
    earlier = _MobileCommitted.model_validate(
        {
            **first["evidence"],
            "targets": [
                {**target, "schema_version": version}
                for target, version in zip(
                    first["evidence"]["targets"], (101, 16, 33), strict=True
                )
            ],
        }
    )
    assert (
        tuple(row.schema_version for row in earlier.targets)
        in _MOBILE_RECORDED_VERSIONS
    )
    assert first == second and first is not second
    assert first["evidence"] is not second["evidence"]
    raw, decoded = seen["roundtrips"][0]
    assert (
        raw
        == seen["encoded"][0]
        == json.dumps(first, sort_keys=True, separators=(",", ":")).encode()
    )
    assert decoded == first
    terminal = [row for row in seen["trees"] if row[0] == "terminal"]
    assert [row[1] for row in terminal] == [8, 1, 1, 4]
    assert terminal[1][2] == terminal[2][2] > 0
    event = [row for row in seen["trees"] if row[0] == "event"]
    assert event[0][2] == event[1][2] > terminal[1][2]
    # Two complete reservations include two container/scalar sets, not only text.
    check = _TraceReadBudget()
    before = check._remaining
    check.value(terminal[1][3], text_copies=2)
    assert terminal[1][2] + terminal[2][2] > before - check._remaining
    assert budget._parent is None and 0 < budget._remaining < 16 * 1024**2


@pytest.mark.parametrize(
    "stage", [("terminal", 2), ("terminal", 3), "view", ("event", 1), ("event", 2)]
)
def test_capacity_refuses_before_unpaid_tree_or_dump(monkeypatch, stage):
    captured, kwargs, budget = _local_inputs(monkeypatch, "capacity", True)
    seen = _observe(monkeypatch, budget, fail=stage)
    with pytest.raises(_TraceReadLimit, match="mobile_trace_input_limit"):
        pricing._preprice_terminal(captured, **kwargs)
    assert seen["mobile_dumps"] == (
        0 if stage in (("terminal", 2), ("terminal", 3)) else 1
    )
    assert seen["event_dumps"] == seen["encoded"] == seen["roundtrips"] == []
    assert budget._remaining == 0


def test_native_path_validation_and_record_limit_remain(monkeypatch):
    captured, kwargs, budget = _local_inputs(monkeypatch, "../bad", False)
    with pytest.raises(ValueError, match="artifact_path_invalid"):
        pricing._preprice_terminal(captured, **kwargs)
    captured, kwargs, budget = _local_inputs(monkeypatch, "record-limit", False)
    seen = _observe(monkeypatch, budget)
    monkeypatch.setattr(pricing, "RECOVERY_RECORD_BYTES", 1)
    with pytest.raises(ValueError, match="journal_record_limit"):
        pricing._preprice_terminal(captured, **kwargs)
    assert len(seen["event_dumps"]) == 2 and len(seen["encoded"]) == 1
    assert seen["roundtrips"] == []


@pytest.mark.parametrize(
    ("versions", "accepted"),
    [
        ((101, 18, 34), True),
        # An import finished before Workspaces v17 or AgentRuns v34 still replays.
        ((101, 16, 34), True),
        ((101, 16, 33), True),
        ((101, 18, 33), False),
        ((101, 17, 34), False),
        ((101, 34, 34), False),
        ((18, 101, 34), False),
    ],
)
def test_replay_accepts_only_versions_an_import_could_have_recorded(
    monkeypatch, versions, accepted
):
    root = "/tmp/terminal-replay"
    claim = "/tmp/terminal-claim"
    witness = SimpleNamespace(
        path=root + "/db", inode=2, model_dump=lambda: {"path": root + "/db"}
    )
    targets = [
        SimpleNamespace(
            owner_id=owner, schema_version=version, witnesses=[witness], sidecars=[]
        )
        for owner, version in zip(_MOBILE_OWNERS, versions, strict=True)
    ]
    record = SimpleNamespace(evidence={"path": claim, "purpose": "canonical"})
    monkeypatch.setattr(journal, "_mobile_referenced", lambda *_: record)
    monkeypatch.setattr(journal, "_mobile_sidecar_state", lambda *_: {})
    monkeypatch.setattr(journal, "_validate_mobile_sidecars", lambda *_: None)
    prior = [
        SimpleNamespace(
            event="mobile_claim_intended",
            operation_id="replayed",
            evidence={"destination_identity": "b" * 64, "claim_path": claim},
        ),
        SimpleNamespace(event="mobile_source_empty", evidence={}),
    ]
    value = SimpleNamespace(
        kind="no_data",
        claim=None,
        prepared=SimpleNamespace(sequence=0),
        source_fingerprint="a" * 64,
        destination_identity="b" * 64,
        bootstrap=SimpleNamespace(path=root),
        pending=SimpleNamespace(
            path=root + "/pending-" + _key("replayed") + ".json", kind="file"
        ),
        targets=targets,
        owners=[],
        captures=[SimpleNamespace(purpose="canonical", verified=None)],
        history=None,
    )
    prepared = SimpleNamespace(
        source_fingerprint="a" * 64, bootstrap_root=root, targets=targets
    )

    def replay():
        _validate_mobile_committed(
            value, prior, prepared, {witness.path: witness.model_dump()}
        )

    if accepted:
        replay()
    else:
        with pytest.raises(ValueError, match="mobile_terminal_scope_invalid"):
            replay()


@pytest.mark.parametrize(("version", "accepted"), [(16, True), (18, True), (17, False)])
def test_the_recorded_target_model_keeps_finished_import_versions(version, accepted):
    row = {
        "owner_id": "db.workspaces",
        "schema_version": version,
        "witnesses": [],
        "sidecars": [],
    }
    try:
        _MobileTargetFinal.model_validate(row)
        errors = []
    except ValidationError as error:
        errors = error.errors()
    refused = any(item["loc"] == ("schema_version",) for item in errors)
    assert refused is not accepted


def _upgraded_workspaces(tmp_path, monkeypatch, live):
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

    path = tmp_path / "workspaces.sqlite"
    with monkeypatch.context() as imported:
        imported.setattr(WorkspaceDB, "_CURRENT_SCHEMA_VERSION", 16)
        with closing(WorkspaceDB(path)) as database:
            assert database.get_schema_version() == 16
    if live >= 18:
        with closing(WorkspaceDB(path)) as database:
            assert database.get_schema_version() == 18
    if live > 18:
        with closing(sqlite3.connect(path)) as raw, raw:
            raw.execute("INSERT INTO schema_version(version) VALUES (?)", (live,))
    return path


_UPGRADES = [
    (16, 16, True),
    (16, 18, True),
    (18, 18, True),
    (18, 16, False),
    (16, 19, False),
]


@pytest.mark.parametrize(("recorded", "live", "accepted"), _UPGRADES)
def test_mobile_chat_still_opens_after_a_finished_import_is_upgraded(
    tmp_path, monkeypatch, recorded, live, accepted
):
    from tldw_chatbook.Backup_Recovery import (
        mobile_consolidation_recovery,
        mobile_preview_budget,
        sqlite_validation,
    )
    from tldw_chatbook.DB import mobile_consolidation_receipts

    path = _upgraded_workspaces(tmp_path, monkeypatch, live)
    versions = dict(zip(_MOBILE_OWNERS, (101, recorded, 34), strict=True))
    read_version = sqlite_validation._version
    # Only the Workspaces owner is real here; the other two never changed version.
    monkeypatch.setattr(
        sqlite_validation,
        "_version",
        lambda connection, owner: read_version(connection, owner)
        if owner == "db.workspaces"
        else versions[owner],
    )
    monkeypatch.setattr(
        mobile_preview_budget, "_completion_observation", lambda *_: nullcontext()
    )
    monkeypatch.setattr(
        mobile_consolidation_recovery,
        "_open_completion_read",
        lambda opened: closing(sqlite3.connect(opened)),
    )
    monkeypatch.setattr(
        mobile_consolidation_receipts, "_read_owner_receipt", lambda *_: None
    )
    terminal = SimpleNamespace(
        kind="no_data",
        source_fingerprint="a" * 64,
        owners=[],
        targets=[
            SimpleNamespace(
                owner_id=owner,
                schema_version=version,
                witnesses=[SimpleNamespace(path=str(path))],
            )
            for owner, version in versions.items()
        ],
    )

    def verify():
        mobile_consolidation_recovery._verify_terminal_owners(
            None,
            SimpleNamespace(operation_id="finished"),
            terminal,
            SimpleNamespace(container=lambda *_: None),
            Event(),
        )

    if accepted:
        verify()
    else:
        with pytest.raises(ValueError, match="mobile_terminal_schema_changed"):
            verify()


@pytest.mark.parametrize(("recorded", "live", "accepted"), _UPGRADES)
def test_mobile_chat_still_opens_after_a_restored_import_is_upgraded(
    tmp_path, monkeypatch, recorded, live, accepted
):
    from tldw_chatbook.Backup_Recovery import (
        mobile_consolidation_recovery,
        mobile_restored_observer,
    )

    path = _upgraded_workspaces(tmp_path, monkeypatch, live)
    monkeypatch.setattr(
        mobile_consolidation_recovery,
        "_open_completion_read",
        lambda opened: closing(sqlite3.connect(opened)),
    )
    target = SimpleNamespace(
        owner_id="db.workspaces",
        schema_version=recorded,
        witnesses=[SimpleNamespace(path=str(path))],
    )

    def verify():
        mobile_restored_observer._verify_restored_schemas(
            [target], SimpleNamespace(container=lambda *_: None), Event()
        )

    if accepted:
        verify()
    else:
        with pytest.raises(ValueError, match="mobile_restored_schema_changed"):
            verify()
