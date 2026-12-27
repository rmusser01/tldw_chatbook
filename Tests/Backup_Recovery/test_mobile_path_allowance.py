"""The private 16 MiB allowance must not refuse a profile for where it sits.

TASK-48534: a path's whole text was charged once per folder level, and again for
every root it was compared with, although each parent string is short-lived. The
same journal was charged on every re-read, and each hashed file paid for its own
buffer, although the earlier one was already freed.
"""

import tracemalloc
from pathlib import Path
from threading import Event

import pytest

from Tests.Backup_Recovery.test_mobile_safety_parent_groups import local_members
from tldw_chatbook.Backup_Recovery.admission import _price_paths
from tldw_chatbook.Backup_Recovery.limits import _TraceReadLimit
from tldw_chatbook.Backup_Recovery.storage_admission import (
    _CaptureFileDescriptors,
    _digest_recovery_file,
)
from tldw_chatbook.Chat.console_trace_read_budget import (
    _mobile_operation_budgets,
    _TraceReadBudget,
)


def _spent(work):
    budget = _TraceReadBudget()
    before = budget._remaining
    work(budget)
    return before - budget._remaining


@pytest.mark.parametrize(("length", "writes"), [(60, 200), (200, 100)])
def test_three_safety_checks_fit_one_allowance(tmp_path, monkeypatch, length, writes):
    """One rollback checks its safety members three times on one allowance."""
    base = tmp_path
    while len(str(base)) < length:
        base /= "nested-dir"
    base.mkdir(parents=True, exist_ok=True)
    budget = _TraceReadBudget()
    with local_members(base, monkeypatch) as case:
        case.plan.restore = tuple(
            (str(index), base / "outside" / f"{index}.bin") for index in range(writes)
        )
        for _ in range(3):
            assert (
                case.module._mobile_safety_members(
                    case.plan,
                    case.journal,
                    case.parent,
                    case.prepared,
                    case.receipt,
                    case.session,
                    case.archive,
                    case.original,
                    budget,
                    Event(),
                )
                == case.members
            )


@pytest.mark.parametrize("name", ["a", "folder-name", "\U0001f600" * 60])
@pytest.mark.parametrize("depth", [1, 12, 60])
@pytest.mark.parametrize("kind", [Path, str])
def test_path_price_covers_a_held_ancestor_chain(kind, name, depth):
    """Never below what parsing, resolving and keeping every parent allocates."""
    raw = "/" + "/".join([name] * depth)

    def walk():
        path = Path(raw)
        parents = tuple(path.parents)
        return path, parents, [str(parent) for parent in parents], path.resolve()

    walk()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        held = walk()
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    assert held
    assert _spent(lambda budget: _price_paths((kind(raw),), budget)) >= peak


@pytest.mark.parametrize("kind", [Path, str])
def test_path_price_still_refuses_oversized_input(kind):
    deep = kind("/" + "/".join(["x" * 200] * 400))
    with pytest.raises(_TraceReadLimit):
        _price_paths((deep,), _TraceReadBudget())
    ordinary = kind("/Users/someone/profiles/work/chat.sqlite")
    with pytest.raises(_TraceReadLimit):
        _price_paths((ordinary,) * 20_000, _TraceReadBudget())


def test_repeated_work_is_paid_once_at_its_largest_price():
    aggregate, native = _mobile_operation_budgets()
    before = aggregate._remaining, native._remaining

    def run(work, amount):
        with native.reusing(work):
            native.reserve(amount)

    for amount in (400, 1000, 700, 1000):
        run("same work", amount)
    run("other work", 50)
    assert before[0] - aggregate._remaining == 1050
    assert before[1] - native._remaining == 1050
    # A repeat fits inside its paid price; only growth needs more.
    native.reserve(native._remaining)
    run("same work", 1000)
    with pytest.raises(_TraceReadLimit):
        run("same work", 1001)
    with pytest.raises(_TraceReadLimit):
        run("new work", 1)
    assert native._remaining == 0


def test_rereading_an_unchanged_journal_is_charged_once(tmp_path, monkeypatch):
    from tldw_chatbook.Backup_Recovery import journal as module
    from tldw_chatbook.Backup_Recovery import mobile_lineage

    control = tmp_path / "control"
    control.mkdir(mode=0o700)
    journal = module.Journal(control, "allowance")
    rows = {f"field-{index}": "x" * 100 for index in range(200)}
    # Real files, custody and pricing; only the event schema is stubbed.
    with journal._locked(exclusive=True) as parent:
        descriptor = module.os.open(
            "000000.json",
            module.os.O_WRONLY | module.os.O_CREAT,
            0o600,
            dir_fd=parent,
        )
        with open(descriptor, "w", encoding="utf-8") as stream:
            module.json.dump({"version": 1, "evidence": rows}, stream)
    monkeypatch.setattr(
        module, "parse_event_records", lambda _, members: [row for _, row in members]
    )
    monkeypatch.setattr(mobile_lineage, "_validate_local_claim", lambda *_: None)

    def spent(reads):
        budget, custody = _TraceReadBudget(), _CaptureFileDescriptors(None)
        before = budget._remaining
        try:
            for _ in range(reads):
                with journal._locked(exclusive=False, _custody=custody) as parent:
                    journal._records(parent, _budget=budget, _custody=custody)
        finally:
            custody.retire()
        return before - budget._remaining

    once = spent(1)
    assert once > 100_000
    assert spent(3) == once

    def read(budget):
        custody = _CaptureFileDescriptors(None)
        try:
            with journal._locked(exclusive=False, _custody=custody) as parent:
                return journal._records(parent, _budget=budget, _custody=custody)
        finally:
            custody.retire()

    # Its price also covers two record lists held together, as the final
    # unchanged check of a restored profile does.
    read(_TraceReadBudget())
    tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        held = read(_TraceReadBudget()), read(_TraceReadBudget())
        peak = tracemalloc.get_traced_memory()[1] - start
    finally:
        tracemalloc.stop()
    assert held[0] == held[1] and peak < once


def test_hashing_many_files_pays_for_one_buffer(tmp_path):
    files = []
    for index in range(20):
        path = tmp_path / f"{index}.bin"
        path.write_bytes(bytes([index]) * 70_000)
        path.chmod(0o600)
        files.append(path)

    def hashed(count):
        def work(budget):
            for path in files[:count]:
                _digest_recovery_file(
                    "eval.definitions", path, max_bytes=70_000, _read_budget=budget
                )

        return _spent(work)

    assert hashed(20) - hashed(1) < 19 * 16_384
