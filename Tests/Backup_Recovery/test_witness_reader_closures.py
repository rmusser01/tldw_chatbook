"""Closure checks in the passive generation-witness reader."""

from tldw_chatbook.Backup_Recovery import generation_witnesses as witnesses


def test_reader_without_closure_does_no_cell_iteration(monkeypatch):
    iterations = []

    class EmptyCells(tuple):
        def __iter__(self):
            iterations.append(True)
            return super().__iter__()

    rows = witnesses._WITNESS_METADATA_READERS
    assert any(not row[-1] for row in rows)
    monitored = tuple(row if row[-1] else (*row[:-1], EmptyCells()) for row in rows)
    monkeypatch.setattr(witnesses, "_WITNESS_METADATA_READERS", monitored)

    assert witnesses._witness_metadata_current()
    assert not iterations


def test_reader_with_changed_closure_cell_is_declined(monkeypatch):
    assert witnesses._witness_metadata_current()
    cell, _ = next(row[-1][0] for row in witnesses._WITNESS_METADATA_READERS if row[-1])
    monkeypatch.setattr(cell, "cell_contents", object())
    assert not witnesses._witness_metadata_current()


def test_reader_with_changed_keyword_default_is_declined(monkeypatch):
    assert witnesses._witness_metadata_current()
    reader = next(row[3] for row in witnesses._WITNESS_METADATA_READERS if row[3].__kwdefaults__)
    defaults = reader.__kwdefaults__
    monkeypatch.setitem(defaults, next(iter(defaults)), object())
    assert not witnesses._witness_metadata_current()
