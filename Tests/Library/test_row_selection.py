from tldw_chatbook.Library.row_selection import RowSelection
from tldw_chatbook.Library.library_export_scope import ExportScope


def test_toggle_add_remove():
    s = RowSelection("media")
    s.toggle("1")
    s.toggle("2")
    assert s.is_selected("1") and s.count == 2
    s.toggle("1")
    assert not s.is_selected("1") and s.count == 1
    s.toggle("")  # empty id ignored
    assert s.count == 1


def test_select_all_and_clear():
    s = RowSelection("notes")
    s.select_all(["a", "b", "", "c"])  # empties skipped
    assert s.ids == frozenset({"a", "b", "c"})
    s.clear()
    assert s.count == 0


def test_reconcile_drops_absent_ids():
    s = RowSelection("conversations")
    s.select_all(["a", "b", "c"])
    s.reconcile(["b", "c", "d"])  # 'a' no longer rendered
    assert s.ids == frozenset({"b", "c"})


def test_export_scope_sorts_ids():
    s = RowSelection("media")
    s.select_all(["10", "2", "1"])
    assert s.export_scope() == ExportScope(kind="media", ids=("1", "10", "2"))


def test_selection_keeps_its_order_across_select_all_discard_and_toggle():
    """TASK-34000.32 (ADR-067 amendment): a Media basket runs bulk actions
    in selection order and drops ids it no longer holds.

    RED on d8e6e3b175: ``ordered_ids`` / ``discard_all`` do not exist.
    """
    s = RowSelection("media")
    for row_id in ("c", "a", "b"):
        s.toggle(row_id)
    assert s.ordered_ids == ("c", "a", "b")
    s.select_all(["a", "d", ""])
    assert s.ordered_ids == ("c", "a", "b", "d")
    s.discard_all(["a", "zz"])
    assert s.ordered_ids == ("c", "b", "d")
    s.toggle("c")
    assert s.ordered_ids == ("b", "d")
    assert s.ids == frozenset({"b", "d"})
    assert s.export_scope().ids == ("b", "d")
