"""Every refusal of the trace replacement lineage trigger, pinned (TASK-42130).

``console_trace_surface_replacements_lineage`` guards every row written to
``console_trace_surface_replacements``. TASK-42130 replaces how it decides
lineage, so this file pins what it refuses, case by case, against the schema
the database is built with. The file passes on the schema the trigger had
since v56, and must keep passing on any rewrite of it.

The trigger accepts a row only when all of these hold:

1. the row's segment exists;
2. its predecessor head exists;
3. its replacement node exists;
4. the predecessor head lies in the segment's lineage: in a root segment, the
   head is the segment's own; in a fork, the head is the fork's own and its
   chain passes the fork's inherited head, or it lies on the inherited chain;
5. the replacement node is the segment's own;
6. the replacement node is not the predecessor head;
7. the start node is on the predecessor head's chain;
8. the end node is on the predecessor head's chain;
9. the predecessor head is on the replacement node's chain.

Each case below breaks one of them, where that is possible, and is checked
twice: through the real INSERT with every other guard and foreign key in force
(the message the caller sees), and with only the lineage trigger left on the
table (so another guard firing first cannot hide a missing refusal). Condition
4 is never the only one broken: with conditions 5 and 9 it is implied, so its
cases also break 9. Each refused case is matched by an accepted one nearby,
so a trigger that refused everything fails too.

All rows are written through SQL with the schema's triggers and foreign keys
in force, so every state here is one the schema admits.
"""

from __future__ import annotations

import sqlite3

import pytest

from Tests.DB.trace_lineage_graph import (
    LINEAGE_REFUSAL,
    MISSING,
    OWNER_REFUSAL,
    Row,
    TraceGraph,
    build_forked_graph,
)


@pytest.fixture(scope="module")
def graph(tmp_path_factory) -> TraceGraph:
    db, built = build_forked_graph(tmp_path_factory.mktemp("lineage-refusals"))
    yield built
    db.close_connection()


#: Rows the trigger accepts: each sits next to refusals below.
ACCEPTED = {
    "root_range_below_head": Row("root", "r3", "r1", "r2", "r4"),
    "root_replacement_several_above_head": Row("root", "r1", "r0", "r1", "r5"),
    "root_range_is_the_head": Row("root", "r3", "r3", "r3", "r4"),
    "fork_head_on_inherited_chain": Row("child", "r2", "r0", "r2", "c3"),
    "fork_head_below_inherited_head": Row("child", "r1", "r0", "r1", "c3"),
    "fork_own_head_range_across_boundary": Row("child", "c4", "r1", "c3", "c5"),
    "fork_range_starts_at_inherited_head": Row("child", "c4", "r2", "c3", "c5"),
    "fork_of_fork_head_in_parent": Row("grand", "c4", "r0", "c4", "g5"),
    "fork_of_fork_own_head": Row("grand", "g5", "r1", "c3", "g6"),
    # The head two segments up: the fork's inherited chain must step from the
    # parent (c4) on to the grandparent (r2).
    "fork_of_fork_head_in_grandparent": Row("grand", "r1", "r0", "r1", "g5"),
    "fork_through_surfaceless_parent_head_in_grandparent": Row(
        "deep", "r3", "r0", "r3", "d4"
    ),
    "fork_through_surfaceless_parent_own_head": Row("deep", "d5", "r2", "d4", "d6"),
    "sibling_fork_range_in_parent": Row("sibling", "r4", "r3", "r4", "s5"),
    "spawned_segment_own_chain": Row("spawned", "p0", "p0", "p0", "p1"),
}


#: (row, the conditions it breaks, the message the caller sees).
REFUSED: dict[str, tuple[Row, str, str]] = {
    # 1. segment
    "segment_missing": (
        Row("missing-segment", "r3", "r1", "r2", "r4"),
        "1",
        OWNER_REFUSAL,
    ),
    # 2. predecessor head
    "head_missing": (
        Row("root", MISSING, "r1", "r2", "r4"),
        "2,7,8,9",
        LINEAGE_REFUSAL,
    ),
    # 3. replacement node
    "replacement_missing": (
        Row("root", "r3", "r1", "r2", MISSING),
        "3,9",
        LINEAGE_REFUSAL,
    ),
    # 4. predecessor head outside the segment's lineage (also breaks 9)
    "root_head_in_a_fork": (
        Row("root", "c4", "r1", "r2", "r5"),
        "4,9",
        LINEAGE_REFUSAL,
    ),
    "root_head_in_another_owner": (
        Row("root", "u1", "u0", "u0", "r4"),
        "4,9",
        LINEAGE_REFUSAL,
    ),
    "fork_head_in_parent_past_boundary": (
        Row("child", "r3", "r0", "r1", "c4"),
        "4,9",
        LINEAGE_REFUSAL,
    ),
    "fork_head_in_sibling_fork": (
        Row("child", "s5", "r0", "r1", "c5"),
        "4,9",
        LINEAGE_REFUSAL,
    ),
    "fork_of_fork_head_in_parent_past_boundary": (
        Row("grand", "c5", "r0", "c3", "g6"),
        "4,9",
        LINEAGE_REFUSAL,
    ),
    "fork_of_fork_head_in_grandparent_past_boundary": (
        Row("grand", "r3", "r0", "r1", "g5"),
        "4,9",
        LINEAGE_REFUSAL,
    ),
    "fork_through_surfaceless_parent_head_past_boundary": (
        Row("deep", "r4", "r0", "r1", "d6"),
        "4,9",
        LINEAGE_REFUSAL,
    ),
    "spawned_head_in_owner_root": (
        Row("spawned", "r1", "r0", "r0", "p1"),
        "4,9",
        LINEAGE_REFUSAL,
    ),
    # 5. replacement node not the segment's own
    "root_replacement_in_a_fork": (
        Row("root", "r1", "r0", "r1", "c3"),
        "5",
        LINEAGE_REFUSAL,
    ),
    "fork_replacement_in_parent": (
        Row("child", "r1", "r0", "r1", "r2"),
        "5",
        LINEAGE_REFUSAL,
    ),
    "fork_replacement_in_its_fork": (
        Row("child", "c4", "r0", "c3", "g5"),
        "5",
        LINEAGE_REFUSAL,
    ),
    "spawned_replacement_elsewhere": (
        Row("root", "r0", "r0", "r0", "p1"),
        "5,9",
        LINEAGE_REFUSAL,
    ),
    # 6. replacement node is the predecessor head
    "replacement_is_head": (Row("root", "r3", "r1", "r2", "r3"), "6", LINEAGE_REFUSAL),
    "fork_replacement_is_head": (
        Row("child", "c4", "r1", "c3", "c4"),
        "6",
        LINEAGE_REFUSAL,
    ),
    # 7. start node off the head's chain
    "start_above_head": (Row("root", "r3", "r4", "r2", "r5"), "7", LINEAGE_REFUSAL),
    "start_missing": (Row("root", "r3", MISSING, "r2", "r4"), "7", LINEAGE_REFUSAL),
    "start_in_a_fork_of_the_head": (
        Row("root", "r3", "c3", "r2", "r4"),
        "7",
        LINEAGE_REFUSAL,
    ),
    "start_in_another_owner": (
        Row("root", "r3", "u0", "r2", "r4"),
        "7",
        LINEAGE_REFUSAL,
    ),
    "fork_start_in_parent_past_boundary": (
        Row("child", "c4", "r3", "c3", "c5"),
        "7",
        LINEAGE_REFUSAL,
    ),
    "fork_start_in_sibling_fork": (
        Row("child", "c4", "s5", "c3", "c5"),
        "7",
        LINEAGE_REFUSAL,
    ),
    "fork_start_own_node_head_inherited": (
        Row("child", "r2", "c3", "r2", "c3"),
        "7",
        LINEAGE_REFUSAL,
    ),
    "fork_start_above_own_head": (
        Row("child", "c3", "c4", "c3", "c5"),
        "7",
        LINEAGE_REFUSAL,
    ),
    "fork_of_fork_start_past_both_boundaries": (
        Row("grand", "g5", "c5", "c3", "g6"),
        "7",
        LINEAGE_REFUSAL,
    ),
    "fork_through_surfaceless_parent_start_past_boundary": (
        Row("deep", "d5", "r4", "d4", "d6"),
        "7",
        LINEAGE_REFUSAL,
    ),
    "spawned_start_in_owner_root": (
        Row("spawned", "p0", "r0", "p0", "p1"),
        "7",
        LINEAGE_REFUSAL,
    ),
    # 8. end node off the head's chain
    "end_above_head": (Row("root", "r3", "r1", "r4", "r5"), "8", LINEAGE_REFUSAL),
    "end_missing": (Row("root", "r3", "r1", MISSING, "r4"), "8", LINEAGE_REFUSAL),
    "end_in_a_fork_of_the_head": (
        Row("root", "r3", "r1", "c3", "r4"),
        "8",
        LINEAGE_REFUSAL,
    ),
    "end_in_another_owner": (Row("root", "r3", "r1", "u1", "r4"), "8", LINEAGE_REFUSAL),
    "fork_end_in_parent_past_boundary": (
        Row("child", "c4", "r1", "r3", "c5"),
        "8",
        LINEAGE_REFUSAL,
    ),
    "fork_end_in_sibling_fork": (
        Row("child", "c4", "r1", "s5", "c5"),
        "8",
        LINEAGE_REFUSAL,
    ),
    "fork_of_fork_end_past_both_boundaries": (
        Row("grand", "g5", "r1", "c5", "g6"),
        "8",
        LINEAGE_REFUSAL,
    ),
    "fork_through_surfaceless_parent_end_past_boundary": (
        Row("deep", "d5", "r1", "r4", "d6"),
        "8",
        LINEAGE_REFUSAL,
    ),
    # 9. predecessor head off the replacement node's chain
    "replacement_below_head": (
        Row("root", "r3", "r1", "r2", "r2"),
        "9",
        LINEAGE_REFUSAL,
    ),
    "fork_replacement_below_own_head": (
        Row("child", "c4", "r1", "c3", "c3"),
        "9",
        LINEAGE_REFUSAL,
    ),
    "fork_through_surfaceless_parent_replacement_below_head": (
        Row("deep", "d5", "r1", "d4", "d4"),
        "9",
        LINEAGE_REFUSAL,
    ),
}


@pytest.mark.parametrize("name", sorted(ACCEPTED))
def test_lineage_trigger_accepts(graph: TraceGraph, name: str) -> None:
    row = ACCEPTED[name]
    assert graph.insert(row, lineage_only=False) is None
    assert graph.insert(row, lineage_only=True) is None


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_lineage_trigger_refuses(graph: TraceGraph, name: str) -> None:
    row, _broken, message = REFUSED[name]
    assert graph.insert(row, lineage_only=False) == message
    assert graph.insert(row, lineage_only=True) == LINEAGE_REFUSAL


def test_every_condition_has_a_refusal_and_an_accepted_neighbour() -> None:
    broken = {
        condition
        for _row, conditions, _message in REFUSED.values()
        for condition in conditions.split(",")
    }
    assert broken == {str(condition) for condition in range(1, 10)}
    alone = {conditions for _row, conditions, _message in REFUSED.values()}
    # 5, 6, 7, 8 and 9 each have a case that breaks only that condition.
    assert {"5", "6", "7", "8", "9"} <= alone


def test_a_wrong_stored_sequence_is_still_refused_by_the_foreign_key(
    graph: TraceGraph,
) -> None:
    """The trigger reads node identities; the stored sequences are the FK's."""

    connection = graph.connection
    connection.execute("SAVEPOINT lineage_probe")
    try:
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            connection.execute(
                """INSERT INTO console_trace_surface_replacements(
                       replacement_id, segment_id, predecessor_head_id,
                       start_node_id, start_sequence, end_node_id, end_sequence,
                       replacement_node_id)
                   VALUES ('replacement-probe', 'root', ?, ?, 0, ?, 2, ?)""",
                (graph.id("r3"), graph.id("r1"), graph.id("r2"), graph.id("r4")),
            )
    finally:
        connection.execute("ROLLBACK TO lineage_probe")
        connection.execute("RELEASE lineage_probe")
