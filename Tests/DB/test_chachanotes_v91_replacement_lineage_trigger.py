"""ChaChaNotes v89 -> v90: replacement lineage from stored sequences (TASK-42130).

Since v56, ``console_trace_surface_replacements_lineage`` decided whether a
node is on another node's predecessor chain by walking that chain to the
segment root, so every replacement row cost time in proportion to the
segment's stored depth. v90 decides the same question from the stored
segment and sequence, which the node triggers already fix (see the v90
script's header). These tests pin that the v90 trigger:

- decides every candidate row as the v56 trigger did, on a fixed forked graph
  (every combination) and on 60 seeded generated fork forests;
- costs the same VM work at any stored depth, where v56's grew with it;
- reaches an existing database through the migration, with its trace rows
  unchanged, its chained replacement still read back, and new chains bound.

The refusal pins themselves are in
``test_console_trace_replacement_lineage_refusals.py``.
"""

from __future__ import annotations

import itertools
import random
import sqlite3
from pathlib import Path

import pytest

from Tests.ChaChaNotesDB.historical_bootstrap import chachanotes_db_at_version
from Tests.DB.test_console_trace_replacement_lineage_refusals import (
    ACCEPTED,
    REFUSED,
)
from Tests.DB.trace_lineage_graph import (
    LINEAGE_REFUSAL,
    LINEAGE_TRIGGER,
    MIGRATIONS,
    MISSING,
    OWNER_GUARD,
    OWNER_REFUSAL,
    Row,
    TraceGraph,
    build_forked_graph,
    populate_forked_graph,
    trigger_predicate,
    trigger_statement,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

V56_SCRIPT = (
    MIGRATIONS / "chachanotes_v55_to_v56_console_semantic_trace.sql"
).read_text(encoding="utf-8")
V87_SCRIPT = (
    MIGRATIONS / "chachanotes_v86_to_v87_console_trace_child_segments.sql"
).read_text(encoding="utf-8")
V91_SCRIPT = (
    MIGRATIONS / "chachanotes_v90_to_v91_replacement_lineage_by_sequence.sql"
).read_text(encoding="utf-8")
V56_PREDICATE = trigger_predicate(trigger_statement(V56_SCRIPT, LINEAGE_TRIGGER))


def _live_trigger(connection: sqlite3.Connection, name: str) -> str:
    (sql,) = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = ?", (name,)
    ).fetchone()
    return sql


@pytest.fixture(scope="module")
def forked(tmp_path_factory):
    db, graph = build_forked_graph(tmp_path_factory.mktemp("v91-lineage"))
    yield graph
    db.close_connection()


def test_v91_installs_the_scripted_trigger_and_keeps_the_owner_guard_first(forked):
    connection = forked.connection
    assert CharactersRAGDB._CURRENT_SCHEMA_VERSION >= 91
    assert _live_trigger(connection, LINEAGE_TRIGGER) == trigger_statement(
        V91_SCRIPT, LINEAGE_TRIGGER
    )
    # Recreated byte for byte, after the lineage trigger, so it fires first.
    assert (
        _live_trigger(connection, OWNER_GUARD)
        == trigger_statement(V87_SCRIPT, OWNER_GUARD)
        == trigger_statement(V91_SCRIPT, OWNER_GUARD)
    )
    assert "WITH RECURSIVE" in trigger_statement(V91_SCRIPT, LINEAGE_TRIGGER)
    assert "predecessor_node_id" not in trigger_statement(V91_SCRIPT, LINEAGE_TRIGGER)
    # A row both triggers refuse reports the owner guard, as on v90.
    assert forked.insert(
        Row("missing-segment", "r3", "r1", "r2", "r4"), lineage_only=False
    ) == (OWNER_REFUSAL)


def test_the_node_invariants_v90_reads_lineage_by_are_enforced(forked):
    """v90 trusts each chain's shape to the node guards; pin that they hold it.

    A node's chain is its own segment's nodes at or below its sequence, then
    its segment's inherited head's chain, only while all of these refusals
    stand. Weakening any of them would also need the lineage trigger revisited.
    """

    connection = forked.connection
    insert = """INSERT INTO console_trace_surface_nodes(
        node_id, segment_id, sequence, predecessor_node_id, component_kind,
        reference_kind, omission_reason_code)
      VALUES (?, ?, ?, ?, 'message', 'omission', 'lineage_probe')"""

    def refused(sql: str, parameters: tuple, match: str) -> None:
        connection.execute("SAVEPOINT invariant_probe")
        try:
            with pytest.raises(sqlite3.IntegrityError, match=match):
                connection.execute(sql, parameters)
        finally:
            connection.execute("ROLLBACK TO invariant_probe")
            connection.execute("RELEASE invariant_probe")

    # One node per segment sequence.
    refused(insert, ("node-dup", "root", 3, forked.id("r2")), "UNIQUE")
    # A predecessor sits at sequence - 1 ...
    refused(insert, ("node-skip", "root", 7, forked.id("r4")), "contiguous")
    # ... in the node's own segment, or is the fork's inherited head.
    refused(insert, ("node-cross", "child", 6, forked.id("s5")), "contiguous")
    refused(insert, ("node-past-boundary", "child", 4, forked.id("r3")), "contiguous")
    # Only a root-less segment's sequence 0 has no predecessor.
    refused(insert, ("node-orphan", "root", 6, None), "contiguous")
    refused(insert, ("node-fork-orphan", "child", 0, None), "contiguous")
    # Every predecessor reference resolves.
    refused(insert, ("node-dangling", "root", 6, "node-gone"), "contiguous")
    assert tuple(connection.execute("PRAGMA foreign_keys").fetchone()) == (1,)
    # Nodes and segments never change, and only trace GC deletes nodes.
    refused(
        "UPDATE console_trace_surface_nodes SET sequence = 9 WHERE node_id = ?",
        (forked.id("r5"),),
        "append-only",
    )
    refused(
        "UPDATE console_trace_surface_nodes SET predecessor_node_id = ? WHERE node_id = ?",
        (forked.id("r1"), forked.id("r3")),
        "append-only",
    )
    refused(
        "UPDATE console_trace_segments SET inherited_surface_head_id = ? "
        "WHERE segment_id = 'child'",
        (forked.id("r1"),),
        "append-only",
    )
    refused(
        "DELETE FROM console_trace_surface_nodes WHERE node_id = ?",
        (forked.id("r5"),),
        "GC deletion",
    )


#: Hand-built files whose inherited heads form a cycle, one per lineage CTE:
#: (segments as (id, parent, inherited head), nodes as (id, segment,
#: sequence), the row as (segment, head, start, end, replacement)).
CYCLIC_FILES = {
    # Two forks whose inherited heads are each other's nodes at one sequence.
    # The range start is another root's node, so no condition can succeed
    # early and skip the rest of predecessor_lineage.
    "predecessor_lineage": (
        [("cycle-a", "cycle-b", "node-b"), ("cycle-b", "cycle-a", "node-a")],
        [
            ("node-a", "cycle-a", 5),
            ("node-b", "cycle-b", 5),
            ("node-c", "cycle-a", 6),
            ("node-x", "other", 0),
        ],
        ("cycle-a", "node-a", "node-x", "node-a", "node-c"),
    ),
    # The row's segment inherits node-b (seq 4) from a b <-> d loop that
    # descends 4, 3, 2 and then climbs back to 3. The head lies below that
    # inherited head, so check 4 scans the whole inherited_lineage.
    "inherited_lineage": (
        [
            ("s", "cycle-b", "node-b"),
            ("cycle-b", "cycle-d", "node-d"),
            ("cycle-d", "cycle-b", "node-b2"),
        ],
        [
            ("node-b", "cycle-b", 4),
            ("node-b2", "cycle-b", 2),
            ("node-d", "cycle-d", 3),
            ("node-p", "s", 3),
            ("node-r", "s", 6),
        ],
        ("s", "node-p", "node-p", "node-p", "node-r"),
    ),
    # The same loop under the row's segment, with the replacement node below
    # the head, so check 9 scans the whole replacement_lineage.
    "replacement_lineage": (
        [
            ("cycle-a", "cycle-b", "node-b"),
            ("cycle-b", "cycle-d", "node-d"),
            ("cycle-d", "cycle-b", "node-b2"),
        ],
        [
            ("node-a", "cycle-a", 5),
            ("node-b", "cycle-b", 4),
            ("node-b2", "cycle-b", 2),
            ("node-d", "cycle-d", 3),
            ("node-r", "cycle-a", 1),
        ],
        ("cycle-a", "node-a", "node-a", "node-a", "node-r"),
    ),
}


@pytest.mark.parametrize("lineage", sorted(CYCLIC_FILES))
def test_v90_ends_on_a_file_with_cyclic_inherited_heads(tmp_path, lineage):
    """Each lineage step must reach a lower sequence, so a damaged file ends.

    No admitted state has a cycle: a fork's inherited head lies in its
    parent's lineage and predates the fork. These files are hand-built with
    the node and segment guards dropped and foreign keys off, one per
    recursive CTE (``predecessor_lineage``, ``inherited_lineage``,
    ``replacement_lineage``). The row is refused within a VM step cap.
    Without that CTE's ``head.sequence < level.through_sequence`` guard its
    recursion never ends, and the cap fails the test (``interrupted``)
    instead of hanging it.
    """

    segments, nodes, row = CYCLIC_FILES[lineage]
    path = tmp_path / "cyclic.sqlite"
    CharactersRAGDB(str(path), "v90-cyclic").close_connection()
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys = OFF")
        guards = [
            name
            for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name IN "
                "('console_trace_segments', 'console_trace_surface_nodes', "
                "'console_trace_surface_replacements') AND name <> ?",
                (LINEAGE_TRIGGER,),
            )
        ]
        assert OWNER_GUARD in guards
        for name in guards:
            connection.execute(f"DROP TRIGGER {name}")
        connection.execute(
            "INSERT INTO console_trace_segments(segment_id) VALUES ('other')"
        )
        connection.executemany(
            """INSERT INTO console_trace_segments(
                   segment_id, parent_segment_id, inherited_through_sequence,
                   inherited_surface_head_id)
               VALUES (?, ?, 0, ?)""",
            segments,
        )
        connection.executemany(
            """INSERT INTO console_trace_surface_nodes(
                   node_id, segment_id, sequence, predecessor_node_id,
                   component_kind, reference_kind, omission_reason_code)
               VALUES (?, ?, ?, NULL, 'message', 'omission', 'lineage_probe')""",
            nodes,
        )
        sequences = {node_id: sequence for node_id, _segment, sequence in nodes}
        segment, head, start, end, replacement = row
        steps = 0

        def count() -> int:
            nonlocal steps
            steps += 1
            return int(steps > 200_000)  # nonzero interrupts the statement

        connection.set_progress_handler(count, 1)
        try:
            with pytest.raises(sqlite3.IntegrityError, match=LINEAGE_REFUSAL):
                connection.execute(
                    _INSERT,
                    {
                        "replacement_id": "cyclic-probe",
                        "segment_id": segment,
                        "predecessor_head_id": head,
                        "start_node_id": start,
                        "start_sequence": sequences[start],
                        "end_node_id": end,
                        "end_sequence": sequences[end],
                        "replacement_node_id": replacement,
                    },
                )
        finally:
            connection.set_progress_handler(None, 0)
        assert steps < 5_000, steps
    finally:
        connection.close()


def test_v90_decides_every_row_of_the_forked_graph_as_v56_did(forked):
    """Every segment x head x replacement x range node, plus split ranges."""

    connection = forked.connection
    live = trigger_predicate(_live_trigger(connection, LINEAGE_TRIGGER))
    segments = [*forked.events, "missing-segment"]
    nodes = [*forked.nodes, MISSING]
    decided = {True: 0, False: 0}
    for segment, head, replacement, node in itertools.product(
        segments, nodes, nodes, nodes
    ):
        row = Row(segment, head, node, node, replacement)
        refused = forked.refuses(V56_PREDICATE, row)
        assert forked.refuses(live, row) is refused, row
        decided[refused] += 1
    # Ranges whose start and end differ, over every head and range pair, with
    # a replacement that admits the head where one exists.
    for head, start, end in itertools.product(nodes, nodes, nodes):
        for segment in segments:
            row = Row(segment, head, start, end, _child_of(forked, head))
            refused = forked.refuses(V56_PREDICATE, row)
            assert forked.refuses(live, row) is refused, row
            decided[refused] += 1
    # Both outcomes occur; the counts are this graph's, so a change to the
    # graph that thins either one shows here.
    assert decided == {False: 360, True: 143_640}, decided


def _child_of(graph: TraceGraph, head: str) -> str:
    """A node whose predecessor is ``head``, or ``head`` itself."""

    if head not in graph.nodes:
        return head
    head_id = graph.id(head)
    row = graph.connection.execute(
        "SELECT node_id FROM console_trace_surface_nodes WHERE predecessor_node_id = ? "
        "ORDER BY node_id LIMIT 1",
        (head_id,),
    ).fetchone()
    if row is None:
        return head
    return next(name for name, (node_id, _) in graph.nodes.items() if node_id == row[0])


def _fork_forest(rng: random.Random) -> list[tuple[str, int, int]]:
    """Operations that grow one owner's root, its forks and a spawned segment.

    A seeded generator rather than Hypothesis: the architecture-guards lane
    that runs this file installs no Hypothesis.
    """

    operations = []
    segments = 1
    for _ in range(rng.randint(4, 28)):
        kind = rng.choice(["append", "append", "append", "fork", "turn"])
        operations.append((kind, rng.randint(0, segments - 1), rng.randint(0, 50)))
        if kind == "fork":
            segments += 1
    return operations


@pytest.fixture(scope="module")
def forest_db(tmp_path_factory):
    db = CharactersRAGDB(
        tmp_path_factory.mktemp("v90-forest") / "forest.sqlite", "v90-forest"
    )
    yield db
    db.close_connection()


@pytest.mark.parametrize("seed", range(60))
def test_v90_decides_generated_fork_forests_as_v56_did(forest_db, seed):
    """Forks at any event boundary, including ones with no surface of their own."""

    rng = random.Random(seed)
    graph = TraceGraph(forest_db, prefix=f"forest{seed}-")
    live = trigger_predicate(_live_trigger(graph.connection, LINEAGE_TRIGGER))
    _grow(graph, _fork_forest(rng))
    segments = [*graph.events, "missing-segment"]
    nodes = [*graph.nodes, MISSING, "node-forest-foreign"]
    for _ in range(300):
        head = rng.choice(nodes)
        row = Row(
            rng.choice(segments),
            head,
            rng.choice(nodes),
            rng.choice(nodes),
            _child_of(graph, head) if rng.random() < 0.5 else rng.choice(nodes),
        )
        assert graph.refuses(live, row) is graph.refuses(V56_PREDICATE, row), row


def _grow(graph: TraceGraph, operations) -> None:
    """Apply generated operations the way the runtime grows a trace.

    Each segment keeps a tail (its newest node, else its inherited head) and
    the surface head at each of its event boundaries, which is what a fork at
    that boundary inherits.
    """

    graph.root("s0", owner="owner")
    tails: dict[str, str | None] = {"s0": None}
    heads: dict[str, list[str | None]] = {"s0": []}
    order = ["s0"]
    counter = itertools.count()
    for kind, target, pick in operations:
        segment = order[target % len(order)]
        if kind == "append":
            name = f"n{next(counter)}"
            graph.append(segment, name, after=tails[segment])
            tails[segment] = name
            heads[segment].append(name)
        elif kind == "turn":
            graph.turn_boundary(segment)
            heads[segment].append(tails[segment])
        else:
            boundaries = heads[segment]
            if not boundaries:
                continue
            boundary = pick % len(boundaries)
            inherited = boundaries[boundary]
            if inherited is None:
                continue
            child = f"s{len(order)}"
            graph.fork(child, parent=segment, through_event=boundary, head=inherited)
            tails[child] = inherited
            heads[child] = []
            order.append(child)
    graph.spawned("spawned", owner="owner", run="run")
    graph.append("spawned", f"n{next(counter)}", after=None)


def _vm_steps(connection: sqlite3.Connection, statement: str, parameters) -> int:
    """VM instructions one statement executes, its triggers included."""

    steps = 0

    def count() -> int:
        nonlocal steps
        steps += 1
        return 0

    connection.execute("SAVEPOINT vm_steps")
    connection.set_progress_handler(count, 1)
    try:
        connection.execute(statement, parameters)
    finally:
        connection.set_progress_handler(None, 0)
        connection.execute("ROLLBACK TO vm_steps")
        connection.execute("RELEASE vm_steps")
    return steps


_INSERT = """INSERT INTO console_trace_surface_replacements(
    replacement_id, segment_id, predecessor_head_id, start_node_id,
    start_sequence, end_node_id, end_sequence, replacement_node_id)
  VALUES (:replacement_id, :segment_id, :predecessor_head_id, :start_node_id,
          :start_sequence, :end_node_id, :end_sequence, :replacement_node_id)"""


def _deep_chain_cost(
    db: CharactersRAGDB, prefix: str, depth: int, *, fork: bool
) -> int:
    """VM steps of one replacement over the oldest rows of a ``depth``-deep chain.

    With ``fork``, the chain is split across a root and two nested forks, so
    the range lies two segments up from the replacement.
    """

    graph = TraceGraph(db, prefix=prefix)
    graph.root("root", owner="owner")
    names = [f"x{index}" for index in range(depth)]
    segment = "root"
    previous = None
    for index, name in enumerate(names):
        if fork and index in (depth // 3, 2 * depth // 3):
            child = f"fork{index}"
            graph.fork(
                child,
                parent=segment,
                through_event=graph.events[segment] - 1,
                head=previous,
            )
            segment = child
        graph.append(segment, name, after=previous)
        previous = name
    graph.append(segment, "above", after=previous)
    return _vm_steps(
        graph.connection,
        _INSERT,
        graph.parameters(Row(segment, names[-1], names[1], names[2], "above")),
    )


@pytest.mark.parametrize("fork", [False, True], ids=["root", "nested-forks"])
def test_a_replacement_row_costs_the_same_at_any_stored_depth(tmp_path, fork):
    """AC#2: one row's trigger work no longer grows with the segment's depth.

    VM instructions, counted with SQLite's progress handler, are a
    machine-independent measure. Measured 2026-11-28 (SQLite 3.49.1): the
    v56 trigger ran 2,166 steps at depth 64 and 119,071 at depth 4,096 in the
    root shape (2,327 and 124,608 across nested forks); v90 runs 374 and 329
    (543 and 498).
    """

    db = CharactersRAGDB(tmp_path / "depth.sqlite", "v90-depth")
    try:
        shallow = _deep_chain_cost(db, "shallow-", 64, fork=fork)
        deep = _deep_chain_cost(db, "deep-", 4096, fork=fork)
    finally:
        db.close_connection()
    assert deep <= shallow * 1.05, (shallow, deep)


def _trace_rows(connection: sqlite3.Connection) -> dict[str, list[tuple]]:
    tables = (
        "console_trace_segments",
        "console_trace_surface_nodes",
        "console_trace_surface_replacements",
        "console_trace_events",
        "console_trace_calls",
    )
    return {
        table: [
            tuple(row)
            for row in connection.execute(f"SELECT * FROM {table} ORDER BY rowid")
        ]
        for table in tables
    }


def test_a_v90_database_upgrades_with_its_trace_intact_and_chains_still_bind(
    tmp_path: Path, monkeypatch
):
    """AC#4: a real v90 file holding a chained replacement and a forked graph."""

    from Tests.Chat import test_console_trace_chained_replacement as chained
    from Tests.Chat import test_console_trace_rewritten_tail_planner as planner
    from tldw_chatbook.Chat import console_send_diagnostics
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

    monkeypatch.setattr(
        console_send_diagnostics, "record_send_stage", lambda *_args, **_kwargs: None
    )
    path = tmp_path / "v90.sqlite"
    with chachanotes_db_at_version(path, 90, client_id="v90-lineage") as db90:
        connection = db90.get_connection()
        assert _live_trigger(connection, LINEAGE_TRIGGER) == trigger_statement(
            V56_SCRIPT, LINEAGE_TRIGGER
        )
        named = populate_forked_graph(TraceGraph(db90))
        chat = planner._Chat(db90, [])
        rows = chat.chain(600)
        first = chat.record(rows[:599])
        chat.remember(rows[-3])
        current = chat.add(rows[-1], "after compaction")
        incoming = [rows[-2], rows[-1], current]
        admission, compacted, sent = chained._send(
            chat, incoming, current, service=ConsoleTraceService(chat.repository)
        )
        assert chained._ranges(admission) == [(0, 255), (256, 511), (512, 598)]
        before = _trace_rows(connection)
        (version,) = connection.execute(
            "SELECT version FROM db_schema_version WHERE schema_name = ?",
            (CharactersRAGDB._SCHEMA_NAME,),
        ).fetchone()
        assert version == 90

    upgraded = CharactersRAGDB(str(path), "v90-lineage")
    try:
        connection = upgraded.get_connection()
        (version,) = connection.execute(
            "SELECT version FROM db_schema_version WHERE schema_name = ?",
            (CharactersRAGDB._SCHEMA_NAME,),
        ).fetchone()
        assert version == CharactersRAGDB._CURRENT_SCHEMA_VERSION
        assert _live_trigger(connection, LINEAGE_TRIGGER) == trigger_statement(
            V91_SCRIPT, LINEAGE_TRIGGER
        )
        assert _live_trigger(connection, OWNER_GUARD) == trigger_statement(
            V87_SCRIPT, OWNER_GUARD
        )
        assert _trace_rows(connection) == before

        graph = TraceGraph(upgraded)
        graph.nodes, graph.events = named.nodes, named.events
        for name, row in ACCEPTED.items():
            assert graph.insert(row, lineage_only=False) is None, name
        for name, (row, _broken, message) in REFUSED.items():
            assert graph.insert(row, lineage_only=False) == message, name
            assert graph.insert(row, lineage_only=True) == LINEAGE_REFUSAL, name

        chat.db = upgraded
        # The chain bound on v89 still reads back, warm and through the
        # native reader, and so does the head recorded before it.
        assert chained._keys(chat, compacted.surface_node_id) == chained._revisions(
            incoming
        )
        assert chained._exported(chat, current) == sent
        assert chained._keys(chat, first.surface_head_id) == chained._revisions(
            rows[:599]
        )
        # 300 more exchanges' rows appended over the chained head, then
        # Compact now again: the new chain spans the first chain's final
        # link and every row after it, and the v90 trigger binds it.
        service = ConsoleTraceService(chat.repository)
        extra = chat.chain(300, parent=current, start=600)
        follow = chat.add(extra[-1], "and again")
        appended, _call, _sent = chained._send(
            chat, [*incoming, *extra, follow], follow, service=service
        )
        assert appended.replacement_range is None
        answer = chat.add(follow, "answer", "assistant")
        latest = chat.add(answer, "after the second compaction")
        chat.remember(extra[-1])
        fresh = [follow, answer, latest]
        admission, call, sent = chained._send(chat, fresh, latest, service=service)
        assert chained._ranges(admission) == [(602, 857), (858, 905)]
        assert chained._exported(chat, latest) == sent
        assert chained._keys(chat, call.surface_node_id) == chained._revisions(fresh)
        assert chained._keys(chat, compacted.surface_node_id) == chained._revisions(
            incoming
        )
    finally:
        upgraded.close_connection()
