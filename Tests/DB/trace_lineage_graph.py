"""A small forked trace surface graph, written through the schema's guards.

Shared by the TASK-42130 lineage trigger tests: the refusal pins
(``test_console_trace_replacement_lineage_refusals.py``) and the v90
migration tests (``test_chachanotes_v90_replacement_lineage_trigger.py``).

Every node, segment, owner and event is written with SQL while the schema's
triggers and foreign keys are in force, so every state built here is one the
schema admits.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

LINEAGE_TRIGGER = "console_trace_surface_replacements_lineage"
OWNER_GUARD = "console_trace_surface_replacements_owner_guard"
LINEAGE_REFUSAL = "surface replacement references must remain within lineage"
OWNER_REFUSAL = "surface replacement requires one active effective owner"
MISSING = "missing-node"
MIGRATIONS = Path(__file__).resolve().parents[2] / "tldw_chatbook" / "DB" / "migrations"


@dataclass(frozen=True)
class Row:
    """One candidate replacement row, by segment and node names."""

    segment: str
    head: str
    start: str
    end: str
    replacement: str


def trigger_statement(script: str, name: str) -> str:
    """Return one ``CREATE TRIGGER ... END`` statement from a migration script."""

    start = script.index(f"CREATE TRIGGER {name}\n")
    return script[start : script.index("\nEND;", start) + len("\nEND")]


def trigger_predicate(statement: str) -> str:
    """Turn a trigger's WHEN clause into a SELECT over named parameters.

    ``NEW.<column>`` becomes ``:<column>``, so the trigger's own decision can
    be evaluated for a candidate row without inserting it. The SELECT returns
    1 where the trigger would raise.
    """

    when = statement[
        statement.index("\nWHEN ") + len("\nWHEN ") : statement.index("\nBEGIN\n")
    ]
    return "SELECT (" + re.sub(r"\bNEW\.(\w+)", r":\1", when) + ")"


class TraceGraph:
    """Build a trace surface graph by name.

    Every appended node gets a surface_append event, so a fork can be taken
    at any event boundary, as the runtime does. ``prefix`` keeps several
    graphs apart in one database.
    """

    def __init__(self, db: CharactersRAGDB, *, prefix: str = "") -> None:
        self.db = db
        self.prefix = prefix
        self.connection = db.get_connection()
        self.nodes: dict[str, tuple[str, int]] = {}
        self.events: dict[str, int] = {}

    def segment_id(self, name: str) -> str:
        return self.prefix + name if name in self.events else name

    def id(self, name: str) -> str:
        return self.nodes[name][0] if name in self.nodes else name

    def sequence(self, name: str) -> int:
        return self.nodes[name][1] if name in self.nodes else 0

    def root(self, segment: str, *, owner: str) -> None:
        conversation = self.db.add_conversation(
            {"title": f"lineage {self.prefix}{segment}"}
        )
        assert conversation is not None
        self.connection.execute(
            "INSERT INTO console_trace_segments(segment_id) VALUES (?)",
            (self.prefix + segment,),
        )
        self.connection.execute(
            """INSERT INTO console_trace_owners(owner_id, conversation_id,
                                                root_segment_id)
               VALUES (?, ?, ?)""",
            (self.prefix + owner, conversation, self.prefix + segment),
        )
        self.events[segment] = 0

    def spawned(self, segment: str, *, owner: str, run: str) -> None:
        """A root-less segment linked to an owner (a spawned child run)."""

        self.connection.execute(
            "INSERT INTO console_trace_segments(segment_id) VALUES (?)",
            (self.prefix + segment,),
        )
        self.connection.execute(
            """INSERT INTO console_trace_child_segments(segment_id, owner_id,
                                                        turn_id, run_id)
               VALUES (?, ?, 'turn-spawned', ?)""",
            (self.prefix + segment, self.prefix + owner, self.prefix + run),
        )
        self.events[segment] = 0

    def fork(self, segment: str, *, parent: str, through_event: int, head: str) -> None:
        self.connection.execute(
            """INSERT INTO console_trace_segments(
                   segment_id, parent_segment_id, inherited_through_sequence,
                   inherited_surface_head_id)
               VALUES (?, ?, ?, ?)""",
            (
                self.prefix + segment,
                self.prefix + parent,
                through_event,
                self.id(head),
            ),
        )
        self.events[segment] = 0

    def append(self, segment: str, name: str, *, after: str | None) -> None:
        sequence = 0 if after is None else self.nodes[after][1] + 1
        node_id = f"node-{self.prefix}{name}"
        self.connection.execute(
            """INSERT INTO console_trace_surface_nodes(
                   node_id, segment_id, sequence, predecessor_node_id,
                   component_kind, reference_kind, omission_reason_code)
               VALUES (?, ?, ?, ?, 'message', 'omission', 'lineage_probe')""",
            (
                node_id,
                self.prefix + segment,
                sequence,
                None if after is None else self.id(after),
            ),
        )
        self.nodes[name] = (node_id, sequence)
        self._event(segment, "surface_append", surface_node_id=node_id)

    def turn_boundary(self, segment: str) -> None:
        self._event(segment, "turn_boundary", turn_id=f"turn-{segment}")

    def _event(
        self,
        segment: str,
        event_type: str,
        *,
        surface_node_id: str | None = None,
        turn_id: str | None = None,
    ) -> None:
        sequence = self.events[segment]
        self.connection.execute(
            """INSERT INTO console_trace_events(
                   event_id, segment_id, sequence, event_type, turn_id,
                   surface_node_id)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                f"event-{self.prefix}{segment}-{sequence}",
                self.prefix + segment,
                sequence,
                event_type,
                turn_id,
                surface_node_id,
            ),
        )
        self.events[segment] = sequence + 1

    def parameters(self, row: Row) -> dict[str, object]:
        """The row's column values, as the INSERT and the predicates bind them."""

        return {
            "replacement_id": "replacement-probe",
            "segment_id": self.segment_id(row.segment),
            "predecessor_head_id": self.id(row.head),
            "start_node_id": self.id(row.start),
            "start_sequence": self.sequence(row.start),
            "end_node_id": self.id(row.end),
            "end_sequence": self.sequence(row.end),
            "replacement_node_id": self.id(row.replacement),
        }

    def refuses(self, predicate: str, row: Row) -> bool:
        """Whether a trigger predicate (see ``trigger_predicate``) refuses."""

        parameters = self.parameters(row)
        names = set(re.findall(r":(\w+)", predicate))
        (value,) = self.connection.execute(
            predicate, {name: parameters[name] for name in names}
        ).fetchone()
        return bool(value)

    def insert(self, row: Row, *, lineage_only: bool) -> str | None:
        """Try the row in a savepoint that is always rolled back.

        Returns ``None`` when the row is accepted, else the refusal message.
        With ``lineage_only`` the table's other BEFORE INSERT guard is dropped
        inside the savepoint, so only the lineage trigger and the foreign
        keys remain.
        """

        connection = self.connection
        connection.execute("SAVEPOINT lineage_probe")
        try:
            if lineage_only:
                connection.execute(f"DROP TRIGGER {OWNER_GUARD}")
            connection.execute(
                """INSERT INTO console_trace_surface_replacements(
                       replacement_id, segment_id, predecessor_head_id,
                       start_node_id, start_sequence, end_node_id, end_sequence,
                       replacement_node_id)
                   VALUES (:replacement_id, :segment_id, :predecessor_head_id,
                           :start_node_id, :start_sequence, :end_node_id,
                           :end_sequence, :replacement_node_id)""",
                self.parameters(row),
            )
            return None
        except sqlite3.IntegrityError as error:
            return str(error)
        finally:
            connection.execute("ROLLBACK TO lineage_probe")
            connection.execute("RELEASE lineage_probe")


def populate_forked_graph(graph: TraceGraph) -> TraceGraph:
    """Root r0..r5 with forks, a fork of a fork, and a fork through a fork.

    - child forks root at event 2 (head r2): c3, c4, c5
    - grand forks child at event 1 (head c4): g5, g6
    - sibling forks root at event 4 (head r4): s5
    - middle forks root at event 3 (head r3) and records no surface; deep
      forks middle, so its inherited head r3 lives in its grandparent: d4..d6
    - unrelated is another owner's root: u0, u1
    - spawned is a root-less segment linked to root's owner: p0, p1
    """

    graph.root("root", owner="owner-root")
    previous = None
    for index in range(6):
        graph.append("root", f"r{index}", after=previous)
        previous = f"r{index}"
    graph.fork("child", parent="root", through_event=2, head="r2")
    graph.append("child", "c3", after="r2")
    graph.append("child", "c4", after="c3")
    graph.append("child", "c5", after="c4")
    graph.fork("grand", parent="child", through_event=1, head="c4")
    graph.append("grand", "g5", after="c4")
    graph.append("grand", "g6", after="g5")
    graph.fork("sibling", parent="root", through_event=4, head="r4")
    graph.append("sibling", "s5", after="r4")
    graph.fork("middle", parent="root", through_event=3, head="r3")
    graph.turn_boundary("middle")
    graph.fork("deep", parent="middle", through_event=0, head="r3")
    graph.append("deep", "d4", after="r3")
    graph.append("deep", "d5", after="d4")
    graph.append("deep", "d6", after="d5")
    graph.root("unrelated", owner="owner-unrelated")
    graph.append("unrelated", "u0", after=None)
    graph.append("unrelated", "u1", after="u0")
    graph.spawned("spawned", owner="owner-root", run="run-spawned")
    graph.append("spawned", "p0", after=None)
    graph.append("spawned", "p1", after="p0")
    return graph


def build_forked_graph(tmp_path: Path) -> tuple[CharactersRAGDB, TraceGraph]:
    """A fresh database holding ``populate_forked_graph``'s graph."""

    db = CharactersRAGDB(tmp_path / "lineage-refusals.sqlite", "lineage-refusals")
    return db, populate_forked_graph(TraceGraph(db))
