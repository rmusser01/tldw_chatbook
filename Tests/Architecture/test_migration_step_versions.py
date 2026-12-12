"""One migration script per database version step (TASK-42130 review).

Two branches can each add a ``chachanotes_v89_to_v90_*.sql`` and each set the
schema version to 90. Only a git conflict stopped the second one: a resolver
could wire both scripts into one step, or wire one and leave the other named
only by a test, and fresh-database tests would stay green while a database
already stamped v90 never ran the other script.
``Tests/DB/test_migration_file_sources.py`` checks only that every script is
read or named somewhere, so it passes in both cases.

The rules here, read statically from the checkout (no database, no import of
the package):

1. Every script names one step, in one of the schemes in use:
   ``DB/migrations/<db>_v<from>_to_v<to>[_<what>].sql`` with
   ``to == from + 1``; ``DB/migrations/workspace_project_index_<NNN>.sql``
   and ``Plugins/migrations/<NNN>_<what>.sql``, where ``NNN`` (three digits)
   is the target version; or one of the two older mix-in names classified
   below.
2. No two scripts share a ``(db, history, from)`` step, across schemes.
3. For ChaChaNotes, no ``_migrate_from_vN_to_vN+1`` reads more than one
   script, a step that reads one reads its own step's script, and every
   ChaChaNotes script is read by its own step. A step's body may be split:
   the ``ChaChaNotes_DB`` method can delegate to a module-level function of
   the same name in a sibling ``DB/chachanotes_*.py`` module, so every
   definition of that name in those files counts, and their reads are
   joined. The installed-history bridge after the merge uses script
   constants. Its calls are checked directly against the same manifest.

Rule 3 is not "every step reads exactly one script": fifteen steps read none,
by design, and are left alone. v4 to v16 and v41 to v42 run inline SQL
constants, and v31 to v32 and v52 to v53 are Python-only (the Default
Assistant enrichment, and the Safe-capture trim through its port).

Out of scope: the TTS, Scheduling and Research interop stores keep their steps
as Python modules (``v<from>_to_v<to>.py``), one file per step by name.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = REPO_ROOT / "tldw_chatbook"
DB_DIR = PACKAGE / "DB"
MIGRATIONS_DIR = DB_DIR / "migrations"
PLUGIN_MIGRATIONS_DIR = PACKAGE / "Plugins" / "migrations"

VERSIONED = re.compile(
    r"^(?P<db>[a-z_]+?)_v(?P<start>\d+)_to_v(?P<end>\d+)(?:_[a-z0-9_]+)?\.sql$"
)
#: Workspace_Project_Index_DB._migrate(conn, "002"): the suffix is the target.
WORKSPACE_INDEX = re.compile(
    r"^(?P<db>workspace_project_index)_(?P<target>\d{3})\.sql$"
)
#: Plugins/registry.py reads 001_initial.sql for v0 -> v1, 002_... for v1 -> v2.
PLUGIN = re.compile(r"^(?P<target>\d{3})_[a-z0-9_]+\.sql$")

#: Scripts whose names carry no version, with the step each one is: the
#: owning module's reader decides it, as noted.
UNVERSIONED = {
    # ChaChaNotes_DB._migrate_from_v85_to_v86.
    "chachanotes_prompt_mixins.sql": ("chachanotes", 85),
    # Prompts_DB._apply_migration_v5_to_v6.
    "prompts_literal_mixins.sql": ("prompts", 5),
}

#: ChaChaNotes steps that read no script (see the module docstring).
CHACHANOTES_SCRIPTLESS_STEPS = frozenset({*range(4, 16), 31, 41, 52})

STEP_NAME = re.compile(r"^_migrate_from_v(?P<start>\d+)_to_v(?P<end>\d+)$")
SCRIPT_LITERAL = re.compile(r"^[a-z0-9_]+\.sql$")


def migration_steps(
    db_names: Iterable[str], plugin_names: Iterable[str] = ()
) -> tuple[dict[str, tuple[str, int]], list[str]]:
    """Map each script to its ``(db, from)`` step; list the violations.

    Args:
        db_names: File names in ``DB/migrations``.
        plugin_names: File names in ``Plugins/migrations``, reported with
            that directory prefixed.

    Returns:
        The step of each classified script, and every rule 1 and rule 2
        violation, in a stable order.
    """

    # ADR-376: these seven immutable checkpoint files comprise a separate
    # installed history. No new file may reuse either released step.
    checkpoint_names = {
        "chachanotes_v90_to_v91_notes_replica.sql",
        "chachanotes_v91_to_v92_notes_publication.sql",
        "chachanotes_v92_to_v93_notes_collision_review.sql",
        "chachanotes_v93_to_v94_notes_first_link.sql",
        "chachanotes_v94_to_v95_notes_purge.sql",
        "chachanotes_v95_to_v96_chat_replica.sql",
        "chachanotes_v96_to_v97_chat_attachments.sql",
    }
    steps: dict[str, tuple[str, int]] = {}
    problems: list[str] = []
    for name in sorted(db_names):
        versioned = VERSIONED.match(name)
        numbered = WORKSPACE_INDEX.match(name)
        if versioned is not None:
            start, end = int(versioned["start"]), int(versioned["end"])
            if end != start + 1:
                problems.append(
                    f"{name}: steps from v{start} to v{end}, not v{start + 1}"
                )
            db = "chachanotes_checkpoint" if name in checkpoint_names else versioned["db"]
            steps[name] = (db, start)
        elif numbered is not None:
            steps[name] = (numbered["db"], int(numbered["target"]) - 1)
        elif name in UNVERSIONED:
            steps[name] = UNVERSIONED[name]
        else:
            problems.append(f"{name}: no version in its name and not classified")
    for name in sorted(plugin_names):
        label = f"Plugins/migrations/{name}"
        numbered = PLUGIN.match(name)
        if numbered is None:
            problems.append(f"{label}: no three-digit target version in its name")
        else:
            steps[label] = ("plugins", int(numbered["target"]) - 1)
    for (db, start), count in Counter(steps.values()).items():
        if count > 1:
            shared = sorted(name for name, step in steps.items() if step == (db, start))
            problems.append(f"{db} v{start}: {count} scripts for one step: {shared}")
    return steps, problems


def chachanotes_step_reads(sources: Iterable[str]) -> dict[int, set[str]]:
    """Return the scripts each ChaChaNotes ``_migrate_from_vN_to_vN+1`` reads.

    Every function of that name counts, at any nesting, in any of the given
    module sources, and the reads of one step's definitions are joined. A
    read is a string literal that is exactly a script file name; docstrings,
    comments and class-level constants outside the function are not part of
    it, because the body is the function's own syntax tree.
    """

    reads: dict[int, set[str]] = {}
    for source in sources:
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            match = STEP_NAME.match(node.name)
            if match is None:
                continue
            start, end = int(match["start"]), int(match["end"])
            assert end == start + 1, node.name
            literals = {
                child.value
                for child in ast.walk(node)
                if isinstance(child, ast.Constant)
                and isinstance(child.value, str)
                and SCRIPT_LITERAL.match(child.value)
            }
            reads.setdefault(start, set()).update(literals)
    return reads


def chachanotes_read_problems(
    scripts: dict[int, str],
    reads: dict[int, set[str]],
    scriptless: frozenset[int],
) -> list[str]:
    """Rule 3: every step reads its own script, or none where it has none.

    Args:
        scripts: The ChaChaNotes script of each from-version (rule 1).
        reads: What each step's definitions read (``chachanotes_step_reads``).
        scriptless: The steps expected to read no script.

    Returns:
        Every violation, in a stable order.
    """

    problems = []
    for start in sorted(reads):
        expected = {scripts[start]} if start in scripts else set()
        if reads[start] != expected:
            problems.append(
                f"v{start}: reads {sorted(reads[start])}, expected {sorted(expected)}"
            )
    for start in sorted(set(scripts) - set(reads)):
        problems.append(
            f"v{start}: {scripts[start]} has no step that reads it (a step names "
            "its script as a string literal in its own body; a name read from a "
            "constant or built at run time is not seen)"
        )
    empty = {start for start, read in reads.items() if not read}
    if empty != scriptless:
        problems.append(
            f"steps reading no script are {sorted(empty)}, but "
            f"CHACHANOTES_SCRIPTLESS_STEPS lists {sorted(scriptless)}. A new step "
            "that is legitimately Python-only (or runs an inline SQL constant) adds "
            "its from-version to CHACHANOTES_SCRIPTLESS_STEPS in this file; a step "
            "that should read a script but does not is a wiring defect, and one "
            "that reads it through a constant or a computed name must name it as "
            "a string literal in its body instead."
        )
    return problems


def _db_names() -> list[str]:
    return [path.name for path in MIGRATIONS_DIR.glob("*.sql")]


def _plugin_names() -> list[str]:
    return [path.name for path in PLUGIN_MIGRATIONS_DIR.glob("*.sql")]


def test_every_migration_script_is_one_unique_step():
    names, plugins = _db_names(), _plugin_names()
    assert len(names) > 80 and len(plugins) >= 5
    _steps, problems = migration_steps(names, plugins)
    assert problems == []


def test_the_unversioned_scripts_are_exactly_the_classified_ones():
    unversioned = {
        name
        for name in _db_names()
        if VERSIONED.match(name) is None and WORKSPACE_INDEX.match(name) is None
    }
    assert unversioned == set(UNVERSIONED)


def test_the_numbered_schemes_name_their_target_version():
    steps, problems = migration_steps(
        ["workspace_project_index_002.sql", "workspace_project_index_003.sql"],
        ["001_initial.sql", "005_marketplace_sources.sql"],
    )
    assert problems == []
    assert steps == {
        "workspace_project_index_002.sql": ("workspace_project_index", 1),
        "workspace_project_index_003.sql": ("workspace_project_index", 2),
        "Plugins/migrations/001_initial.sql": ("plugins", 0),
        "Plugins/migrations/005_marketplace_sources.sql": ("plugins", 4),
    }


def test_the_step_rule_catches_two_scripts_for_one_version():
    """Negative control: the shapes concurrent branches can leave."""

    _steps, problems = migration_steps(
        [
            "chachanotes_v88_to_v89_drop_superseded_response_revision_index.sql",
            "chachanotes_v89_to_v90_replacement_lineage_by_sequence.sql",
            "chachanotes_v89_to_v90_mobile_consolidation.sql",
            "chachanotes_v90_to_v92_skipped.sql",
            "chachanotes_unnamed_step.sql",
            "workspace_project_index_004.sql",
            "workspace_project_index_v3_to_v4_cross_scheme.sql",
            "workspace_project_index_04.sql",
        ],
        ["005_marketplace_sources.sql", "005_other.sql", "06_short.sql"],
    )
    assert problems == [
        "chachanotes_unnamed_step.sql: no version in its name and not classified",
        "chachanotes_v90_to_v92_skipped.sql: steps from v90 to v92, not v91",
        "workspace_project_index_04.sql: no version in its name and not classified",
        "Plugins/migrations/06_short.sql: no three-digit target version in its name",
        "chachanotes v89: 2 scripts for one step: "
        "['chachanotes_v89_to_v90_mobile_consolidation.sql', "
        "'chachanotes_v89_to_v90_replacement_lineage_by_sequence.sql']",
        "workspace_project_index v3: 2 scripts for one step: "
        "['workspace_project_index_004.sql', "
        "'workspace_project_index_v3_to_v4_cross_scheme.sql']",
        "plugins v4: 2 scripts for one step: "
        "['Plugins/migrations/005_marketplace_sources.sql', "
        "'Plugins/migrations/005_other.sql']",
    ]


def test_each_chachanotes_script_is_read_by_its_own_step_and_no_other(monkeypatch):
    steps, _problems = migration_steps(_db_names())
    scripts = {
        start: name for name, (db, start) in steps.items() if db == "chachanotes"
    }
    # The historical bridge selects installed files by history and stamp;
    # check each complete, ordered file sequence against its version names.
    from tldw_chatbook.DB.chachanotes_history import CHECKPOINT_SCRIPTS, DEV_SCRIPTS

    checkpoint = sorted((start, name) for name, (db, start) in steps.items()
                        if db == "chachanotes_checkpoint")
    dev = {start: scripts.pop(start) for start in (90, 91)}
    assert [path.name for path in CHECKPOINT_SCRIPTS] == [name for _, name in checkpoint]
    assert [path.name for path in DEV_SCRIPTS] == [dev[90], dev[91]]
    sources = [
        path.read_text(encoding="utf-8")
        for path in (
            DB_DIR / "ChaChaNotes_DB.py",
            *sorted(DB_DIR.glob("chachanotes_*.py")),
        )
    ]
    reads = chachanotes_step_reads(sources)
    # Observe actual bridge dispatch. Counting constant declarations would
    # miss swapped, duplicated or skipped scripts.
    from unittest.mock import Mock
    from tldw_chatbook.DB import chachanotes_history as history

    monkeypatch.setattr(history, "installed_history", lambda conn, version: "merged")
    for start in range(
        history.CHACHANOTES_MERGED_VERSION, history.CHACHANOTES_CURRENT_VERSION
    ):
        assert start not in reads
        db, conn = Mock(), object()
        history.migrate_installed_history(db, conn, start, start + 1)
        db._run_sql_step.assert_called_once_with(
            conn, start, MIGRATIONS_DIR / scripts[start]
        )
        reads[start] = {db._run_sql_step.call_args.args[2].name}
    assert len(reads) > 80
    assert chachanotes_read_problems(scripts, reads, CHACHANOTES_SCRIPTLESS_STEPS) == []


def test_step_reads_join_a_delegated_body_and_stop_at_the_function():
    """A method delegating to a sibling module's function reads what it reads."""

    method = '''
class CharactersRAGDB:
    def _migrate_from_v89_to_v90(self, conn):
        """Runs chachanotes_v89_to_v90_docstring.sql's sibling."""
        return recent._migrate_from_v89_to_v90(self, conn)

    _LATER_STEP_SQL = "chachanotes_v90_to_v91_class_constant.sql"

    def _migrate_from_v90_to_v91(self, conn):
        run(Path("migrations") / "chachanotes_v90_to_v91_x.sql")
'''
    sibling = """
def _migrate_from_v89_to_v90(self, conn):
    run(MIGRATIONS / "chachanotes_v89_to_v90_x.sql")
"""
    assert chachanotes_step_reads([method, sibling]) == {
        89: {"chachanotes_v89_to_v90_x.sql"},
        90: {"chachanotes_v90_to_v91_x.sql"},
    }
    # When both definitions read a script, the step reads the union, whichever
    # comes first, so a cross-wired method beside a correct sibling still shows.
    crossed = """
class CharactersRAGDB:
    def _migrate_from_v89_to_v90(self, conn):
        run(Path("migrations") / "chachanotes_v88_to_v89_y.sql")
"""
    both = {89: {"chachanotes_v88_to_v89_y.sql", "chachanotes_v89_to_v90_x.sql"}}
    assert chachanotes_step_reads([crossed, sibling]) == both
    assert chachanotes_step_reads([sibling, crossed]) == both


def test_the_reader_rule_catches_wrong_missing_and_unexpected_reads():
    """Negative control for rule 3's decision."""

    scripts = {
        88: "chachanotes_v88_to_v89_a.sql",
        89: "chachanotes_v89_to_v90_b.sql",
        90: "chachanotes_v90_to_v91_c.sql",
    }
    reads = {
        4: set(),
        88: {"chachanotes_v88_to_v89_a.sql"},
        89: {"chachanotes_v89_to_v90_b.sql", "chachanotes_v89_to_v90_other.sql"},
        91: {"chachanotes_v88_to_v89_a.sql"},
        92: set(),
    }
    problems = chachanotes_read_problems(scripts, reads, frozenset({4}))
    assert problems[:4] == [
        "v89: reads ['chachanotes_v89_to_v90_b.sql', "
        "'chachanotes_v89_to_v90_other.sql'], expected "
        "['chachanotes_v89_to_v90_b.sql']",
        "v91: reads ['chachanotes_v88_to_v89_a.sql'], expected []",
        "v90: chachanotes_v90_to_v91_c.sql has no step that reads it (a step "
        "names its script as a string literal in its own body; a name read from "
        "a constant or built at run time is not seen)",
        "steps reading no script are [4, 92], but CHACHANOTES_SCRIPTLESS_STEPS "
        "lists [4]. A new step that is legitimately Python-only (or runs an "
        "inline SQL constant) adds its from-version to "
        "CHACHANOTES_SCRIPTLESS_STEPS in this file; a step that should read a "
        "script but does not is a wiring defect, and one that reads it through "
        "a constant or a computed name must name it as a string literal in its "
        "body instead.",
    ]
    assert len(problems) == 4
    assert (
        chachanotes_read_problems(
            scripts,
            {88: {scripts[88]}, 89: {scripts[89]}, 90: {scripts[90]}, 4: set()},
            frozenset({4}),
        )
        == []
    )
