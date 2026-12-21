"""Select dev PR checks: sanity checks, plus the UI lane when UI source changed.

Owner decision (TASK-42521, 2026-11-23): a dev PR runs sanity checks (preflight,
Tests/CI, the smoke set, its own changed test files and its subsystem's smoke
tests) and merges; the nightly full run on dev and the release run into main
are the broad gates. A widely imported test module, helper or data file runs
a capped, deterministic sample of the dependents a PR lane runs, and a
selection over the light job's cap is cut (TASK-42626); the nightly and release
runs cover the rest.

Owner decision (TASK-43230, 2026-11-29; ADR-366's third amendment): a dev PR
never selects the full run. The inputs that used to force it (CI, build or test
configuration, schema, what a conftest.py loads or names, guard data, test
files the light job cannot run, removed or structural paths, and dependents
only the full run reaches) are recorded as `broad input` notes, and the plan
still runs what the light job can run of them. When the PR changes UI source
(UI_SOURCE_PREFIXES) or edits the UI lane's own job, the UI Fast Lane runs too.
PRs into main and the nightly run still run everything. The `ci:full` label adds
every lane to the PR's own plan (TASK-60143): the lanes run fixed lists, so
alone they would leave a changed test file that none of them names unrun.

TASK-45217 (2026-12-04): a PR that adds or modifies an application module
without changing UI source also runs, in the light job, the UI-gate (census)
test files that import that module, cheapest first within
GATED_BUDGET_SECONDS of recorded time. Before, nothing ran them on such a PR.
"""

from __future__ import annotations

import ast
import collections
import fnmatch
import functools
import itertools
import json
import math
import os
import re
import shlex
from pathlib import Path
import subprocess
import textwrap
import tomllib
import urllib.request
from urllib.parse import quote
import warnings

# Representative subsystem checks; broader integration feedback moves to nightly.
#: TASK-33620.1.18.1.5: Console widget ids and selectors built from a message
#: id must go through one mapping. The guard scans Widgets/Console,
#: UI/Console_Modules, UI/Screens/chat_screen.py and Chat/, so every PR that
#: touches those trees runs it (a pure ast scan, a few seconds); full-tier PRs
#: also run it in pr-fast-lane-arch.
CONSOLE_MESSAGE_DOM_ID_GUARD = "Tests/Architecture/test_console_message_dom_id_derivations.py"
#: TASK-34000.40.1 (owner 2026-12-03): Ctrl+S is bound once in Library, as the
#: editor Save, and every other ctrl+s binding is on TASK-34000.43's allowlist.
#: The contract scans every module under tldw_chatbook/ (AST only; a few
#: seconds as its own light-job process), so every key holding Python lists
#: it and the last key catches the rest. The contract checks that each module
#: lands on a key listing it; Tests/CI/test_tiered_ci.py checks the key order.
CTRL_S_BINDING_CONTRACT = "Tests/Architecture/test_ctrl_s_binding_contract.py"
#: TASK-34100.16.1.5 (review r2 R2-5): a bare executor offload of ChaChaNotes or
#: Media keeps a pool-thread lease a backup's local pause cannot drain. The
#: census scans every module under tldw_chatbook/ (AST only), so like the
#: Ctrl+S contract every key holding Python lists it and the catch-all catches
#: the rest; it checks that itself, and Tests/CI/test_tiered_ci.py checks the
#: keys. Measured 2026-12-15 on an Apple-silicon laptop, after the code
#: review's speed-up (one shared walk, lazy indexes): about 24-25 s of package
#: scan (11.6 s of it parsing every module; AST work, not I/O) and about
#: 27-32 s for the census file as its own process (44 s / 38.5 s before).
#: Every product PR pays it.
BARE_STORE_OFFLOAD_CENSUS = "Tests/Architecture/test_bare_store_offload_census.py"
#: TASK-62387: opening three stores must not load config.py (PR 3345). Listed
#: for the folders of the stores, of the converter the media store loads and of
#: the recovery code they call; an eager import further away shows up in the
#: nightly run. Three fresh processes; the file took 13 s on a busy laptop.
COLD_OWNER_IMPORTS = "Tests/Backup_Recovery/test_cold_owner_imports.py"
CHAT_TESTS = [
    "Tests/Chat/test_chat_functions.py::test_chat_api_handler_matrix_strips_or_preserves_ephemeral_marker",
    "Tests/Chat/test_chat_functions.py::test_handler_projection_matches_actual_dispatch_for_every_registered_endpoint",
    CONSOLE_MESSAGE_DOM_ID_GUARD,
    "Tests/Architecture/test_console_store_sync_producer_unwired.py",  # TASK-33628.4 AC#3: AST only, ~1 s
    CTRL_S_BINDING_CONTRACT,
    BARE_STORE_OFFLOAD_CENSUS,
]
#: TASK-64853: who may write to a chat's scratch folder. Three fresh processes,
#: about 7 s each.
SCRATCH_ADMISSION = "Tests/Backup_Recovery/test_mobile_scratch_admission.py"
#: TASK-64853: after a move of the old mobile history, it starts nothing by
#: itself. Takes minutes, so only the modules that hold the rule start it.
MOVED_HISTORY_APP = "Tests/Backup_Recovery/test_app_on_moved_mobile_history.py"
UI_TESTS = [
    "Tests/UI/test_screen_navigation.py::test_lazy_screen_registry_resolves_visible_shell_destinations",
    "Tests/UI/test_screen_navigation.py::test_main_navigation_route_ids_match_shell_destinations",
    CONSOLE_MESSAGE_DOM_ID_GUARD,
    CTRL_S_BINDING_CONTRACT,
    BARE_STORE_OFFLOAD_CENSUS,
]
WIDGET_TESTS = [
    "Tests/Widgets/test_detach_safe_text_area.py",
    CONSOLE_MESSAGE_DOM_ID_GUARD,
    CTRL_S_BINDING_CONTRACT,
    BARE_STORE_OFFLOAD_CENSUS,
]
# TASK-78214: the mounted reply tests run for their owners and nightly.
# A generic UI or Widgets change already fills a nine-file smoke shard.
CONSOLE_REPLY_PUBLICATION = "Tests/UI/test_console_reply_publication.py"
FIRST_SEND_GUARDS = {
    "Tests/Chat/test_console_first_send_review_imports.py": (
        "tldw_chatbook/Chat/console_agent_",
        "tldw_chatbook/Chat/console_code_review",
        "tldw_chatbook/Chat/console_review_",
        "tldw_chatbook/Agents/code_review",
        "tldw_chatbook/Agents/agent_lesson_promotion.py",
        "tldw_chatbook/Chat/console_received_dispatch.py",
        "tldw_chatbook/Chat/console_first_send_modules.py",
    ),
    "Tests/Performance/test_first_send_warmup_gc_overlap.py": (
        "tldw_chatbook/Utils/ui_responsiveness.py",
        "tldw_chatbook/Utils/text_selection_crash_guard.py",
        "tldw_chatbook/Chat/console_first_send_modules.py",
        "tldw_chatbook/UI/Console_Modules/transcript.py",
        "tldw_chatbook/Widgets/Console/console_transcript.py",
        "tldw_chatbook/app_idle_warmup.py",
    ),
}
SUBSYSTEM_TESTS = {
    # List modules before their folder: `select_changes` takes the first key.
    "tldw_chatbook/Chat/console_launch_wake.py": [*CHAT_TESTS, MOVED_HISTORY_APP],
    "tldw_chatbook/Chat/console_scratch_space.py": [*CHAT_TESTS, SCRATCH_ADMISSION],
    "tldw_chatbook/Chat/console_chat_store.py": [*CHAT_TESTS, CONSOLE_REPLY_PUBLICATION],
    "tldw_chatbook/Chat/console_runtime.py": [*CHAT_TESTS, CONSOLE_REPLY_PUBLICATION],
    "tldw_chatbook/Chat/console_send_diagnostics.py": [*CHAT_TESTS, CONSOLE_REPLY_PUBLICATION],
    "tldw_chatbook/Chat/": CHAT_TESTS,
    "tldw_chatbook/UI/Console_Modules/transcript.py": [*UI_TESTS, CONSOLE_REPLY_PUBLICATION],
    "tldw_chatbook/UI/Screens/chat_screen.py": [*UI_TESTS, CONSOLE_REPLY_PUBLICATION],
    "tldw_chatbook/UI/": UI_TESTS,
    "tldw_chatbook/Widgets/Console/console_background_effect.py": [*WIDGET_TESTS, CONSOLE_REPLY_PUBLICATION],
    "tldw_chatbook/Widgets/": WIDGET_TESTS,
    "tldw_chatbook/Notes/": [
        "Tests/Notes/test_notes_library_unit.py",
        "Tests/Notes/test_notes_sync_models.py",
        COLD_OWNER_IMPORTS,
        CTRL_S_BINDING_CONTRACT,
        BARE_STORE_OFFLOAD_CENSUS,
    ],
    "tldw_chatbook/css/": [
        "Tests/UI/test_design_token_governance.py",
        CTRL_S_BINDING_CONTRACT,  # css/ holds Python too (Themes/, build_css.py)
        BARE_STORE_OFFLOAD_CENSUS,
    ],
    "tldw_chatbook/Persona_Visual/": [
        (
            "Tests/Persona_Visual/test_server_video_fallback.py::"
            "test_server_video_fallback_activates_every_raster_state"
        ),
        CTRL_S_BINDING_CONTRACT,
        BARE_STORE_OFFLOAD_CENSUS,
    ],
    "tldw_chatbook/Agents/": [
        SCRATCH_ADMISSION,
        CTRL_S_BINDING_CONTRACT,
        BARE_STORE_OFFLOAD_CENSUS,
    ],
    # TASK-64853: moved mobile stores stay closed until the move is complete or
    # undone. Each case takes minutes, so only the module that holds the rule
    # starts them.
    "tldw_chatbook/Backup_Recovery/mobile_consolidation_recovery.py": [
        "Tests/Backup_Recovery/test_mobile_public_cutover.py::test_fresh_service_resumes_import_before_terminal_publication[finish]",
        "Tests/Backup_Recovery/test_mobile_public_cutover.py::test_fresh_service_resumes_import_before_terminal_publication[rollback]",
        COLD_OWNER_IMPORTS,
        CTRL_S_BINDING_CONTRACT,
        BARE_STORE_OFFLOAD_CENSUS,
    ],
    "tldw_chatbook/DB/mobile_import_authority.py": [
        MOVED_HISTORY_APP,
        COLD_OWNER_IMPORTS,
        CTRL_S_BINDING_CONTRACT,
        BARE_STORE_OFFLOAD_CENSUS,
    ],
    # TASK-51637: a strict read added to config.py kept Console from opening
    # after config.toml was saved broken, and no PR or nightly job ran the test
    # for it. Three starts of the app, 13-16 s each on a runner (PR #4198), and
    # the check that must still refuse an incompatible store. Nightly runs all.
    "tldw_chatbook/config.py": [
        "Tests/App/test_console_after_a_broken_config_save.py",
        "Tests/Backup_Recovery/test_mobile_preview_lineage.py::test_running_settings_and_explicit_owner_paths",
        "Tests/test_config_external_edit_in_place.py::test_a_broken_save_while_running_keeps_the_running_config[cli-truncated]",
        "Tests/test_config_external_edit_in_place.py::test_a_broken_save_while_running_keeps_the_running_config[cli-renamed_user]",
        CTRL_S_BINDING_CONTRACT,
        BARE_STORE_OFFLOAD_CENSUS,
    ],
    "tldw_chatbook/Backup_Recovery/": [
        COLD_OWNER_IMPORTS,
        CTRL_S_BINDING_CONTRACT,
        BARE_STORE_OFFLOAD_CENSUS,
    ],
    "tldw_chatbook/Chunking/": [
        COLD_OWNER_IMPORTS,
        CTRL_S_BINDING_CONTRACT,
        BARE_STORE_OFFLOAD_CENSUS,
    ],
    "tldw_chatbook/DB/": [
        COLD_OWNER_IMPORTS,
        CTRL_S_BINDING_CONTRACT,
        BARE_STORE_OFFLOAD_CENSUS,
    ],
    # Keep last: `select_changes` takes the first key a path starts with.
    "tldw_chatbook/": [CTRL_S_BINDING_CONTRACT, BARE_STORE_OFFLOAD_CENSUS],
}
# A shared test harness whose suites no PR lane runs: a change to it runs them
# here, on top of its sampled laned importers, which never include them
# (TASK-47790). One file each, so a change to one suite still runs only that.
HARNESS_SUITES = {
    "Tests/UI/test_console_native_chat_flow.py": [
        "Tests/UI/test_console_native_chat_flow_send.py",
        "Tests/UI/test_console_native_chat_flow_messages.py",
        "Tests/UI/test_console_native_chat_flow_workspace.py",
        "Tests/UI/test_console_native_chat_flow_sessions.py",
    ],
}
# What CI runs, how every suite starts, what gets installed, and the schema.
FULL_PREFIXES = (".github/", "scripts/ci/", "packages/")
FULL_FILES = {"pyproject.toml", "setup.py", "setup.cfg"}
# pytest configuration at any depth changes how every suite below it runs.
FULL_NAMES = {"conftest.py", "pytest.ini", ".pytest.ini", "tox.ini", "setup.cfg"}
# Migration directories: every file there is schema (TASK-42521 review I2). A
# DB-layer module elsewhere is schema only when its text says so (SCHEMA_TEXT).
SCHEMA_DIRS = {"migrations"}
# Data read by the guard and budget suites (allowlists, snapshots).
GUARD_DATA_PREFIXES = ("Tests/Architecture/", "Tests/Performance/")
# Browser suites import playwright and drive Chromium; the light job installs
# neither, so every such file it ran failed collection (2026-12-11, PR #4093).
BROWSER_TEST_PREFIXES = ("Tests/Canvas/browser/",)
# Files no PR lane runs whole: too slow for the light job's cap, or carrying
# deselected known failures (scripts/library_shell_push_deselect.txt).
HEAVY_TEST_FILES = {
    "Tests/UI/test_library_shell.py",
    "Tests/Backup_Recovery/test_response_rules_restore.py",
    # 2026-12-11, TASK-34000.30: 211 tests took 19:14 run whole in the
    # dev-light job (PR #4073) and pushed it past its 40-minute timeout. The
    # UI Fast Lane already runs its census node ids; nightly runs it whole.
    "Tests/UI/test_library_file_notes_workspace.py",
}
# A changed module (or data file) with more runnable dependents than this is
# sampled: only dependents a PR lane runs, breadth first, and at most this many
# sampled files per PR in all; nightly and release run the rest.
IMPORTER_CAP = 8
# The PR's own selected files (its changed tests first, then the samples in
# turn). Set when one runner ran them one by one within 30 minutes; since
# TASK-47841 it also bounds how many smoke shards a PR takes.
LIGHT_FILE_CAP = 20
# TASK-47841 (owner 2026-12-19: split the smoke job rather than raise its 40
# minutes): one dev-light runner per this many files, Tests/CI counting as one.
# PR #4274's 25 files took about an hour run one by one, Tests/CI's 6 minutes
# and about 2.2 a file after it, so 9 files (about 24 minutes) fit with room to
# spare. 2026-12-23, 7 -> 9: PR #4220 and PR #4240 each added a file every
# product PR runs. A UI, Widgets or Notes PR already selected 7, so it now
# selects 9 before its own tests, and at 7 would always take a second runner.
# Since TASK-62387 a Notes PR selects 10 and does take one.
# ponytail: a file count, not recorded seconds; deal by UI_DURATIONS if a shard
# nears the cap.
LIGHT_SHARD_FILES = 9
# Application code that creates, alters or versions its own SQLite schema
# (uppercase DDL and PRAGMA, as this codebase writes them; case-sensitive to
# skip prose, and PRAGMA-only so a Python name `user_version` does not count).
# ChaChaNotes stamps its version in a table, so a write there counts too.
SCHEMA_TEXT = re.compile(
    r"\b(?:ALTER TABLE|CREATE (?:TABLE|UNIQUE INDEX|INDEX|TRIGGER|VIEW|VIRTUAL TABLE))\b"
    r"|\bPRAGMA[ \t]+user_version\b"
    r"|\bUPDATE[ \t\n]+db_schema_version\b"
)
# Nodes whose first statement may be a docstring (not a child script).
DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
# The PR lanes: the jobs the required check needs, and the UI lane's census.
LANE_WORKFLOW = ".github/workflows/derived-artifacts.yml"
UI_CENSUS = "scripts/ui_pr_gate_census.txt"
NOT_LANES = {"preflight", "dev-light", "release-qualification"}
# UI code: a dev PR that changes a file under one of these runs the UI Fast
# Lane (the `ui` output) on top of its sanity checks (owner decision
# 2026-11-29, TASK-43230). This is the one list; the workflow reads only the
# output. UI source only: Tests/UI, the census and its scripts do not count on
# their own (their edits run in the light job, and the census checker in
# preflight). An edit inside UI_LANE_JOB in LANE_WORKFLOW counts too, located
# from the diff's hunks. Anything the detection cannot read runs the lane.
UI_SOURCE_PREFIXES = (
    "tldw_chatbook/UI/",
    "tldw_chatbook/Widgets/",
    "tldw_chatbook/css/",
)
UI_LANE_JOB = "ui-fast-lane"
# TASK-43400: the hybrid lane is the same lane in its other mode; an edit
# inside either job runs whichever mode the PR's run is in.
UI_LANE_JOBS = (UI_LANE_JOB, "ui-fast-lane-hybrid")
# Dependency manifests at the repository root: the UI lane installs the
# package (`pip install -e .`), so a change to what it installs (a Textual or
# Rich bump) runs the lane too (TASK-43230 review I3). pyproject.toml counts
# only when its [project] dependencies change; a requirements file counts on
# any change. Rare, so cheap.
UI_DEPENDENCY_MANIFESTS = ("pyproject.toml", "requirements*.txt")
# The files that decide how the UI lane deals the census (TASK-43400 review
# I1): a durations refresh or a serial-list change moves entries between
# shards and streams, so the PR that makes it runs the lane on the new deal
# instead of leaving its first run to the next unrelated UI PR.
UI_DEAL_FILES = ("scripts/ui_lane_durations.json", "scripts/ui_lane_serial_only.txt")
# TASK-45217: a PR that changes an application module (`.py` under
# tldw_chatbook/, added or modified) without changing UI source skips the UI
# lane, so nothing ran the UI-gate (census) test files that import the module.
# PR 3878 turned one red that way, and it then failed the UI lane of later,
# unrelated PRs. The light job now runs those files: per changed module the
# census files that import or name it (_module_readers), cheapest first by the
# UI lane's recorded seconds (UI_DURATIONS), dealt in turn across the changed
# modules. A file with an entry the recording has not timed never runs this
# way: one untimed whole file took about 340 s in a serial UI lane, and the 6 s
# the lane's deal guesses for it would have let it in (TASK-45217 review). A
# file is added only while it fits what is left of GATED_BUDGET_SECONDS and of
# the 20-file cap, after everything else the plan selects. A sample, like the
# other samples here: a file that costs more than the budget, or is untimed,
# never runs this way, and the nightly run covers the rest. Replayed on the 76
# PRs merged into dev from 2026-11-29 to 2026-12-04: 120 s adds files to 23 of
# them, a median of 2 files and 53 s, 24 runner-minutes in all.
UI_DURATIONS = UI_DEAL_FILES[0]
GATED_BUDGET_SECONDS = 120
# The light job gives each file its own pytest process (run_light.py), which
# the lane's recorded seconds do not hold: charged per file on top of them.
GATED_PROCESS_SECONDS = 5.0
# At most this many `broad input` notes, so a wide PR's reason stays readable.
BROAD_NOTES = 5
# Preflight annotates each of them (TASK-43230 review I2), so a PR author
# sees what only the full run would have covered without opening the log.
BROAD_WARNING_TITLE = "Broad input (consider ci:full)"
BASE_TESTS = [
    "Tests/test_smoke.py",
    "Tests/MCP/test_approval_timeout_policy.py",
    "Tests/Chat/test_console_approval_scope_journeys.py",
    "Tests/Architecture/test_lessons_docs_hygiene.py",
]


def _is_test_file(path: str) -> bool:
    name = Path(path).name
    return (
        path.startswith("Tests/") and name.startswith("test_") and name.endswith(".py")
    )


def _read(path: Path) -> str:
    """The file's text, decoded as UTF-8 on every machine. A locale's own
    encoding changes what a pattern sees: read as cp1252, Windows' default, the
    bytes of a left quotation mark end in a letter that joins the next word."""
    return path.read_text(encoding="utf-8", errors="replace")


def _full_reason(status: str, path: str) -> str | None:
    """Why this change once sent a dev PR broad (now a `broad input` note, and
    a test file with a reason here is one the light job cannot run), or None."""
    parts = Path(path).parts
    if (
        path.startswith(FULL_PREFIXES)
        or path in FULL_FILES
        or parts[-1] in FULL_NAMES
        or re.fullmatch(r"requirements[^/]*\.txt", path)
    ):
        return f"CI, build or test configuration: {path}"
    if parts[0] == "tldw_chatbook" and SCHEMA_DIRS & set(parts[1:-1]):
        return f"Schema input: {path}"
    if path.startswith(GUARD_DATA_PREFIXES) and not path.endswith(".py"):
        return f"Guard or budget data: {path}"
    if path.startswith(BROWSER_TEST_PREFIXES):
        return f"Browser test file the light job cannot run: {path}"
    if path in HEAVY_TEST_FILES:
        return f"Test file no PR lane runs whole: {path}"
    if status not in {"A", "M", "D"}:
        return f"Structural change: {path}"
    if status == "D" and path.startswith("tldw_chatbook/"):
        # A removed module can break any importer, and no sanity check imports them all.
        return f"Removed application file: {path}"
    return None


@functools.lru_cache(maxsize=None)
def _imports(name: str, text: str) -> frozenset[str] | None:
    """Paths under Tests/ that loading the file `name` loads, or None when it
    does not parse.

    Covers `Tests.*` absolute imports, relative imports, the importer's own
    package `__init__.py` files and every package `__init__.py` on the way.
    Nested imports count, and so do the imports of a child script a test
    embeds as a string (docstrings excluded). A bare `import mod` counts as
    the module beside the importer. pyproject runs pytest with
    `--import-mode=importlib`, which puts no test directory on sys.path, so
    this over-approximates (toward more tests); child scripts that add their
    own directory do import that way. Paths no file has are kept, so a
    deleted module still counts.
    """
    tree = _parse(text)
    if tree is None:
        return None
    here = list(Path(name).parent.parts)
    paths: set[str] = set()

    def add(parts: list[str]) -> None:
        for end in range(1, len(parts) + 1):
            base = "/".join(parts[:end])
            paths.update((f"{base}.py", f"{base}/__init__.py"))

    add(here)
    trees = [tree]
    docstrings = set()
    for node in (node for tree in trees for node in ast.walk(tree)):
        if isinstance(node, DOCUMENTED) and node.body:  # ast.walk: parents first
            first_statement = node.body[0]
            if isinstance(first_statement, ast.Expr):
                docstrings.add(id(first_statement.value))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "import" in node.value and id(node) not in docstrings:
                script = textwrap.dedent(node.value)
                child = _parse(script)
                # A template with placeholders: its import lines, one by one.
                lines = [] if child else script.splitlines()
                imports = [line.strip() for line in lines]
                imports = [
                    line for line in imports if line.startswith(("import ", "from "))
                ]
                for sub in [child, *map(_parse, imports)]:  # a child script
                    if sub is not None:
                        trees.append(sub)
            continue
        if isinstance(node, ast.Import):
            specs = [(0, alias.name, []) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            specs = [(node.level, node.module or "", [a.name for a in node.names])]
        else:
            continue
        for level, module, names in specs:
            dotted = module.split(".") if module else []
            if level:
                base = here[: len(here) - level + 1] + dotted
            elif dotted[:1] == ["Tests"]:
                base = dotted
            else:
                base = here + dotted  # a bare import of a module beside the importer
            add(base)
            for alias in names:
                add([*base, alias])  # `from pkg import mod` loads pkg/mod.py
    return frozenset(paths)


def _parse(text: str) -> ast.Module | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # invalid escapes in test strings
            return ast.parse(text)
    except (SyntaxError, ValueError):
        return None


def _token_index(corpus: dict[str, str]) -> dict[str, list[str]]:
    """Each word in the Tests tree -> the files containing it, in corpus order."""
    index: dict[str, list[str]] = {}
    for name, text in corpus.items():
        for word in set(re.findall(r"\w+", text)):
            index.setdefault(word, []).append(name)
    return index


def _word(name: str) -> re.Pattern[str]:
    """`name` as a whole word: not inside a longer file, module or folder name
    (`guard.py` in `focus_guard.py`, `interop` in `interop-password`)."""
    return re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])")


def _component_before(text: str, start: int) -> str | None:
    """The quoted path component right before the quoted folder at `start`:
    `skills` in `"skills" / "review"`, or in a join's `"skills", "review"`. It
    looks on the folder's line, or on the line above (less a `#` comment) when
    the folder opens its line. A comma separates parts only in a join call."""
    line = text.rfind("\n", 0, start) + 1
    head = text[line:start]
    if not head.endswith(("'", '"')):
        return None
    head = head[:-1].rstrip()
    if not head and line:
        above = text.rfind("\n", 0, line - 1) + 1
        head = re.sub(r"#[^'\"\n]*$", "", text[above : line - 1]).rstrip()
    part = re.search(r"""["']([\w.-]+)["']\s*([/,])$""", head)
    if part is None or (
        part.group(2) == ","
        and not re.search(r"join(?:path)?\([^()]*$", head[: part.start()])
    ):
        return None
    return part.group(1)


def _readers(
    path: str,
    corpus: dict[str, str],
    index: dict[str, list[str]],
    common: bool = False,
) -> list[str]:
    """Files that name `path`, in corpus order: by its file name as a whole
    word, or for a `.py` by module name too (data a test reads; a helper a test
    runs by path or -m). A `.py` helper's precise readers (_names_path) win
    when it has any. Otherwise a `common` file name (one other tracked files
    under Tests/ share) needs its folder right before the name, or the folder
    as a quoted literal of its own with its parent folder also named. A
    Tests/CI file counts only if precise: its synthetic fixtures reuse names.
    """
    target = Path(path)
    names = [target.name]
    if path.endswith(".py"):
        names.append(path[:-3].replace("/", "."))
    pool: set[str] = set()
    for name in names:  # every word of a name is a word of a file naming it
        words = re.findall(r"\w+", name)
        pool.update(min((index.get(w, []) for w in words), key=len, default=[]))
    patterns = [_word(name) for name in names]
    readers = [
        f
        for f in sorted(pool)
        if f != path and any(pattern.search(corpus[f]) for pattern in patterns)
    ]
    precise = [f for f in readers if _names_path(f, corpus[f], path)]
    if path.endswith(".py") and precise:
        readers = precise
    elif common:
        # `age_v1/README.md` or `"age_v1" / "README.md"`; or a list of fixture
        # folders (`"executing-plans"`) in a file naming their parent folder too.
        folder, parent = target.parent.name, target.parent.parent.name
        # A longer path before the folder must go through the grandparent:
        # `skills/review/SKILL.md` is not `custom/review/SKILL.md`.
        through = rf"|(?<![\w-]){re.escape(parent)}/" if parent else ""
        beside = re.compile(
            rf"""(?:(?<![\w./-]){through}){re.escape(folder)}[\s'"/,)(]+"""
            rf"""{re.escape(target.name)}(?![\w-])"""
        )
        listed = re.compile(rf"""["']{re.escape(folder)}["']""")

        # A quoted component before the folder (`"skills" / "review"`) is a
        # longer path too, so it must be the grandparent.
        def named_beside(text: str) -> bool:
            for match in beside.finditer(text):
                if parent and text.startswith(f"{parent}/", match.start()):
                    return True  # already through the grandparent
                if _component_before(text, match.start()) in (None, parent):
                    return True
            return False

        readers = [
            f
            for f in readers
            if named_beside(corpus[f])
            or (
                listed.search(corpus[f])
                and parent not in ("", "Tests")
                and bool(_word(parent).search(corpus[f]))
            )
        ]
    return [f for f in readers if not f.startswith("Tests/CI/") or f in precise]


def _module_name(path: str) -> str:
    """The dotted module an application file is imported as (a package for
    its `__init__.py`)."""
    module = path[:-3].replace("/", ".")
    return module.removesuffix(".__init__")


def _module_readers(
    module: str, corpus: dict[str, str], index: dict[str, list[str]]
) -> list[str]:
    """Files under Tests/ that import `module` or name it, in corpus order: the
    dotted name as a whole word (`import a.b`, `from a.b import x`, a
    monkeypatch target `"a.b.f"`), or `from a import b`. A removed module's
    readers fail to load or patch it (TASK-43230 review M1)."""
    package, _, last = module.rpartition(".")
    dotted = _word(module)
    # `from <package> import` is the only spelling of the from-import checked
    # below (spaces or a line join may sit between its tokens), so a file
    # without it is not parsed: a changed module named `config` would otherwise
    # parse every file holding that word (TASK-45217).
    spaced = r"(?:\s|\\)*\.(?:\s|\\)*".join(map(re.escape, package.split(".")))
    from_package = re.compile(rf"\bfrom(?:\s|\\)+{spaced}(?:\s|\\)+import\b")
    readers = []
    for name in index.get(last, []):
        text = corpus[name]
        if dotted.search(text):
            readers.append(name)
            continue
        if not from_package.search(text):
            continue
        tree = _parse(text)
        if tree is not None and any(
            isinstance(node, ast.ImportFrom)
            and not node.level
            and node.module == package
            and any(alias.name == last for alias in node.names)
            for node in ast.walk(tree)
        ):
            readers.append(name)
    return readers


def _gated_seconds(root: Path, census: list[str]) -> dict[str, float] | None:
    """Seconds per UI-gate test file in the light job: the recorded serial
    seconds of its census entries (UI_DURATIONS), summed, plus
    GATED_PROCESS_SECONDS for its own pytest process. A file with an entry
    the recording has not timed costs infinity, so it never fits a budget:
    no file is run on a guessed cost. None when the recording cannot be read."""
    try:
        rows = json.loads(_read(root / UI_DURATIONS))["entries"]
        if not isinstance(rows, dict):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    cost: dict[str, float] = {}
    for entry in census:
        row = rows.get(entry)
        seconds = row.get("seconds") if isinstance(row, dict) else None
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            seconds = math.inf
        name = entry.split("::", 1)[0]
        cost[name] = cost.get(name, GATED_PROCESS_SECONDS) + seconds
    return cost


def _folder_readers(
    path: str,
    corpus: dict[str, str],
    index: dict[str, list[str]],
    folders: collections.Counter[str],
) -> list[str]:
    """Files that name the folder holding `path` as a quoted literal: a test
    that copies a fixture package by its folder (`interop_package("cursor-guard")`).
    Only a distinctive folder counts: one with a `-` or a digit in its name,
    below a top-level folder, that no other tracked folder shares. Measured on
    the tree, every wider form (domain words such as `rules` or `watchlists`,
    or ancestors further up) admitted hundreds of unrelated readers."""
    folder = Path(path).parent.name
    if len(Path(path).parts) < 4 or not re.search(r"[-\d]", folder):
        return []
    if folders[folder] > 1:
        return []
    literal = re.compile(rf"""["']{re.escape(folder)}["']""")
    words = re.findall(r"\w+", folder)
    pool = min((index.get(w, []) for w in words), key=len, default=[])
    return [
        f
        for f in pool
        if f != path and not f.startswith("Tests/CI/") and literal.search(corpus[f])
    ]


def _names_path(reader: str, text: str, path: str) -> bool:
    """Whether `reader` names `path` precisely: a quoted literal with a
    directory that the path ends with, its module name, or its file name from
    beside it (not just a common file name)."""
    target = Path(path)
    name = re.escape(target.name)
    for literal in re.findall(rf"""["']([^"'\n]*/{name})["']""", text):
        if f"/{path}".endswith("/" + re.sub(r"^(?:\.{1,2}/)+", "", literal)):
            return True
    if target.suffix == ".py" and _word(path[:-3].replace("/", ".")).search(text):
        return True
    return Path(reader).parent == target.parent and bool(
        _word(target.name).search(text)
    )


def _importers(
    path: str,
    corpus: dict[str, str],
    counts=_is_test_file,
    first: list[str] | None = None,
    index: dict[str, list[str]] | None = None,
    shared: collections.Counter[str] | None = None,
) -> list[str]:
    """Files under Tests/ that load `path`, transitively, breadth first in corpus
    order: direct importers (or `first`, such as a data file's readers) before
    theirs. Every file is followed, but the search stops once IMPORTER_CAP + 1
    of them satisfy `counts`. A file that does not parse counts as an
    importer, which errs toward more tests. `index` is _token_index(corpus);
    `shared` counts each file name among the tracked files (see select_changes),
    for the common-name rule of a helper met on the way.
    """
    index = _token_index(corpus) if index is None else index
    if shared is None:
        shared = collections.Counter(Path(name).name for name in corpus)
    found: list[str] = []
    seen = {path}
    count = 0
    queue = [path]
    for current in queue:  # appended to while iterating: breadth first
        init = Path(current).name == "__init__.py"
        token = Path(current).parent.name if init else Path(current).stem
        package = f"{Path(current).parent.as_posix()}/"
        # Only files with the module's name as a word can import it; a package's
        # own files load its __init__.py without naming it.
        named = index.get(token, [])
        if init:
            named = sorted({*named, *(n for n in corpus if n.startswith(package))})
        if current == path and first is not None:
            level = iter(first)
        else:
            level = (name for name in named if _loads(name, corpus[name], current))
            if current != path and not _is_test_file(current):
                # A helper met on the way that nothing imports: the files that
                # name it run it (a child process, a spec-loaded file).
                lead = next(level, None)
                level = (
                    itertools.chain([lead], level)
                    if lead
                    else iter(
                        _readers(current, corpus, index, shared[Path(current).name] > 1)
                    )
                )
        for name in level:
            if name in seen:
                continue
            seen.add(name)
            found.append(name)
            queue.append(name)
            count += bool(counts(name))
            if count > IMPORTER_CAP:
                return found
    return found


def _loads(name: str, text: str, target: str) -> bool:
    imported = _imports(name, text)
    return imported is None or target in imported


# The Tests tree's text, word index and conftest closure, built once per root and
# tree state. CI calls select_changes once; Tests/CI calls it on the repository
# dozens of times, and each call re-read ~6,000 files and re-indexed them (5-10 s
# a call), which took test_tiered_ci.py from ~40 s to ~5.6 min in the PR Fast
# Lane once #3837 landed. Callers only read these.
_TREES: dict[Path, tuple[tuple[tuple[str, int, int, int, int], ...], dict]] = {}

# Whether a rewrite shows in a file's st_ctime. Not on Windows, where that is
# the creation time and a quick same-size rewrite can leave mtime as it was too.
CTIME_SHOWS_REWRITES = os.name != "nt"


def _tree_cache(root: Path) -> dict:
    # A rewrite changes ctime even when mtime is set back or lands in the same
    # coarse tick, and a replace changes the inode. Not caught: a rewrite of
    # the same size within one ctime tick (no test here writes that fast).
    # Where ctime does not show a rewrite, every call reads the files again and
    # keeps the derived index only if they read the same.
    files = sorted((root / "Tests").rglob("*.py"))
    stamp = tuple(
        (str(f), st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
        for f in files
        for st in [f.stat()]
    )
    cached = _TREES.get(root)
    if cached is None or cached[0] != stamp or not CTIME_SHOWS_REWRITES:
        # Keyed as git prints paths (forward slashes, on Windows too) and
        # sorted, so every machine draws the same sample.
        corpus = dict(sorted((f.relative_to(root).as_posix(), _read(f)) for f in files))
        same = cached is not None and cached[1]["corpus"] == corpus
        cached = _TREES[root] = (stamp, cached[1] if same else {"corpus": corpus})
    return cached[1]


def _conftest_loaded(corpus: dict[str, str]) -> set[str]:
    """Paths a conftest.py loads, transitively: they run at the start of every
    suite below that conftest, as it does. Missing paths count (see _imports)."""
    loaded: set[str] = set()
    queue = [name for name in corpus if Path(name).name == "conftest.py"]
    for name in queue:  # appended to while iterating
        for path in _imports(name, corpus[name]) or ():
            if path not in loaded:
                loaded.add(path)
                if path in corpus:
                    queue.append(path)
    return loaded


def _run_words(step: str) -> list[str]:
    """Shell words of a workflow step's `run:` script (never its name or env)."""
    match = re.search(r"(?m)^(?:[ ]{8})?run:[ \t]*(.*)$", step)
    if not match:
        return []
    lines = [match.group(1).lstrip("|>-")]
    for line in step[match.end() :].splitlines()[1:]:
        if line.strip() and not line.startswith(" " * 9):
            break  # the next key of this step
        lines.append(line)
    script = "\n".join(lines).replace("\\\n", " ")
    try:
        return shlex.split(script, comments=True)
    except ValueError:  # an unbalanced quote: fall back to plain words
        script = re.sub(r"(?m)(^|\s)#.*$", r"\1", script)
        return [re.sub(r"[\"']", "", word) for word in script.split()]


def _lanes(root: Path) -> tuple[dict[str, set[str]], set[str], set[str]]:
    """What the PR lanes run: target -> step ids, the ids they deselect, and the
    targets other jobs (push to dev, nightly) name."""
    path = root / LANE_WORKFLOW
    workflow = _read(path) if path.is_file() else ""
    parts = re.split(r"(?m)^  ([A-Za-z0-9_-]+):[ \t]*\n", workflow)
    jobs = dict(zip(parts[1::2], parts[2::2], strict=True))
    needs = re.search(r"needs:\s*\[([^\]]*)\]", jobs.get("derived-artifacts", ""))
    lane_jobs = (
        {n.strip() for n in needs.group(1).split(",")} - NOT_LANES if needs else set()
    )
    steps: dict[str, set[str]] = {}
    deselected: set[str] = set()
    other: set[str] = set()
    for job, body in jobs.items():
        for number, step in enumerate(re.split(r"(?m)^      - ", body)):
            words = _run_words(step)
            for previous, word in zip(["", *words], words, strict=False):
                if job in lane_jobs and word.startswith("--deselect="):
                    deselected.add(word.split("=", 1)[1])
                elif job in lane_jobs and previous == "--deselect":
                    deselected.add(word)
                elif not word.startswith("Tests/") or previous == "--deselect":
                    continue
                elif job in lane_jobs:
                    steps.setdefault(word, set()).add(f"{job}#{number}")
                else:
                    other.add(word)
    census = root / UI_CENSUS
    if census.is_file():
        for line in _read(census).splitlines():
            if line.strip().startswith("Tests/"):
                steps.setdefault(line.strip(), set()).add("ui-census")
    return steps, deselected, other


def _names(path: str, targets: set[str]) -> set[str]:
    return {t for t in targets if t == path or t.startswith(path + "::")}


def select_changes(
    changes: list[tuple[str, str]],
    root: Path,
    untrusted: str = "No trustworthy change range",
) -> dict:
    """Return a nonempty, deterministic sanity-check list; never the full run.

    TASK-43230: each reason that once sent the PR broad is kept as a `broad
    input` note, and the plan goes on to run what the light job can run. An
    empty change list is noted as `untrusted` (TASK-42809 names the commit).
    """
    # The reasons the full run once covered on the PR, in the order found.
    broad: list[str] = []
    if not changes:
        broad.append(untrusted)

    @functools.cache
    def tree() -> dict:
        return _tree_cache(root)

    def tests_corpus() -> dict[str, str]:
        return tree()["corpus"]

    def conftest_loaded() -> set[str]:
        if "loaded" not in tree():
            tree()["loaded"] = _conftest_loaded(tests_corpus())
        return tree()["loaded"]

    steps, deselected, other = _lanes(root)
    step_set = set(steps)
    lane_dirs = {
        t
        for t in steps
        if "::" not in t and not t.endswith(".py") and (root / t).is_dir()
    }

    def lane_nodes(path: str) -> set[str]:
        """The node ids the PR lanes run this file by; empty means run it whole."""
        named = _names(path, step_set)
        if path in named or any(
            path.startswith(d.rstrip("/") + "/") for d in lane_dirs
        ):
            return set()
        return named

    def lane_reason(path: str) -> str | None:
        """Why the light job cannot run this test file as the PR lanes do, or None."""
        # TASK-43740: a node deselected in one step and run by another (the
        # Console P0 gate's traced profile) still runs in a lane, so only a
        # deselect no lane runs keeps the file from the light job.
        if _names(path, deselected) - step_set:
            return f"Test file a PR lane runs with deselected nodes: {path}"
        if not _names(path, step_set) and _names(path, other):
            return f"Test file only push or nightly jobs run: {path}"
        if len(set().union(*(steps[t] for t in lane_nodes(path)))) > 1:
            return f"Test file split across PR lane steps: {path}"
        return None

    @functools.cache
    def runnable(path: str) -> bool:
        """A related file the light job can run; Tests/CI runs whole anyway."""
        return (
            _is_test_file(path)
            and not path.startswith("Tests/CI/")
            and not _full_reason("M", path)
            and not lane_reason(path)
        )

    @functools.cache
    def laned(path: str) -> bool:
        """A PR lane runs it: whole, by node or through a lane directory."""
        return bool(_names(path, step_set)) or any(
            path.startswith(d.rstrip("/") + "/") for d in lane_dirs
        )

    def sampleable(path: str) -> bool:
        return runnable(path) and laned(path)

    def token_index() -> dict[str, list[str]]:
        if "index" not in tree():
            tree()["index"] = _token_index(tests_corpus())
        return tree()["index"]

    @functools.cache
    def tracked() -> tuple[str, ...]:
        """The tracked files under Tests/, once per plan. Outside a git checkout,
        when git lists no Tests files (a root inside another repository), or with
        no git binary: the files on disk."""
        try:
            listed = subprocess.run(
                ["git", "-C", str(root), "ls-files", "-z", "--", "Tests"],
                capture_output=True,
                # A hook's GIT_DIR would point at another repository's index.
                env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
            )
            output = "" if listed.returncode else listed.stdout.decode(errors="replace")
        except OSError:  # no git binary
            output = ""
        paths = [n for n in output.split("\0") if n]
        if not paths:
            paths = [
                f.relative_to(root).as_posix()
                for f in (root / "Tests").rglob("*")
                if "__pycache__" not in f.parts and f.is_file()
            ]
        return tuple(paths)

    deleted = collections.Counter(
        Path(p).name for s, p in changes if s == "D" and p.startswith("Tests/")
    )

    @functools.cache
    def shared() -> collections.Counter[str]:
        """How many files share each file name (LICENSE, SKILL.md): the tracked
        ones, plus those the PR deletes, which the tree no longer has."""
        return collections.Counter(Path(n).name for n in tracked()) + deleted

    @functools.cache
    def folders() -> collections.Counter[str]:
        """How many tracked folders under Tests/ share each folder name."""
        return collections.Counter(
            p.name for p in {p for n in tracked() for p in Path(n).parents} if p.name
        )

    def shorten(items: list[str], keep: int) -> str:
        """At most `keep` items, so a large PR's reason stays readable."""
        more = f", ... and {len(items) - keep} more" if len(items) > keep else ""
        return ", ".join(items[:keep]) + more

    # The input order must not matter; sorted by path, as git prints them.
    changes = sorted(changes, key=lambda change: (change[1], change[0]))
    # The inputs that once sent the PR broad: one note per path, first reason
    # wins, as the early returns did (TASK-43230).
    for status, path in changes:
        reason = _full_reason(status, path)
        if reason is None and path.startswith("Tests/") and path.endswith(".py"):
            if path in conftest_loaded():
                reason = f"Loaded by conftest.py: {path}"
            elif (
                _is_test_file(path)
                and status != "D"
                and not path.startswith("Tests/CI/")
            ):
                reason = lane_reason(path)
        elif (
            reason is None
            and status != "D"
            and path.startswith("tldw_chatbook/")
            and path.endswith(".py")
        ):
            source = root / path
            if source.is_file() and SCHEMA_TEXT.search(_read(source)):
                reason = f"Schema code: {path}"
        if reason:
            broad.append(reason)

    targets = set(BASE_TESTS)
    changed: list[str] = []  # the PR's own changed test files, kept first
    samples: list[dict] = []  # per changed module or data file (see below)
    product: list[str] = []  # added or modified application modules (TASK-45217)
    for status, path in changes:
        subsystem = next((key for key in SUBSYSTEM_TESTS if path.startswith(key)), None)
        # A removed module too: its subsystem smoke is the check that its
        # importers still load (TASK-43230; it used to go broad).
        if subsystem and Path(path).suffix in {".py", ".tcss"}:
            targets.update(SUBSYSTEM_TESTS[subsystem])
            targets.update(
                guard for guard, inputs in FIRST_SEND_GUARDS.items() if path.startswith(inputs)
            )
        if status != "D":
            targets.update(HARNESS_SUITES.get(path, ()))
        first = None
        found = []
        kind = "importers"
        if (
            status == "D"
            and path.startswith("tldw_chatbook/")
            and path.endswith(".py")
        ):
            # A removed application module: the Tests files that still import
            # or name it, and theirs, as for a test helper (TASK-43230 review
            # M1). A dangling import then fails in the light job as a real
            # ImportError, which a static check would only guess at.
            first = _module_readers(_module_name(path), tests_corpus(), token_index())
            if first:
                found = _importers(
                    path, tests_corpus(), sampleable, first, token_index(), shared()
                )
        elif not path.startswith("Tests/"):
            if (
                status in {"A", "M"}
                and path.startswith("tldw_chatbook/")
                and path.endswith(".py")
            ):
                product.append(path)  # its UI-gate importers, below (TASK-45217)
            continue  # docs, backlog, census files and other sources: smoke only
        else:
            # Only an own file the light job can run: one no lane runs whole, or
            # one a lane deselects from, splits or runs only on push or nightly,
            # is a `broad input` note instead (TASK-43230).
            if status != "D" and runnable(path):
                changed.append(path)
            if path.endswith(".py"):
                found = _importers(
                    path, tests_corpus(), sampleable, None, token_index(), shared()
                )
        if path.startswith("Tests/") and not found and not _is_test_file(path):
            kind = "readers"
            # Test data, or a helper nothing imports (a child process or a
            # spec-loaded file): the files that name it read or run it.
            common = shared()[Path(path).name] > 1
            first = _readers(path, tests_corpus(), token_index(), common)
            loading = next(
                (
                    f
                    for f in first
                    if (f in conftest_loaded() or Path(f).name == "conftest.py")
                    and _names_path(f, tests_corpus()[f], path)
                ),
                None,
            )
            if loading:
                broad.append(f"Named at conftest time by {loading}: {path}")
            if not first:  # a fixture a test copies by its folder
                first = _folder_readers(path, tests_corpus(), token_index(), folders())
                loading = next(
                    (
                        f
                        for f in first
                        if f in conftest_loaded() or Path(f).name == "conftest.py"
                    ),
                    None,
                )
                if loading:
                    broad.append(f"Named at conftest time by {loading}: {path}")
            if first:
                found = _importers(
                    path,
                    tests_corpus(),
                    sampleable,
                    first,
                    token_index(),
                    shared(),
                )
        # Run the files that depend on it. With more runnable ones than
        # IMPORTER_CAP, sample only those a PR lane runs (a subset of the full
        # run); unlaned ones have no known health on the PR's platform.
        tests = [f for f in found if _is_test_file(f)]
        in_ci = any(f.startswith("Tests/CI/") for f in tests)
        tests = [f for f in tests if not f.startswith("Tests/CI/")]
        run = [f for f in tests if runnable(f)]
        sampling = len(run) > IMPORTER_CAP
        sample = [f for f in run if laned(f)][:IMPORTER_CAP] if sampling else run
        samples.append(
            {
                "path": path,
                "kind": kind,
                "sample": sample,
                "sampling": sampling,
                "laned": sum(map(sampleable, run)),
                "unlaned": len(run) - sum(map(laned, run)) if sampling else 0,
                "skipped": len(tests) - len(run),
                "in_ci": in_ci,
                "tests": len(tests),
                "found": bool(found),
                "test": _is_test_file(path),
                # Laned dependents the light job cannot run: only the full run
                # reaches them, which matters if nothing laned runs here instead.
                "blocked": [
                    f
                    for f in tests
                    if not runnable(f) and (laned(f) or _names(f, other))
                ],
            }
        )
    changed.sort()
    own: list[str] = []
    # A change with dependents only the full run reaches gets its first laned
    # dependent first, ahead of the PR's own files, so a cut alone cannot leave
    # it with nothing laned (see the check below); sampled ones count toward
    # the 8.
    led = 0
    for e in samples:
        lead = next((f for f in e["sample"] if laned(f)), None)
        sampled = e["sampling"] and lead not in changed  # the PR's own file is not
        if e["blocked"] and lead and lead not in own and len(own) < LIGHT_FILE_CAP:
            if sampled and led >= IMPORTER_CAP:
                continue  # the 8 sampled files are spent: the check below notes it
            own.append(lead)
            led += sampled
    own += [f for f in changed if f not in own][: LIGHT_FILE_CAP - len(own)]

    def share(entries: list[dict], limit: int) -> None:
        """Add the samples' files in turn: each one's first, then each second."""
        for rank in range(IMPORTER_CAP):
            for entry in entries:
                sample = entry["sample"]
                if rank < len(sample) and sample[rank] not in own and len(own) < limit:
                    own.append(sample[rank])

    share([e for e in samples if not e["sampling"]], LIGHT_FILE_CAP)
    budget = min(LIGHT_FILE_CAP, len(own) + IMPORTER_CAP - led)  # 8 sampled in all
    share([e for e in samples if e["sampling"]], budget)
    # After the cuts: blocked dependents and nothing laned that runs in their place.
    for e in samples:
        if e["blocked"] and not e["in_ci"]:
            if not any(laned(f) for f in e["sample"] if f in own):
                blocked = shorten(e["blocked"], 3)
                broad.append(
                    f"Only the full run reaches the laned dependents of {e['path']}: "
                    + blocked
                )
    # A changed or deleted conftest.py starts every suite below it, so at least
    # one test file below it runs (TASK-43230 review I1: ten Tests directories
    # otherwise ran only the base smoke set, none of it under their conftest).
    # A smoke file there first; else the first one, by path, that a PR lane
    # runs and the light job can run, within the 20-file cap. Where no PR lane
    # runs a test below it, the full run never did either: a plain note.
    smoke = sorted({*BASE_TESTS, *itertools.chain(*SUBSYSTEM_TESTS.values())})
    notes = []
    for _, path in changes:
        if not path.startswith("Tests/") or Path(path).name != "conftest.py":
            continue
        below = f"{Path(path).parent.as_posix()}/"
        selected = {t.split("::", 1)[0] for t in targets} | set(own)
        if any(t.startswith(below) for t in selected):
            continue
        pick = next((t for t in smoke if t.startswith(below)), None)
        if pick:
            targets.add(pick)
        else:
            pick = next(
                (f for f in tests_corpus() if f.startswith(below) and sampleable(f)),
                None,
            )
            if not pick and any(f.startswith(below) and laned(f) for f in tests_corpus()):
                broad.append(f"Only the full run runs a test below {path}")
                continue
            if not pick:
                notes.append(
                    f"no PR lane runs a test below {path}; only the release run covers it"
                )
                continue
            if len(own) >= LIGHT_FILE_CAP:
                broad.append(f"No slot left for a test below {path}")
                continue
            own.append(pick)
        notes.append(f"{pick.split('::', 1)[0]} runs below {path}")
    # TASK-45217: the UI-gate files that import a changed application module,
    # last, so they take only the room and the seconds nothing else used. With
    # UI source in the change the UI lane runs the whole census instead.
    census = [t for t, ids in steps.items() if "ui-census" in ids]
    ui_source = any(p.startswith(UI_SOURCE_PREFIXES) for _, p in changes)
    if product and census and not ui_source:
        cost = _gated_seconds(root, census)
        if cost is None:
            notes.append(f"UI-gate importers not run: {UI_DURATIONS} could not be read")
            cost = {}
        queues = []  # per changed module: its census readers, cheapest first
        gated: set[str] = set()
        for path in product:
            module = _module_name(path)
            # Only a census file can be picked, so only census files are searched.
            last = module.rpartition(".")[2]
            named = {last: [f for f in token_index().get(last, []) if f in cost]}
            readers = _module_readers(module, tests_corpus(), named)
            gated.update(readers)
            queues.append(iter(sorted(readers, key=lambda f: (cost[f], f))))
        left = float(GATED_BUDGET_SECONDS)
        while queues and len(own) < LIGHT_FILE_CAP:
            more = []
            for queue in queues:  # in turn: each module's next cheapest file
                if len(own) >= LIGHT_FILE_CAP:
                    break
                name = next((f for f in queue if f not in own and runnable(f)), None)
                if name is None or cost[name] > left:
                    continue  # nothing more of this module's fits
                own.append(name)
                left -= cost[name]
                more.append(queue)
            queues = more
        if gated:
            note = (
                f"ran {len(gated & set(own))} of {len(gated)} UI-gate files that import"
                f" the changed application modules ({GATED_BUDGET_SECONDS} s budget)"
            )
            # Left out until the recording is refreshed, not for their cost: the
            # files that could have been dealt had they been timed. When the deal
            # ended at the file cap they might not have been, so none is counted.
            untimed = sum(cost[f] == math.inf and runnable(f) for f in gated - set(own))
            if untimed and len(own) < LIGHT_FILE_CAP:
                note += f", {untimed} left out as not yet timed in {UI_DURATIONS}"
            notes.append(note)
    for e in samples:
        ran = sum(f in own for f in e["sample"])
        path, kind = e["path"], e["kind"]
        more = "+" if e["laned"] > IMPORTER_CAP else ""
        if not e["found"] and e["test"]:
            continue  # a test file nothing imports: it runs itself
        if not e["found"]:
            note = f"nothing imports or names {path}"
        elif not e["sample"] and e["in_ci"]:
            note = f"Tests/CI covers {path}"
        elif not e["tests"]:
            note = f"no test file depends on {path}"
        elif not e["sample"]:
            note = f"no PR lane runs a dependent of {path}"
            if e["tests"]:
                files = "file" if e["tests"] == 1 else "files"
                note += f"; only the release run covers its {e['tests']} test {files}"
        elif e["sampling"]:
            note = (
                f"sampled {ran} of {e['laned']}{more} {kind} of {path} a PR lane runs"
            )
            if e["unlaned"]:
                note += f", skipping {e['unlaned']}{more} no PR lane runs"
        elif ran < len(e["sample"]) or e["skipped"]:
            note = f"sampled {ran} of {len(e['sample'])} {kind} of {path}"
        else:
            continue
        if e["skipped"] and e["sample"]:
            note += f", skipping {e['skipped']} the light job cannot run"
        notes.append(note)
    cut = [f for f in changed if f not in own]
    dropped = {e["sampling"] for e in samples for f in e["sample"] if f not in own}
    if True in dropped and budget < LIGHT_FILE_CAP:
        notes.insert(0, f"{IMPORTER_CAP} sampled files in all")
    elif True in dropped:
        dropped.add(False)  # the 20-file cap cut the samples too
    if cut or False in dropped:
        unrun = f", not running the PR's own {shorten(cut, 5)}" if cut else ""
        notes.insert(0, f"cut to {LIGHT_FILE_CAP} test files{unrun}")
    # First what the full run once covered on the PR (TASK-43230), capped.
    held = [f"broad input: {reason}" for reason in broad[:BROAD_NOTES]]
    if len(broad) > BROAD_NOTES:
        held.append(f"... and {len(broad) - BROAD_NOTES} more broad inputs")
    notes = [*held, *notes]
    if len(notes) > 10:
        notes = [*notes[:10], f"... and {len(notes) - 10} more notes"]
    whole: set[str] = set()
    for path in own:
        nodes = lane_nodes(path)
        if nodes:
            targets |= nodes  # the lanes run this file only by node: never whole
        else:
            whole.add(path)  # run whole, as a lane does (or as no lane does yet)
    targets |= whole
    # A file selected whole must not be narrowed to its own smoke nodes
    # (pytest collapses `f f::n` to `f::n`).
    targets = {t for t in targets if "::" not in t or t.split("::", 1)[0] not in whole}
    for target in targets:
        if not (root / target.split("::", 1)[0]).is_file():
            raise ValueError(f"Selected test does not exist: {target}")
    sampled = "".join(f"{note}; " for note in notes)  # what ran, skipped or was cut
    return {
        "full": False,
        "targets": sorted(targets),
        "reason": f"Sanity checks; {sampled}nightly and release runs are the broad gates",
        # Every input the full run once covered on the PR, for preflight's
        # annotations (the reason holds the first BROAD_NOTES of them).
        "broad": broad,
    }


def changed_paths(base: str, head: str) -> list[tuple[str, str]]:
    """Include both sides of moves as deletion/addition; never hide a removal."""
    if not all(re.fullmatch(r"[0-9a-f]{40}", ref) for ref in (base, head)):
        raise ValueError("Expected immutable commit SHAs")
    # Checkout needs the tested merge and its base, not the repository's history.
    # Fetch only the immutable base if a shallow checkout did not include it.
    if subprocess.run(
        ["git", "cat-file", "-e", f"{base}^{{commit}}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode:
        subprocess.run(
            ["git", "fetch", "--no-tags", "--depth=1", "origin", base],
            check=True,
            capture_output=True,
        )
    result = subprocess.run(
        ["git", "diff", "--no-renames", "--name-status", "-z", base, head],
        check=True,
        capture_output=True,
    )
    fields = result.stdout.decode("utf-8").split("\0")
    if fields.pop() != "" or len(fields) % 2:
        raise ValueError("Malformed git diff")
    return list(zip(fields[::2], fields[1::2], strict=True))


def tested_base(head: str) -> str | None:
    """Return the commit a pull request's tested merge was built on.

    That is the merge's first parent, the base branch's tip when GitHub made
    the merge. The event's `pull_request.base.sha` is not that commit. GitHub
    does not move it when the base branch moves, nor on an ordinary push, so on
    a branch that has fallen behind, a diff from it also holds every commit the
    base branch gained since (TASK-42809). The parents are read from the commit
    object itself, which a shallow checkout has even where it cuts history off.

    Args:
        head: The full 40-character SHA of the tested commit (`GITHUB_SHA`).

    Returns:
        The first parent's SHA when `head` is a merge of exactly two commits;
        None otherwise, which callers treat as having no trustworthy range.

    Raises:
        ValueError: `head` is not a full lowercase commit SHA.
        subprocess.CalledProcessError: git cannot read the commit `head`.
    """
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ValueError("Expected immutable commit SHAs")
    commit = subprocess.run(
        ["git", "cat-file", "commit", head], check=True, capture_output=True
    ).stdout.decode("utf-8", errors="replace")
    header = commit.split("\n\n", 1)[0]  # a message may quote a parent line
    parents = re.findall(r"(?m)^parent ([0-9a-f]{40})$", header)
    return parents[0] if len(parents) == 2 else None


# A YAML anchor (`&name`), alias (`*name`) or merge key (`<<:`) as a node,
# outside a comment: a line in one job can then change another, so a hunk
# cannot be placed by indentation, and edited_jobs fails safe (review M2).
YAML_REFERENCE = re.compile(r"(?:^\s*(?:-\s+)?|:\s+|[\[,{]\s*)[&*][^\s,\[\]{}]+|<<\s*:")
# The line breaks YAML reads besides LF and CRLF: a lone CR, NEL, LINE
# SEPARATOR and PARAGRAPH SEPARATOR (by code point, so none is invisible here).
YAML_ONLY_BREAKS = tuple(map(chr, (0x0D, 0x85, 0x2028, 0x2029)))
# What may start at column 0 of a workflow: GitHub's top-level keys and YAML's
# document markers. Anything else there is a continuation line (of a quoted
# string or a flow collection) that _jobs_by_line would read as leaving `jobs:`.
WORKFLOW_TOP_LEVEL = re.compile(
    r"""(?:['"]?(?:name|run-name|on|permissions|env|defaults|concurrency|jobs)['"]?"""
    r"[ \t]*:(?:[ \t]|$)|(?:---|\.\.\.)[ \t]*$)"
)


def _jobs_by_line(lines: list[str]) -> list[str]:
    """The job each line of a workflow belongs to: the last two-space-indented
    key under the top-level `jobs:`, or "" outside it. Unlike `_lanes`, which
    splits the file at every two-space key (the children of `on:` too), it
    names a job only once `jobs:` opens."""
    owners: list[str] = []
    job, in_jobs = "", False
    for line in lines:
        if line[:1] not in ("", " ", "\t", "#"):  # a top-level key
            in_jobs, job = bool(re.match(r"jobs:[ \t]*(?:#.*)?$", line)), ""
        elif in_jobs:
            key = re.match(r"  ([A-Za-z0-9_-]+):[ \t]*(?:#.*)?$", line)
            if key:
                job = key.group(1)
        owners.append(job)
    return owners


def edited_jobs(
    base: str, head: str, path: str = LANE_WORKFLOW, watched: tuple[str, ...] = ()
) -> set[str]:
    """The jobs of the workflow at `path` whose lines the change adds, removes
    or rewrites: each side of every `-U0` hunk is read in its own version of the
    file. Raises when either version or the diff cannot be read, or when either
    version uses YAML anchors, aliases or merge keys, a line break other than
    LF or CRLF, a column-0 line that is not a workflow top-level key or comes
    after the top-level `jobs:` line, or names a `watched` job as a key
    (outside a comment) that is not read as that job's header."""
    # A hook's GIT_DIR would point at another repository (see `tracked`).
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], check=True, capture_output=True, env=env
        ).stdout.decode("utf-8")

    # Split on "\n" only, as git numbers lines (splitlines also breaks on \x85).
    # GitHub's YAML parser also breaks a line at a lone CR, NEL, U+2028 or
    # U+2029, and git does not: a job header after one would be read as part
    # of the job above it, so either version holding one fails safe (TASK-42839).
    texts = []
    for ref in (base, head):
        text = git("show", f"{ref}:{path}").replace("\r\n", "\n")
        other = next((brk for brk in YAML_ONLY_BREAKS if brk in text), None)
        if other is not None:
            raise ValueError(f"Line break git does not count: U+{ord(other):04X}")
        texts.append(text.split("\n"))
    for lines in texts:
        after_jobs = False
        for line in lines:
            if not line.lstrip().startswith("#") and YAML_REFERENCE.search(line):
                raise ValueError(f"YAML anchor, alias or merge key: {line.strip()}")
            # A continuation line at column 0 would end `jobs:` for
            # _jobs_by_line while GitHub reads on inside the job, even one
            # that starts like a key (`name: b"`). So before `jobs:` only a
            # top-level key may start there, and after it nothing (TASK-42839).
            if line[:1] not in ("", " ", "\t", "#"):
                if after_jobs or not WORKFLOW_TOP_LEVEL.match(line):
                    raise ValueError(
                        f"Column-0 line the locator would misread: {line.strip()[:60]}"
                    )
                after_jobs = bool(re.match(r"""['"]?jobs['"]?[ \t]*:""", line))
    sides = [_jobs_by_line(lines) for lines in texts]
    # A header GitHub reads and _jobs_by_line does not (a quoted key, jobs
    # indented by four spaces, a flow mapping) hands the job's lines to another
    # job or to none. So a version that names a watched job as a key anywhere
    # but never as a header it reads fails safe; a version without the job at
    # all (it predates the job, or a PR removes it) does not (TASK-42839).
    for lines, owners in zip(texts, sides, strict=True):
        for job in watched:
            key = re.compile(rf"(?<![\w.-])['\"]?{re.escape(job)}['\"]?[ \t]*:")
            if job not in owners and any(
                key.search(line) for line in lines if not line.lstrip().startswith("#")
            ):
                raise ValueError(f"{job} is a key not read as its job header")
    diff = git(
        "diff", "--no-ext-diff", "--no-color", "--no-renames", "-U0", base, head, "--", path
    )
    edited: set[str] = set()
    for hunk in re.finditer(r"(?m)^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", diff):
        for owners, start, count in (
            (sides[0], hunk.group(1), hunk.group(2)),
            (sides[1], hunk.group(3), hunk.group(4)),
        ):
            first = int(start)
            for number in range(first, first + int(count or 1)):
                edited.add(owners[number - 1])  # an IndexError fails safe in ui_lane
    return edited


def _dependency_manifest(path: str) -> bool:
    return "/" not in path and any(
        fnmatch.fnmatchcase(path, pattern) for pattern in UI_DEPENDENCY_MANIFESTS
    )


def project_dependencies_changed(base: str, head: str) -> bool:
    """Whether pyproject.toml's [project] dependencies differ between the two
    commits. Raises when either version cannot be read or parsed."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    sides = [
        tomllib.loads(
            subprocess.run(
                ["git", "show", f"{ref}:pyproject.toml"],
                check=True,
                capture_output=True,
                env=env,
            ).stdout.decode("utf-8")
        )
        .get("project", {})
        .get("dependencies")
        for ref in (base, head)
    ]
    return sides[0] != sides[1]


def ui_lane(changes: list[tuple[str, str]], base: str, head: str) -> tuple[bool, str]:
    """Whether a light dev PR also runs the UI Fast Lane, and why (TASK-43230).

    Fails safe: an empty change range, or anything the detection cannot read,
    runs the lane.
    """
    try:
        if not changes:
            return True, "No trustworthy change range"
        sources = sorted(p for _, p in changes if p.startswith(UI_SOURCE_PREFIXES))
        if sources:
            more = f", ... and {len(sources) - 3} more" if len(sources) > 3 else ""
            return True, "UI source: " + ", ".join(sources[:3]) + more
        deal = sorted(p for _, p in changes if p in UI_DEAL_FILES)
        if deal:
            return True, "UI lane deal: " + ", ".join(deal)
        for _, path in sorted(changes, key=lambda change: change[1]):
            if _dependency_manifest(path) and (
                path != "pyproject.toml" or project_dependencies_changed(base, head)
            ):
                return True, f"Dependency manifest: {path}"
        if any(path == LANE_WORKFLOW for _, path in changes):
            edited = edited_jobs(base, head, LANE_WORKFLOW, UI_LANE_JOBS)
            for job in UI_LANE_JOBS:
                if job in edited:
                    return True, f"An edit inside {job} in {LANE_WORKFLOW}"
        return False, "No UI source change"
    except Exception as error:  # fail safe: never skip the lane on a guess
        return True, f"UI change detection failed ({type(error).__name__}: {error})"


def _command(text: str, *, property_value: bool = False) -> str:
    """Escape a workflow command's message or property value, as the Actions
    toolkit does (`%`, CR and LF; a property also escapes `:` and `,`)."""
    text = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return text.replace(":", "%3A").replace(",", "%2C") if property_value else text


def broad_warnings(broad: list[str]) -> list[str]:
    """One `::warning` annotation per broad input, capped like the notes."""
    title = _command(BROAD_WARNING_TITLE, property_value=True)
    lines = [
        f"::warning title={title}::{_command(reason)}" for reason in broad[:BROAD_NOTES]
    ]
    if len(broad) > BROAD_NOTES:
        more = (
            f"... and {len(broad) - BROAD_NOTES} more broad inputs"
            " (see the CI tier summary)"
        )
        lines.append(f"::warning title={title}::{more}")
    return lines


def tier_summary(plan: dict, *, nightly: bool = False) -> str:
    """The job-summary section preflight writes: the tier, its reason and the
    UI lane decision, with every broad input (TASK-43230 review I2)."""
    if plan["full"] and plan["light"]:
        tier = "full, plus " + (
            "every smoke selection (nightly)"
            if nightly
            else "the PR's own selection (ci:full)"
        )
    elif plan["full"]:
        tier = "full"
    else:
        tier = "light, with the UI Fast Lane" if plan["ui"] else "light"
    if plan["full"]:
        ui = "runs with the full tier"
    else:
        ui = f"{'runs' if plan['ui'] else 'not added'} ({plan['ui_reason']})"
    lines = [
        f"## CI tier: {tier}",
        "",
        f"**Selection:** {plan['reason']}",
        "",
        f"**UI Fast Lane:** {ui}",
        "",
    ]
    if plan.get("broad"):
        note = (
            "more than the light job alone can check"
            if plan["full"]
            else "the full run once covered these; consider `ci:full`"
        )
        lines += [f"**Broad inputs** ({note}):", ""]
        lines += [f"- {reason}" for reason in plan["broad"]]
        lines.append("")
    return "\n".join(lines) + "\n"


def _pr_is_behind_base(
    repo: str, base_ref: str, head_sha: str, token: str | None
) -> tuple[bool, str | None]:
    """Return True only when GitHub confirms `head_sha` is strictly behind `base_ref`.

    Fail-safe: missing inputs, network errors, or non-JSON responses return
    (False, None) so the UI Fast Lane is never skipped on a guess.
    """
    if (
        not token
        or not base_ref
        or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
        or not re.fullmatch(r"[0-9a-f]{40}", head_sha)
    ):
        return False, None
    url = (
        f"https://api.github.com/repos/{repo}/compare/"
        f"{quote(base_ref, safe='')}...{head_sha}"
    )
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "tldw-chatbook-tier-policy",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if getattr(resp, "status", 200) != 200:
                return False, None
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return False, None
    behind_by = data.get("behind_by") if isinstance(data, dict) else None
    if isinstance(behind_by, int) and behind_by > 0:
        return True, f"PR head is {behind_by} commit(s) behind {base_ref}"
    return False, None


def light_shards(targets: list[str]) -> list[int]:
    """The dev-light matrix: a shard per LIGHT_SHARD_FILES files run_light.py runs."""
    files = {target.split("::", 1)[0] for target in ["Tests/CI", *targets]}
    return list(range(1, math.ceil(len(files) / LIGHT_SHARD_FILES) + 1))


def main() -> None:
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    kind = os.environ["GITHUB_EVENT_NAME"]
    enabled = os.environ.get("TIERED_ENABLED") == "true"
    pr = event.get("pull_request", {})
    # Force nightly/release/manual qualification, regardless of the opt-in.
    force_full = any(label.get("name") == "ci:full" for label in pr.get("labels", []))
    nightly = kind == "workflow_dispatch" and event.get("inputs", {}).get(
        "nightly"
    ) in (True, "true")
    light = enabled and (
        (kind == "pull_request" and pr.get("base", {}).get("ref") == "dev")
        or (kind == "push" and os.environ["GITHUB_REF"] == "refs/heads/dev")
    )
    plan = {
        "full": True,
        "targets": BASE_TESTS,
        "reason": "Broad policy or release/manual event",
    }
    # The full tier runs the UI lane anyway; `ui` adds it to the light tier.
    ui, ui_reason = False, "Not a light dev PR"
    if light and kind == "push":
        # PR qualification already covers the diff; this checks the merged tree.
        # Activation requires protected dev with PR-only updates (ADR-366).
        plan = {"full": False, "targets": BASE_TESTS, "reason": "Merged dev smoke"}
    elif light:
        # A dev pull request (a dev push took the branch above). What it changes
        # is the tested merge against the dev commit that merge was built on,
        # however far behind dev the branch is.
        head = os.environ["GITHUB_SHA"]
        base = tested_base(head)
        if base is None:
            # No trustworthy range, as for an empty one (TASK-43230): the smoke
            # set, a `broad input` note and the UI lane, never the full run.
            untrusted = f"No trustworthy change range: {head} is not a two-parent merge"
            plan = select_changes([], Path.cwd(), untrusted=untrusted)
            ui, ui_reason = True, untrusted
        else:
            changes = changed_paths(base, head)
            plan = select_changes(changes, Path.cwd())
            plan["range"] = f"{base}..{head}"  # what the plan was computed from
            ui, ui_reason = ui_lane(changes, base, head)
        if force_full:
            # TASK-60143: on top of the PR's own selection, never instead of it.
            plan["full"] = True
            plan["reason"] = f"ci:full adds every lane; {plan['reason']}"
            ui, ui_reason = False, "Runs with the full tier"
        elif (
            ui
            and kind == "pull_request"
            and pr.get("base", {}).get("ref") == "dev"
            and os.environ.get("MERGE_QUEUE") == "on"
        ):
            behind, behind_reason = _pr_is_behind_base(
                os.environ.get("GITHUB_REPOSITORY", ""),
                "dev",
                str(pr.get("head", {}).get("sha") or ""),
                os.environ.get("GH_TOKEN"),
            )
            if behind:
                ui = False
                ui_reason = (
                    f"Deferred while MERGE_QUEUE=on ({behind_reason}; "
                    "UI Fast Lane runs after queue rebase)"
                )
    plan["light"] = light
    plan["ui"] = ui and plan["light"]
    plan["ui_reason"] = ui_reason
    if nightly:
        # Qualify every smoke selection before opt-in and keep it qualified nightly.
        plan["light"] = True
        plan["targets"] = sorted(set(BASE_TESTS).union(*SUBSYSTEM_TESTS.values()))
    plan["light_shards"] = light_shards(plan["targets"])
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        for key in ("full", "light", "ui", "targets", "light_shards"):
            output.write(f"{key}={json.dumps(plan[key], separators=(',', ':'))}\n")
    if not plan["full"]:  # the warnings suggest `ci:full`
        for line in broad_warnings(plan.get("broad", [])):
            print(line)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as out:
            out.write(tier_summary(plan, nightly=nightly))
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
