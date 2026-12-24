#!/usr/bin/env python3
"""TUI Feature Map registry and real-TldwCli proof runner CLI (TASK-45708).

Usage:
    PYTHONPATH=. .venv/bin/python scripts/feature_map.py --list [--json]
    PYTHONPATH=. .venv/bin/python scripts/feature_map.py run console library --out-dir /tmp/proofs
    PYTHONPATH=. .venv/bin/python scripts/feature_map.py run --all --out-dir /tmp/proofs --json

Each journey executes in its own isolated child process (real_profile_guard,
loopback-only sockets, null keyring, HF_HUB_OFFLINE=1, asyncio.eager_task_factory)
and writes ``<out_dir>/<journey_id>/{frame.svg,frame.txt,proof.json}`` plus
``<out_dir>/summary.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.feature_map_runtime import (
    DEFAULT_SIZE,
    boot_real_app,
    capture_frame,
    evaluate_visual_invariants,
    inspect_screen_state,
    isolate_profile,
    screen_named,
    wait_until,
)

SCHEMA_VERSION = 1
SCRIPT_PATH = Path(__file__).resolve()


@dataclass(frozen=True)
class FeatureJourney:
    """Declarative entry in the TUI Feature Map."""

    journey_id: str
    destination: str
    shortcut: str
    expected_screen: str
    required_selectors: tuple[str, ...]
    required_text: tuple[str, ...]
    description: str
    drive: Callable[[Any, Any], Awaitable[dict[str, Any]]]
    before_boot: Callable[[], Callable[[Any], None] | None] | None = None


async def _drive_home(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("ctrl+1")
    await wait_until(pilot, lambda: screen_named(app, "HomeScreen"), "HomeScreen")
    await wait_until(
        pilot, lambda: bool(app.screen.query("#home-header-line")), "Home header"
    )
    await pilot.pause(0.3)
    return {"route": "home"}


async def _drive_console(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("ctrl+2")
    await wait_until(pilot, lambda: screen_named(app, "ChatScreen"), "ChatScreen")
    await wait_until(
        pilot,
        lambda: bool(app.screen.query("#console-native-composer")),
        "Console composer",
    )
    await pilot.pause(0.3)
    return {"route": "chat"}


async def _drive_library(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("ctrl+3")
    await wait_until(pilot, lambda: screen_named(app, "LibraryScreen"), "LibraryScreen")
    await wait_until(
        pilot,
        lambda: bool(app.screen.query("#library-row-browse-notes")),
        "Library navigation rail",
    )
    await pilot.pause(0.3)
    return {"route": "library"}


async def _drive_personas(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("ctrl+4")
    await wait_until(
        pilot, lambda: screen_named(app, "PersonasScreen"), "PersonasScreen"
    )
    await wait_until(
        pilot,
        lambda: bool(app.screen.query("#personas-workbench")),
        "Personas workbench",
    )
    await pilot.pause(0.3)
    return {"route": "personas"}


async def _drive_watchlists(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("ctrl+5")
    await wait_until(
        pilot,
        lambda: screen_named(app, "WatchlistsCollectionsScreen"),
        "WatchlistsCollectionsScreen",
    )
    await wait_until(
        pilot,
        lambda: bool(app.screen.query("#watchlists-collections-shell")),
        "Watchlists shell",
    )
    await pilot.pause(0.4)
    return {"route": "watchlists_collections"}


async def _drive_settings_tools(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("ctrl+9")
    await wait_until(
        pilot, lambda: screen_named(app, "SettingsScreen"), "SettingsScreen"
    )
    await wait_until(
        pilot,
        lambda: bool(app.screen.query("#settings-tools-hub")),
        "Settings Tools & MCP hub",
    )
    await pilot.pause(0.4)
    return {"route": "settings", "category": "tools"}


async def _drive_study(app: Any, pilot: Any) -> dict[str, Any]:
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    await app.handle_screen_navigation(NavigateToScreen("study"))
    await wait_until(pilot, lambda: screen_named(app, "StudyScreen"), "StudyScreen")
    await wait_until(
        pilot,
        lambda: bool(app.screen.query("#study-section-bar")),
        "Study section bar",
    )
    await pilot.pause(0.4)
    return {"route": "study"}


async def _drive_plugins(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("f8")
    await wait_until(pilot, lambda: screen_named(app, "PluginsScreen"), "PluginsScreen")
    screen = app.screen
    await wait_until(
        pilot,
        lambda: not getattr(screen, "_loading", False)
        and "loading" not in str(screen.query_one("#plugins-scope").render()).lower(),
        "Plugins Installed view",
    )
    await pilot.pause(0.4)
    return {"route": "plugins"}


async def _drive_library_search_rag(app: Any, pilot: Any) -> dict[str, Any]:
    from scripts.capture_user_guide import _search_rag

    await _search_rag(app, pilot)
    cards = len(list(app.screen.query(".library-rag-result-card")))
    return {"route": "library", "rag_result_cards": cards}


async def _drive_library_file_notes(app: Any, pilot: Any) -> dict[str, Any]:
    from scripts.capture_user_guide import _file_notes
    from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
        LibraryFileNotesWorkspace,
    )

    await _file_notes(app, pilot)
    workspace = app.screen.query_one(LibraryFileNotesWorkspace)
    return {"route": "library", "current_path": workspace.current_path}


JOURNEYS: dict[str, FeatureJourney] = {
    "home": FeatureJourney(
        journey_id="home",
        destination="home",
        shortcut="ctrl+1",
        expected_screen="HomeScreen",
        required_selectors=("#home-header-line", "#home-rail", "#home-canvas"),
        required_text=("Home",),
        description="Home dashboard, triage rail, and canvas.",
        drive=_drive_home,
    ),
    "console": FeatureJourney(
        journey_id="console",
        destination="console",
        shortcut="ctrl+2",
        expected_screen="ChatScreen",
        required_selectors=("#console-native-composer", "#console-native-transcript"),
        required_text=("Console",),
        description="Live Console screen with native composer and transcript.",
        drive=_drive_console,
    ),
    "library": FeatureJourney(
        journey_id="library",
        destination="library",
        shortcut="ctrl+3",
        expected_screen="LibraryScreen",
        required_selectors=("#library-row-browse-notes", "#library-row-browse-search"),
        required_text=("Library",),
        description="Library hub navigation rail and workspace canvas.",
        drive=_drive_library,
    ),
    "personas": FeatureJourney(
        journey_id="personas",
        destination="personas",
        shortcut="ctrl+4",
        expected_screen="PersonasScreen",
        required_selectors=("#personas-shell", "#personas-workbench"),
        required_text=("Roleplay",),
        description="Roleplay / Personas workbench shell.",
        drive=_drive_personas,
    ),
    "watchlists": FeatureJourney(
        journey_id="watchlists",
        destination="watchlists_collections",
        shortcut="ctrl+5",
        expected_screen="WatchlistsCollectionsScreen",
        required_selectors=("#watchlists-collections-shell", "#watchlists-header-bar"),
        required_text=("Watchlists",),
        description="Watchlists monitored sources and briefings destination.",
        drive=_drive_watchlists,
    ),
    "settings-tools": FeatureJourney(
        journey_id="settings-tools",
        destination="settings",
        shortcut="ctrl+9",
        expected_screen="SettingsScreen",
        required_selectors=(
            "#settings-shell",
            "#settings-category-strip",
            "#settings-tools-hub",
        ),
        required_text=("Tools",),
        description="Settings destination deep-linked onto Tools & MCP hub.",
        drive=_drive_settings_tools,
    ),
    "study": FeatureJourney(
        journey_id="study",
        destination="study",
        shortcut="route:study",
        expected_screen="StudyScreen",
        required_selectors=(
            "#study-shell",
            "#study-destination-header",
            "#study-section-bar",
        ),
        required_text=("Study",),
        description="Study flashcards and quizzes destination.",
        drive=_drive_study,
    ),
    "plugins": FeatureJourney(
        journey_id="plugins",
        destination="plugins",
        shortcut="f8",
        expected_screen="PluginsScreen",
        required_selectors=("#plugins-scope",),
        required_text=("Plugins",),
        description="Plugins destination settled on Installed view.",
        drive=_drive_plugins,
    ),
    "library-search-rag": FeatureJourney(
        journey_id="library-search-rag",
        destination="library",
        shortcut="ctrl+3",
        expected_screen="LibraryScreen",
        required_selectors=("#library-rag-panel-title", ".library-rag-result-card"),
        required_text=("Release review",),
        description="End-to-end note creation and Library Search/RAG query.",
        drive=_drive_library_search_rag,
    ),
    "library-file-notes": FeatureJourney(
        journey_id="library-file-notes",
        destination="library",
        shortcut="ctrl+3",
        expected_screen="LibraryScreen",
        required_selectors=("#file-notes-tree",),
        required_text=("welcome.md",),
        description="End-to-end File Notes folder picker and welcome.md open.",
        drive=_drive_library_file_notes,
    ),
}

CORE_DESTINATION_JOURNEYS: tuple[str, ...] = (
    "home",
    "console",
    "library",
    "personas",
    "watchlists",
    "settings-tools",
    "study",
    "plugins",
)


def parse_size(raw: str) -> tuple[int, int]:
    """Parse ``WxH`` viewport string into ``(width, height)``."""
    parts = raw.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected WxH size (e.g. 235x52), got {raw!r}")
    width, height = int(parts[0]), int(parts[1])
    if width < 20 or height < 10:
        raise ValueError(f"Viewport too small: {width}x{height} (min 20x10)")
    return width, height


def run_single_journey(
    journey_id: str,
    out_dir: Path,
    size: tuple[int, int] = DEFAULT_SIZE,
) -> int:
    """Execute one isolated journey inside a child process and emit proof artifacts."""
    journey = JOURNEYS[journey_id]
    journey_dir = out_dir / journey_id
    journey_dir.mkdir(parents=True, exist_ok=True)
    svg_path = journey_dir / "frame.svg"
    txt_path = journey_dir / "frame.txt"
    proof_path = journey_dir / "proof.json"

    profile = Path(tempfile.mkdtemp(prefix=f"tldw-fmap-{journey_id}-")).resolve()
    isolate_profile(profile)
    started = time.monotonic()

    svg = ""
    plain_text = ""
    state: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    failures: list[str] = []

    async def _execute() -> None:
        nonlocal svg, plain_text, state, metrics
        async with boot_real_app(size=size, before_boot=journey.before_boot) as (
            app,
            pilot,
        ):
            try:
                metrics = await journey.drive(app, pilot)
            finally:
                # Always capture whatever rendered so failures carry visual proof.
                # Separate guards ensure capture errors never mask journey.drive()'s exception.
                try:
                    svg, plain_text = capture_frame(app, title=f"FeatureMap: {journey_id}")
                except Exception as cap_exc:
                    failures.append(f"frame capture failed: {cap_exc!r}")
                try:
                    state = inspect_screen_state(app, journey.required_selectors)
                except Exception as state_exc:
                    failures.append(f"screen state inspection failed: {state_exc!r}")

    try:
        asyncio.run(_execute())
    except BaseException as exc:  # noqa: BLE001 — top-level child barrier must always emit proof.json
        failures.append(f"journey error: {type(exc).__name__}: {exc}")
        traceback.print_exc()

    if state or plain_text:
        failures.extend(
            evaluate_visual_invariants(
                plain_text,
                state,
                expected_screen=journey.expected_screen,
                required_selectors=journey.required_selectors,
                required_text=journey.required_text,
            )
        )

    shutil.rmtree(profile, ignore_errors=True)
    from Tests import real_profile_guard

    violations = list(real_profile_guard.take_violations())
    if violations:
        failures.append(f"real_profile_guard recorded {len(violations)} violation(s)")

    svg_path.write_text(svg, encoding="utf-8")
    txt_path.write_text(plain_text, encoding="utf-8")

    passed = not failures and not violations
    proof = {
        "schema_version": SCHEMA_VERSION,
        "journey_id": journey_id,
        "destination": journey.destination,
        "passed": passed,
        "duration_s": round(time.monotonic() - started, 3),
        "failures": failures,
        "real_profile_violations": violations,
        "artifacts": {
            "svg": f"{journey_id}/frame.svg",
            "text": f"{journey_id}/frame.txt",
        },
        "state": state,
        "metrics": metrics,
    }
    proof_tmp = journey_dir / ".proof.json.tmp"
    proof_tmp.write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    os.replace(proof_tmp, proof_path)
    return 0 if passed else 1


def run_journeys_cli(
    journey_ids: list[str],
    out_dir: Path,
    size: tuple[int, int] = DEFAULT_SIZE,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Run one or more journeys sequentially in isolated child subprocesses."""
    out_dir.mkdir(parents=True, exist_ok=True)
    child_env = dict(os.environ)
    existing_pp = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    )

    # An interrupted batch must not leave the previous run's verdict behind.
    (out_dir / "summary.json").unlink(missing_ok=True)

    results: list[dict[str, Any]] = []
    size_arg = f"{size[0]}x{size[1]}"
    for jid in journey_ids:
        started = time.monotonic()
        cmd = [
            sys.executable,
            str(SCRIPT_PATH),
            "--_run-one",
            jid,
            "--out-dir",
            str(out_dir),
            "--size",
            size_arg,
        ]
        journey_dir = out_dir / jid
        proof_path = journey_dir / "proof.json"
        for artifact in (proof_path, journey_dir / "frame.svg", journey_dir / "frame.txt"):
            artifact.unlink(missing_ok=True)
        try:
            # The parent owns the child's temp directory: a child killed at the
            # timeout cannot remove its own profile.
            with tempfile.TemporaryDirectory(
                prefix="fmap-", ignore_cleanup_errors=True
            ) as child_tmp:
                proc = subprocess.run(
                    cmd,
                    cwd=REPO_ROOT,
                    # ``isolate_profile`` moves HOME and pins the null keyring in the
                    # child before it imports the app. A dict display, not ``|``,
                    # so Tests/test_keyring_isolation.py can read this mapping.
                    env={
                        **child_env,
                        "TMPDIR": child_tmp,
                        "TEMP": child_tmp,
                        "TMP": child_tmp,
                    },
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            if proof_path.is_file():
                try:
                    parsed = json.loads(proof_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as parse_exc:
                    entry = {
                        "schema_version": SCHEMA_VERSION,
                        "journey_id": jid,
                        "destination": JOURNEYS[jid].destination,
                        "passed": False,
                        "duration_s": round(time.monotonic() - started, 3),
                        "failures": [
                            f"corrupt proof.json (exit {proc.returncode}, {parse_exc}): "
                            f"{(proc.stderr or proc.stdout).strip()[-400:]}"
                        ],
                        "real_profile_violations": [],
                        "artifacts": {},
                        "state": {},
                        "metrics": {},
                    }
                else:
                    if not isinstance(parsed, dict):
                        entry = {
                            "schema_version": SCHEMA_VERSION,
                            "journey_id": jid,
                            "destination": JOURNEYS[jid].destination,
                            "passed": False,
                            "duration_s": round(time.monotonic() - started, 3),
                            "failures": [
                                f"invalid proof.json root type {type(parsed).__name__} (exit {proc.returncode})"
                            ],
                            "real_profile_violations": [],
                            "artifacts": {},
                            "state": {},
                            "metrics": {},
                        }
                    else:
                        entry = parsed
                        if proc.returncode != 0 and entry.get("passed"):
                            entry["passed"] = False
                            entry.setdefault("failures", []).append(
                                f"child exited {proc.returncode}"
                            )
            else:
                entry = {
                    "schema_version": SCHEMA_VERSION,
                    "journey_id": jid,
                    "destination": JOURNEYS[jid].destination,
                    "passed": False,
                    "duration_s": round(time.monotonic() - started, 3),
                    "failures": [
                        f"child exited {proc.returncode} without writing proof.json: "
                        f"{(proc.stderr or proc.stdout).strip()[-400:]}"
                    ],
                    "real_profile_violations": [],
                    "artifacts": {},
                    "state": {},
                    "metrics": {},
                }
        except subprocess.TimeoutExpired as timeout_exc:
            # The partial output is bytes on POSIX even with text=True.
            partial = timeout_exc.stderr or timeout_exc.stdout or b""
            if isinstance(partial, bytes):
                partial = partial.decode("utf-8", errors="replace")
            entry = {
                "schema_version": SCHEMA_VERSION,
                "journey_id": jid,
                "destination": JOURNEYS[jid].destination,
                "passed": False,
                "duration_s": round(time.monotonic() - started, 3),
                "failures": [
                    f"timed out after {timeout_s}s: {partial.strip()[-400:]}"
                ],
                "real_profile_violations": [],
                "artifacts": {},
                "state": {},
                "metrics": {},
            }
        results.append(entry)

    failed_count = sum(1 for r in results if not r.get("passed"))
    summary = {
        "schema_version": SCHEMA_VERSION,
        "out_dir": str(out_dir),
        "viewport": {"width": size[0], "height": size[1]},
        "total": len(results),
        "passed": len(results) - failed_count,
        "failed": failed_count,
        "all_passed": failed_count == 0,
        "journeys": results,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Feature Map catalog and real-TldwCli proof runs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="list registered Feature Map journeys")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--_run-one", dest="run_one", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out-dir", type=Path, default=None, help="artifact output directory")
    parser.add_argument("--size", default=f"{DEFAULT_SIZE[0]}x{DEFAULT_SIZE[1]}", help="viewport WxH")
    parser.add_argument("--timeout", type=float, default=90.0, help="per-journey timeout seconds")
    parser.add_argument("--all", dest="run_all", action="store_true", help="run all registered journeys")
    parser.add_argument("--core", dest="run_core", action="store_true", help="run the 8 core destination journeys")
    parser.add_argument("command_and_journeys", nargs="*", help="use `run <journey...>`")
    args = parser.parse_args(argv)

    if args.list:
        catalog = {
            "schema_version": SCHEMA_VERSION,
            "journeys": [
                {
                    "journey_id": j.journey_id,
                    "destination": j.destination,
                    "shortcut": j.shortcut,
                    "expected_screen": j.expected_screen,
                    "required_selectors": list(j.required_selectors),
                    "description": j.description,
                }
                for j in JOURNEYS.values()
            ],
        }
        if args.json:
            print(json.dumps(catalog, indent=2))
        else:
            for j in JOURNEYS.values():
                print(
                    f"{j.journey_id:<20}  {j.shortcut:<12}  {j.expected_screen:<28}  {j.description}"
                )
        return 0

    try:
        size = parse_size(args.size)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.run_one is not None:
        if args.run_one not in JOURNEYS:
            print(f"ERROR: unknown journey {args.run_one!r}", file=sys.stderr)
            return 2
        out_dir = (args.out_dir or Path(tempfile.mkdtemp(prefix="tldw-fmap-out-"))).resolve()
        status = run_single_journey(args.run_one, out_dir, size=size)
        sys.stdout.flush()
        sys.stderr.flush()
        # Real TldwCli worker threads can stall interpreter shutdown (TASK-36521).
        os._exit(status)

    tokens = list(args.command_and_journeys)
    if tokens and tokens[0] == "run":
        tokens = tokens[1:]

    if args.run_all:
        selected = list(JOURNEYS.keys())
    elif args.run_core:
        selected = list(CORE_DESTINATION_JOURNEYS)
    else:
        selected = tokens

    if not selected:
        parser.print_help(sys.stderr)
        return 2

    unknown = [j for j in selected if j not in JOURNEYS]
    if unknown:
        print(
            f"ERROR: unknown journey(s): {', '.join(unknown)}. Use --list to see valid ids.",
            file=sys.stderr,
        )
        return 2

    out_dir = (args.out_dir or Path(tempfile.mkdtemp(prefix="tldw-feature-map-"))).resolve()
    summary = run_journeys_cli(selected, out_dir=out_dir, size=size, timeout_s=args.timeout)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Feature Map proof: {summary['passed']}/{summary['total']} passed -> {out_dir}"
        )
        for item in summary["journeys"]:
            mark = "PASS" if item["passed"] else "FAIL"
            print(
                f"  [{mark}] {item['journey_id']:<20} ({item['duration_s']:.2f}s) "
                f"screen={item.get('state', {}).get('screen_class', '?')}"
            )
            for fail in item.get("failures", []):
                print(f"         - {fail}")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
