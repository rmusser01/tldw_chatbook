"""A Console's first send no longer pays its lazy imports on the UI loop (TASK-33620.15.5).

Measured live on origin/dev 4de437a5c5 (Anthropic haiku, 160x45, a probe
recording every module imported on the UI thread): the first send after launch
imported 52 modules and three packages on the UI loop between Enter and the
provider call (hook preparation and the hooks v2 package, the response-rules
package, the visual transcript with PIL, the agent's tool providers, the
run-start catalog), inside run-start callbacks of 40-118 ms, and nine more
after the provider call (the canvas settlement's in one 157 ms-CPU callback).
Its configuration capture also parsed ``MCP/server.py`` for the built-in
manifest. The app's post-UI-ready pre-import pass now does both first, at
idle, on its daemon thread.
"""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from Tests.private_profile import private_profile_test

pytestmark = pytest.mark.bootstrap_profile

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The live first-send record (origin/dev 4de437a5c5, 2026-10-19): the modules
#: the send imported on the UI loop between Enter and the provider call,
#: reconciled with current send seams. console_received_dispatch is now
#: resident through console_spend_projection and is no longer a lazy step.
LIVE_FIRST_SEND_IMPORTS = (
    "UI.Console_Modules.send_acknowledgement",
    "UI.Console_Modules.sent_draft",
    "Chat.console_configuration_preparation",
    "UI.Console_Modules.turn_admission",
    "MCP.console_snapshot",
    # TASK-33620.15.53, live on origin/dev e8eeae7db9 after the warm-up: the
    # capacity check's tool-surface preview (or run start's managed-skill
    # gate) imported it on the UI loop, 3-8 ms.
    "Agents.agent_lesson_promotion",
    "Chat.console_send_diagnostics",
    "Chat.console_plugin_context",  # current native invocation projection
    "Chat.console_hook_preparation",
    "Agents.hook_permissions",  # current prepare_hooks_v2 lazy consent owner
    "Agents.automatic_work_runtime",
    "Chat.console_references",
    "Agents.hooks_v2.lifecycle",
    "Agents.hooks_v2.matching",
    "Agents.hooks_v2.models",
    "Agents.hooks_v2.validation",
    "Agents.hooks_v2.checkpoints",
    "Agents.hooks_v2.engine",
    "Agents.hooks_v2.budgets",
    "Agents.hooks_v2.command_executor",
    "Agents.hooks_v2.ownership",
    "Agents.hooks_v2.context",
    "Chat.console_legacy_flat_roots",
    "Chat.console_context_window",
    "Chat.console_visual_transcript",
    "Chat.console_predispatch_block",
    "Chat.console_native_commit",
    "Chat.console_prompt_mixin_service",
    "DB.console_prompt_mixins",
    "Chat.console_pre_provider_stop",
    # TASK-32530: both plain and automatic sends check saved v4 history.
    "Chat.console_reasoning_prefill_controller",
    # Added after that record (TASK-35582): begin_generation_attempt's lazy
    # continuation-binding import, deferred off first paint.
    "Chat.console_continuation_binding",
    "Chat.console_trace_row_sources",
    "Chat.response_rules.generation",
    "Chat.response_rules.builder",
    "Chat.response_rules.evaluator",
    "Chat.response_rules.models",
    "Chat.response_rules.repository",
    "Chat.response_rules.resources",
    "Chat.response_rules.runtime",
    "Chat.response_rules.corrections",
    "Chat.response_rules.evidence",
    "Chat.response_rules.store",
    "Chat.response_rules.resolution",
    "Chat.response_rules.chat_state",
    "Agents.local_tool_provider",
    "Chat.console_run_start_tools",
    "MCP.console_tool_preparation",
    "Character_Chat.world_info_resolver",
    "Agents.persona_policy",
    "Tools.character_tool_service",
    "Tools.git_tool_impls",
    "Tools.web_tool_impls",
    # Deep-search citation formatting now loads at actual tool-result use;
    # constructing the send's tool catalog does not need it.
    "Agents.ask_user_questions",
    "Agents.fs_read_ledger",
    "Chat.conversation_archive_actions",
    "Agents.canvas_tool_provider",
    "Canvas.guide",
    # After the provider call (the stream and the run's end), same record.
    "Chat.provider_rate_limits",
    "Canvas.native_authority",
    "Canvas.compiler",
    "Canvas.gateway",
    "Canvas.capabilities",
    "Canvas.control_protocol",
    "Tools.remote_session_registry",
    "UI.Console_Modules.citation_counts",
)

#: TASK-33620.15.19, live on origin/dev 7536ac3b87 (2026-10-30, Anthropic
#: haiku, 160x45, a note in Library, the conversation's Auto set to Automatic,
#: RAG profile BM25 Only, first send 60 s after launch with the warm-up done):
#: the only modules the UI loop loaded between Enter and the provider call
#: were these two, both inside the send's own run-start callback (5-30 ms wall
#: across five launches), where Library preparation begins. Everything else
#: the retrieval path reaches is resident at UI-ready, and the Library
#: service's runtime build runs on a worker thread. They cost 0.5-3.6 ms wall
#: per first Automatic send, and they stay lazy, out of ``FIRST_SEND_MODULES``:
#: warming them would raise ADR-097's first-send warm-up row, and the owner
#: declined that on 2026-10-31 ("Don't raise it").
LIVE_LIBRARY_FIRST_SEND_IMPORTS = (
    "Chat.console_library_preparation",
    "Chat.console_library_search",
)

_PASS_SCRIPT = """
import ast
import json
import sys

import tldw_chatbook.app as app_module
import tldw_chatbook.UI.Screens.chat_screen  # noqa: F401  (the initial route)

from tldw_chatbook.MCP import server

expected = json.loads(sys.argv[1])
cls = app_module.TldwCli
app = cls.__new__(cls)  # the pass reads only these
app._shutting_down = False
loaded_before = [m for m in expected if m in sys.modules]
at_routes = {}


def routes_start(self, routes):
    at_routes.update({m: m in sys.modules for m in expected})


cls._preimport_screens = routes_start
cls._pause_between_preimports = lambda self, gap: None  # pacing: unit-tested below
cls._preimport_heavy_screens(app)
after = [m for m in expected if m in sys.modules]

# The first send's configuration capture reads the built-in manifest.
parses = []
real_parse = ast.parse


def counted(*args, **kwargs):
    parses.append(1)
    return real_parse(*args, **kwargs)


ast.parse = counted
server.describe_local_mcp_capabilities()
print(
    "PASS_JSON:"
    + json.dumps(
        {
            "before": loaded_before,
            "at_routes": at_routes,
            "after": after,
            "manifest_parses": len(parses),
        }
    )
)
"""


def _run_isolated(
    tmp_path: Path, script: str, *args: str
) -> subprocess.CompletedProcess:
    """Run ``script`` in a fresh interpreter with a scratch HOME (sys.modules is global)."""
    home, data, config_dir = (tmp_path / n for n in ("home", "data", "config"))
    for directory in (home, data, config_dir):
        directory.mkdir(mode=0o700, exist_ok=True)
    env = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_DATA_HOME": str(data),
        "XDG_CONFIG_HOME": str(config_dir),
        "TLDW_TEST_MODE": "1",
        "PYTHONPATH": os.pathsep.join(
            (str(REPO_ROOT), str(REPO_ROOT / "packages/tldw_profile_core/src"))
        ),
    }
    env.pop("PYTEST_CURRENT_TEST", None)
    env.pop("TLDW_CONFIG_PATH", None)
    result = subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return result


def test_isolated_preimport_uses_the_selected_core_checkout(tmp_path):
    """The subprocess must not inherit Core from another editable checkout."""
    result = _run_isolated(
        tmp_path,
        "import importlib.util; print(importlib.util.find_spec('tldw_profile_core').origin)",
    )
    expected = (
        REPO_ROOT / "packages/tldw_profile_core/src/tldw_profile_core/__init__.py"
    )
    assert Path(result.stdout.strip()).resolve() == expected.resolve()


@pytest.mark.parametrize("capture", ["staged", "prepared", "prepared_fallback"])
def test_cold_evidence_import_preserves_the_request_session_off_loop(tmp_path, capture):
    """A worker import may yield to a tab switch, never to new authority."""
    _run_isolated(
        tmp_path,
        r"""
import asyncio
import importlib
import sys
import threading
from types import SimpleNamespace as NS

from tldw_chatbook.Chat.citation_evidence_models import EvidenceBundle
from tldw_chatbook.Event_Handlers.Chat_Events import chat_rag_events as events

kind = sys.argv[1]
name = "tldw_chatbook.RAG_Search.scope_evidence"
assert name not in sys.modules
main = threading.current_thread()
entered, release = threading.Event(), threading.Event()
session = NS(id="chat-a", persisted_conversation_id="conversation-a",
             workspace_id="workspace-a", rag_scope_holder=None)
active = [session]
events._active_console_session = lambda app: active[0]
app = NS(services=NS(storage=None, workspace=None,
                    chat=NS(citation_trace_repository=None)))
bundle = EvidenceBundle(bundle_id="empty", query="query", source="test", references=())
real_load = importlib._bootstrap._find_and_load
calls = []

def load(module_name, import_):
    if module_name != name or module_name in sys.modules:
        return real_load(module_name, import_)
    assert threading.current_thread() is not main, "cold RAG import on UI thread"
    entered.set()
    assert release.wait(5), "import was never released"
    module = real_load(module_name, import_)
    attribute = ("capture_console_staged_evidence" if kind == "staged"
                 else "capture_console_prepared_evidence")
    original = getattr(module, attribute)

    async def capture(*args, **kwargs):
        assert threading.current_thread() is main
        assert asyncio.get_running_loop() is loop
        identity = (module.request_scope_session_for(kwargs.get("session"))
                    if kind != "staged" else None)
        identity = identity or kwargs["active_session"]()
        assert (identity.id, identity.persisted_conversation_id, identity.workspace_id) == (
            "chat-a", "conversation-a", "workspace-a"), identity
        calls.append(True)
        return await original(*args, **kwargs)

    setattr(module, attribute, capture)
    return module

importlib._bootstrap._find_and_load = load

async def run():
    global loop
    loop = asyncio.get_running_loop()
    if kind == "staged":
        task = asyncio.create_task(events.capture_console_staged_evidence_for_chat(
            app, NS(payload={"evidence_bundle": bundle.to_payload()}), user_message="query"))
    else:
        task = asyncio.create_task(events.capture_console_prepared_evidence_for_chat(
            app, bundle, user_message="query", session=session if kind == "prepared" else None))
    try:
        async with asyncio.timeout(5):
            while not entered.is_set():
                if task.done():
                    await task
                await asyncio.sleep(0.001)
        active[0] = NS(id="chat-b", workspace_id="workspace-b")
        session.workspace_id = "edited-after-admission"
        release.set()
        result = await task
        assert result.context is None and result.citation_builder is None
        assert calls == [True]
    finally:
        release.set()

asyncio.run(run())
""",
        capture,
    )


@pytest.fixture(scope="module")
def pass_outcome(tmp_path_factory) -> dict:
    """Run the app's pre-import pass in a fresh interpreter (sys.modules is global)."""
    expected = [f"tldw_chatbook.{name}" for name in LIVE_FIRST_SEND_IMPORTS]
    result = _run_isolated(
        tmp_path_factory.mktemp("first_send_pass"), _PASS_SCRIPT, json.dumps(expected)
    )
    line = next(x for x in result.stdout.splitlines() if x.startswith("PASS_JSON:"))
    return json.loads(line[len("PASS_JSON:") :])


def _mounted_pass_outcome(tmp_path: Path, omitted: tuple[str, ...] = ()) -> dict:
    """Measure stock startup and its completed warm pass in a fresh interpreter."""
    from Tests.Performance.test_ui_ready_module_census import (
        _PROBE_CONFIG_TOML,
        install_flag_time_snapshot,
    )

    script = (
        """
import asyncio
import json
import os
import sys
from pathlib import Path

config = Path(os.environ["XDG_CONFIG_HOME"]) / "config.toml"
config.write_text(sys.argv[1])
os.environ["TLDW_CONFIG_PATH"] = str(config)
os.environ["TLDW_SCREEN_PREIMPORT"] = "0"
FLAG_TIME_MODULES = []
"""
        + inspect.getsource(install_flag_time_snapshot)
        + """
async def main():
    from tldw_chatbook.app import TldwCli

    install_flag_time_snapshot(TldwCli, FLAG_TIME_MODULES)
    app = TldwCli()
    deferred = app._schedule_deferred_startup_work
    prerequisites = None

    def before_deferred():
        nonlocal prerequisites
        prerequisites = {
            name: name in sys.modules for name in (
                "tldw_chatbook.app_served", "tldw_chatbook.Guardian.settings"
            )
        }
        return deferred()

    app._schedule_deferred_startup_work = before_deferred
    async with app.run_test(size=(120, 40)):
        while not app._ui_ready:
            await asyncio.sleep(0.005)
        assert prerequisites and all(prerequisites.values()), prerequisites
        if sys.argv[3] == "seed":
            return
        ready = sorted(
            m for m in FLAG_TIME_MODULES
            if m.startswith("tldw_chatbook") and sys.modules.get(m) is not None
        )
        from tldw_chatbook.Chat import console_first_send_modules as warm

        omitted = json.loads(sys.argv[2])
        assert set(omitted) <= set(warm.FIRST_SEND_MODULES + warm.SEND_PREPARATION_MODULES)
        warm.FIRST_SEND_MODULES = tuple(m for m in warm.FIRST_SEND_MODULES if m not in omitted)
        warm.SEND_PREPARATION_MODULES = tuple(
            m for m in warm.SEND_PREPARATION_MODULES if m not in omitted
        )
        completed = []
        finish = app._finish_first_send_warmup

        def finished():
            result = finish()
            completed.append(True)
            return result

        app._finish_first_send_warmup = finished
        app._pause_between_preimports = lambda gap: None
        await asyncio.to_thread(app._preimport_heavy_screens)
        assert completed == [True], "production warm pass did not complete"
        after = sorted(
            m for m, module in sys.modules.copy().items()
            if m.startswith("tldw_chatbook") and module is not None
        )
        await asyncio.to_thread(warm.prepare_send_imports, "llama_cpp")
        prepared = sorted(
            m for m, module in sys.modules.copy().items()
            if m.startswith("tldw_chatbook") and module is not None
        )
        print("STARTUP_JSON:" + json.dumps({
            "ready": ready, "after": after, "prepared": prepared,
        }))

asyncio.run(main())
"""
    )
    # As in the boot census, seed the profile first so migration-only imports
    # cannot be mistaken for modules resident on an ordinary subsequent boot.
    args = (_PROBE_CONFIG_TOML, json.dumps(omitted))
    _run_isolated(tmp_path, script, *args, "seed")
    result = _run_isolated(tmp_path, script, *args, "measure")
    line = next(x for x in result.stdout.splitlines() if x.startswith("STARTUP_JSON:"))
    return json.loads(line[len("STARTUP_JSON:") :])


@pytest.fixture(scope="module")
def startup_outcome(tmp_path_factory) -> dict:
    return _mounted_pass_outcome(tmp_path_factory.mktemp("first_send_startup"))


#: The pass as it runs live: the screen routes, then the warm-up, each
#: warm-up step recording the third-party packages it loaded (TASK-33620.15.18),
#: and its completion on an idle, attached Console with the process's real
#: refreezer and collector (TASK-33620.15.57).
_STEPS_SCRIPT = """
import gc
import importlib
import json
import os
import sys
import threading
from functools import partial
from types import SimpleNamespace

os.environ["TLDW_IDLE_HEAP_REFREEZE"] = "1"

from loguru import logger

import tldw_chatbook.app as app_module
import tldw_chatbook.UI.Screens.chat_screen  # noqa: F401  (the initial route)
from tldw_chatbook.Chat import console_first_send_modules as warm

cls = app_module.TldwCli
app = cls.__new__(cls)  # the pass reads only these
app._shutting_down = False
app.loguru_logger = logger
cls._pause_between_preimports = lambda self, gap: None  # pacing: unit-tested
# The routes run first, as live: whatever they load is resident already.
app._preimport_screens(app._screen_preimport_route_order())
stdlib = set(sys.stdlib_module_names)


def third_party():
    # A private top-level module (``_cython_3_2_3``, ``_cffi_backend``) is a
    # compiled package's own runtime, loaded with it.
    return {
        name.split(".")[0]
        for name, module in list(sys.modules.items())
        if module is not None
        and name.split(".")[0] not in stdlib
        and not name.startswith(("tldw_chatbook", "_"))
    }


steps = []


class Recorder:
    def import_module(self, name, package=None):
        before = third_party()
        try:
            return importlib.import_module(name, package)
        finally:
            steps.append([name, sorted(third_party() - before)])

    def __getattr__(self, attr):
        return getattr(importlib, attr)


class Console:
    # An idle Console on top, its app's pre-import thread still running (live,
    # the pass's thread waits in call_from_thread while the completion runs).
    _closing = _closed = False
    app_instance = _console_pending_send = _console_transcript_sync_timer = None

    def __init__(self):
        self._console_send_flight = SimpleNamespace(tasks=set(), deferred=None)
        self.app = SimpleNamespace(
            screen=self,
            _screen_preimport_thread=threading.current_thread(),
            _initial_screen_preimport_thread=None,
        )
        # The Console asks through the app's public accessor (the app
        # string-lookup census), so the real one reads the running pass.
        self.app.screen_preimport_running = partial(
            cls.screen_preimport_running, self.app
        )
        self.timers = []

    def _console_transcript_poll_needed(self):
        return False

    def set_timer(self, delay, callback):
        self.timers.append(delay)


console = Console()
app.console_runtime = SimpleNamespace(view=console)
app.call_from_thread = lambda callback, *args: callback(*args)
before = set(sys.modules)
# Exercise the largest pass for the step and heap-growth checks.
app.local_workspace_db = SimpleNamespace(has_runtime_binding=lambda kinds: True)
warm.importlib = Recorder()
warm.preimport_first_send_modules(app, app._finish_first_send_warmup)
print("STEPS_JSON:" + json.dumps(steps))

from tldw_chatbook.Utils import ui_responsiveness

refreezer = ui_responsiveness.heap_refreezer()
actions = [list(action) for action in refreezer.actions]
warmed = [name for name in sys.modules if name not in before]
unfrozen = {id(o) for g in range(3) for o in gc.get_objects(generation=g)}
left = [name for name in warmed if id(sys.modules[name]) in unfrozen]
refreezer._look()
due = refreezer.compaction_due()
print(
    "CLOSING_JSON:"
    + json.dumps(
        {
            "warmed": len(warmed),
            "unfrozen": left,
            "actions": actions,
            "growth": refreezer._frozen - refreezer._baseline,
            "due": due,
            "timers": console.timers,
        }
    )
)
"""


@pytest.fixture(scope="module")
def warm_up_run(tmp_path_factory) -> dict[str, object]:
    """The live pass's warm-up in a fresh interpreter: its steps and its completion."""
    result = _run_isolated(tmp_path_factory.mktemp("first_send_steps"), _STEPS_SCRIPT)
    outcome: dict[str, object] = {}
    for prefix in ("STEPS_JSON:", "CLOSING_JSON:"):
        line = next(x for x in result.stdout.splitlines() if x.startswith(prefix))
        outcome[prefix] = json.loads(line[len(prefix) :])
    return outcome


@pytest.fixture(scope="module")
def warm_up_steps(warm_up_run) -> list[list]:
    """``[step, [third-party packages it loaded]]`` for the live pass's warm-up."""
    return warm_up_run["STEPS_JSON:"]


@pytest.mark.integration
def test_the_idle_pass_imports_the_first_send_modules(pass_outcome):
    """Red on origin/dev: the pass warmed none of them."""
    assert pass_outcome["before"] == [], (
        "no longer lazy at UI-ready, drop from the list: "
        + ", ".join(pass_outcome["before"])
    )
    cold = sorted(set(pass_outcome["at_routes"]) - set(pass_outcome["after"]))
    assert not cold, "the first send would import these on the UI loop: " + ", ".join(
        cold
    )


@pytest.mark.integration
def test_the_idle_pass_warms_every_screen_route_before_the_first_send_modules(
    pass_outcome,
):
    """TASK-33620.15.14: the warm-up runs after the last screen route.

    Run first, it pushed every speculative screen import back by its own
    import time and paced gaps, so a first navigation soon after boot found
    its screen cold where origin/dev had warmed it. Red on the branch's first
    order (warm-up, then routes).
    """
    early = sorted(m for m, loaded in pass_outcome["at_routes"].items() if loaded)
    assert not early, "warmed before the screen routes: " + ", ".join(early)


@pytest.mark.integration
def test_the_idle_pass_parses_the_manifest_source_for_the_first_send(pass_outcome):
    """Red on origin/dev: the first manifest read after the pass parsed server.py."""
    assert pass_outcome["manifest_parses"] == 0, (
        f"the first send's manifest read parsed server.py "
        f"{pass_outcome['manifest_parses']} time(s) on the UI loop"
    )


#: What a listed package imports only when it is installed (aiohttp 3.13:
#: ``resolver.py`` tries aiodns, which loads pycares; ``compression_utils.py``
#: tries brotlicffi or brotli and backports.zstd; ``aiohttp[speedups]``
#: installs them). The measured venv had none of them, so live they never
#: loaded; where they are installed they load inside aiohttp's own step.
_OPTIONAL_ACCELERATORS: dict[str, frozenset[str]] = {
    "aiohttp": frozenset({"aiodns", "pycares", "brotli", "brotlicffi", "backports"}),
}


@pytest.mark.integration
def test_no_warm_up_step_loads_a_third_party_package_it_does_not_name(warm_up_steps):
    """A navigation waits behind one small step at most (TASK-33620.15.18).

    The warm-up parks before each step while a navigation holds the loop, but
    a step it has started runs to its end, sharing the GIL with the
    navigation. Live on origin/dev 7536ac3b87 (160x45, established profiles,
    an idle host), ``Canvas.native_authority`` was one step of 85-222 ms
    (63-70 ms CPU): importing it loaded aiohttp, html5lib, tinycss2 and
    their dependencies, 121 modules. A Library click landing in it drew
    Library's first frame 181-216 ms after the click reached the app on a
    lightly loaded host, against 141-165 ms on origin/dev without the
    warm-up at the same moment (paired median +48.6 ms from the click's
    send, slower in 8 of 8 pairs at all loads). Keys landing in it were not
    slower.

    So each third-party package a send needs is its own step, after its
    dependencies: a step loads no third-party package but the one it names,
    apart from an optional accelerator that package imports only when it is
    installed (the list cannot name a package that may be absent).
    """
    assert len(warm_up_steps) > 60, "the warm-up recorded no steps"
    hidden = {
        step: packages
        for step, packages in warm_up_steps
        if set(packages)
        - {step.split(".")[0]}
        - _OPTIONAL_ACCELERATORS.get(step, frozenset())
    }
    assert not hidden, (
        "these warm-up steps load third-party packages they do not name; list "
        "each package, after its dependencies, before the step: " + repr(hidden)
    )


@pytest.mark.integration
def test_the_warm_ups_end_freezes_its_modules_below_the_compaction_floor(warm_up_run):
    """A first send after the warm-up finds its modules frozen (TASK-33620.15.57).

    On origin/dev the warm-up's completion only asked for idle maintenance,
    so its modules stayed unfrozen until 2 s passed with no input; live on
    29592ecc9b (TASK-33620.15.51), in 4 of 36 launches that maintenance found
    a compaction due and they stayed unfrozen through the first send. Here
    the real pass runs, routes
    first, and completes on an idle Console with the real refreezer and
    collector: every module the warm-up imported is frozen when the
    completion returns, with no timer fired.

    They are frozen as runtime growth, not boot objects (TASK-33620.15.50),
    so they must stay below the compaction floor the owner kept
    (``COMPACTION_MIN_GROWTH``, TASK-33620.15.3): then they cannot make a
    compaction due on their own.
    """
    from tldw_chatbook.Utils.ui_responsiveness import COMPACTION_MIN_GROWTH

    closing = warm_up_run["CLOSING_JSON:"]
    assert closing["warmed"] > 60, "the warm-up imported nothing"
    assert closing["unfrozen"] == [], (
        f"{len(closing['unfrozen'])} warm-up modules were left unfrozen for a "
        "first send, e.g. " + ", ".join(closing["unfrozen"][:5])
    )
    assert closing["actions"] == [["refreeze", "first_send_preimport"]]
    assert closing["timers"] == [], "a second re-freeze was requested after it"
    assert 0 < closing["growth"] < COMPACTION_MIN_GROWTH, closing["growth"]
    assert not closing["due"]


def test_every_live_first_send_import_is_listed():
    from tldw_chatbook.Chat.console_first_send_modules import FIRST_SEND_MODULES

    missing = [
        name
        for name in LIVE_FIRST_SEND_IMPORTS
        if f"tldw_chatbook.{name}" not in FIRST_SEND_MODULES
    ]
    assert not missing, missing


def test_html_parser_dependencies_have_their_own_ordered_steps():
    from tldw_chatbook.Chat.console_first_send_modules import FIRST_SEND_MODULES

    assert FIRST_SEND_MODULES.index("six") < FIRST_SEND_MODULES.index("html5lib")
    assert FIRST_SEND_MODULES.index("webencodings") < FIRST_SEND_MODULES.index(
        "html5lib"
    )


@private_profile_test
def test_web_tool_catalog_import_keeps_deep_search_footer_cold(request):
    from tldw_chatbook.Tools import web_tool_impls

    name = "tldw_chatbook.Web_Scraping.deep_search_citations"
    assert name not in sys.modules
    assert (
        web_tool_impls.deep_search_citations_footer(
            {"markers_total": 2, "markers_resolved": 1, "unknown_marker_ids": [9]}
        )
        == "Citations: 1/2 resolved (1 unknown)"
    )
    assert name in sys.modules


class _PassApp:
    """The three things the warm-up reads from the app's pre-import pass."""

    def __init__(self, stop_after: int | None = None) -> None:
        self._shutting_down = False
        self.pauses: list[float] = []
        self.events: list[tuple[str, object]] = []
        self._stop_after = stop_after

    def _finish_first_send_warmup(self):
        pass

    def call_from_thread(self, callback, *args):
        self.events.append(("callback", (callback, args)))

    def _screen_preimport_pacing(self) -> tuple[float, float]:
        return (2.0, 0.5)

    def _pause_between_preimports(self, gap_seconds: float) -> None:
        self.pauses.append(gap_seconds)
        self.events.append(("pause", gap_seconds))
        if self._stop_after is not None and len(self.pauses) >= self._stop_after:
            self._shutting_down = True


@pytest.mark.parametrize("binding", [True, False, None])
def test_ssh_warmup_requires_a_saved_binding(monkeypatch, binding):
    """Only SSH profiles need transport. Failed reads still finish the pass."""
    from tldw_chatbook.Chat import console_first_send_modules as warm
    from tldw_chatbook.MCP import server

    class WorkspaceDB:
        def has_runtime_binding(self, kinds):
            assert kinds == ("ssh-filesystem",)
            if binding is None:
                raise RuntimeError("workspace database unavailable")
            return binding

    app = _PassApp()
    app.local_workspace_db = WorkspaceDB()
    steps = []
    monkeypatch.setattr(
        server, "prime_local_manifest_source", lambda: steps.append("prime")
    )
    monkeypatch.setattr(warm, "seconds_since_navigation_input", lambda: float("inf"))
    monkeypatch.setattr(warm.importlib, "import_module", steps.append)
    warm.preimport_first_send_modules(app, app._finish_first_send_warmup)
    assert ("tldw_chatbook.Tools.remote_workspace_transport" in steps) is bool(binding)
    assert "tldw_chatbook.Tools.remote_binding_status" in steps
    assert steps[-1] == "prime"
    assert app.events[-1][0] == "callback"


@private_profile_test
def test_warmup_retires_the_workspace_read(request, monkeypatch):
    """A finished pre-import thread must not keep backup maintenance waiting."""
    from concurrent.futures import ThreadPoolExecutor

    from tldw_chatbook.Backup_Recovery import storage_admission as storage
    from tldw_chatbook.Chat import console_first_send_modules as warm
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.config import get_workspaces_db_path

    db = WorkspaceDB(get_workspaces_db_path(), client_id="warmup")
    app = _PassApp()
    app.local_workspace_db = db
    read = db.has_runtime_binding
    workers = []

    def check(kinds):
        present = read(kinds)
        workers.append(threading.current_thread())
        if len(workers) == 2:
            raise RuntimeError("read failed after opening")
        return present

    monkeypatch.setattr(db, "has_runtime_binding", check)
    monkeypatch.setattr(warm, "seconds_since_navigation_input", lambda: float("inf"))

    def collect_steps():
        return list(warm._warmup_modules(app))

    def with_borrowed_connection():
        try:
            with db.connection() as original:
                assert collect_steps() == list(warm.FIRST_SEND_MODULES)
                with db.connection() as current:
                    assert current is original
                    assert current.execute("SELECT 1").fetchone()[0] == 1
        finally:
            db.close()

    try:
        with db.connection() as original:
            for _ in range(2):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    assert pool.submit(collect_steps).result() == list(
                        warm.FIRST_SEND_MODULES
                    )
            assert len(workers) == 2
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(with_borrowed_connection).result()
            assert len(workers) == 3
            with storage._lock:
                assert not any(
                    lease.resource_thread in workers for lease in storage._live_leases
                )
            with db.connection() as current:
                assert current is original
                assert current.execute("SELECT 1").fetchone()[0] == 1
    finally:
        db.close()


@pytest.mark.parametrize("manifest_fault", [False, True])
def test_real_import_completion_queues_one_ui_request_without_boot_freezes(
    monkeypatch, tmp_path, manifest_fault
):
    """A completed pass requests runtime maintenance, even after manifest failure."""
    from tldw_chatbook.Chat import console_first_send_modules as warm
    from tldw_chatbook.MCP import server
    from tldw_chatbook.Utils import ui_responsiveness

    app = _PassApp()
    (tmp_path / "_real_first_send_step.py").write_text("IMPORTED = True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "_real_first_send_step", raising=False)
    monkeypatch.setattr(
        warm, "FIRST_SEND_MODULES", ("_real_first_send_step", "_missing_optional_step")
    )
    monkeypatch.setattr(warm, "seconds_since_navigation_input", lambda: float("inf"))
    freezes = []
    # Both the old imported alias and the shared helper would expose an
    # accidental direct freeze. Real reclamation is tested in fresh children.
    monkeypatch.setattr(warm, "freeze_long_lived_heap", freezes.append, raising=False)
    monkeypatch.setattr(ui_responsiveness, "freeze_long_lived_heap", freezes.append)

    def prime():
        if manifest_fault:
            raise ValueError("optional source parse failed")

    monkeypatch.setattr(server, "prime_local_manifest_source", prime)
    try:
        warm.preimport_first_send_modules(app, app._finish_first_send_warmup)
        assert sys.modules["_real_first_send_step"].IMPORTED
        assert "_missing_optional_step" not in sys.modules
        assert freezes == []
        assert [event for event in app.events if event[0] == "callback"] == [
            ("callback", (app._finish_first_send_warmup, ()))
        ]
    finally:
        sys.modules.pop("_real_first_send_step", None)


@pytest.mark.parametrize("state", ["replaced", "detached", "shutdown", "no-runtime"])
def test_completion_callback_resolves_current_attachment_on_ui_loop(monkeypatch, state):
    """Queued callbacks never retain the worker's former view."""
    from types import SimpleNamespace
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.UI.Console_Modules import transcript

    old, current = object(), object()
    runtime = SimpleNamespace(view=old)
    app = SimpleNamespace(console_runtime=runtime, _shutting_down=False)
    queued = (TldwCli._finish_first_send_warmup, (app,))
    runtime.view = current if state == "replaced" else None
    if state == "shutdown":
        runtime.view = current
        app._shutting_down = True
    elif state == "no-runtime":
        del app.console_runtime
    requests = []
    monkeypatch.setattr(
        transcript, "request_console_heap_refreeze", lambda *args: requests.append(args)
    )
    queued[0](*queued[1])
    assert requests == (
        [(current, "first_send_preimport")] if state == "replaced" else []
    )


def test_the_warm_up_stops_on_quit_and_swallows_a_failed_import(monkeypatch):
    from tldw_chatbook.Chat import console_first_send_modules as warm

    imported: list[str] = []
    frozen: list[str] = []

    def fake_import(name):
        imported.append(name)
        if len(imported) == 1:
            raise ImportError("broken optional dependency")

    monkeypatch.setattr(warm.importlib, "import_module", fake_import)
    monkeypatch.setattr(warm, "freeze_long_lived_heap", frozen.append, raising=False)
    monkeypatch.setattr(warm, "seconds_since_navigation_input", lambda: float("inf"))
    app = _PassApp(stop_after=3)
    warm.preimport_first_send_modules(app, app._finish_first_send_warmup)

    # Every import waits behind a pause (the park); quit lands in the third.
    assert imported == list(warm.FIRST_SEND_MODULES[:2])
    assert frozen == []


def test_the_warm_up_parks_before_every_import_and_paces_each_gap(monkeypatch):
    """Like the screen routes before it: a park, then a gap of cost x ratio, capped.

    The warm-up starts right after the last screen route, so its first pause
    has no gap of its own but still parks while a navigation or accepted
    Console work owns the loop: a send that starts as the routes finish
    imports what it needs itself, unraced. When it is done its completion
    re-freezes the heap on the UI loop (ADR-198, TASK-33620.15.57), behind
    the same park and input wait as a step.
    """
    from tldw_chatbook.Chat import console_first_send_modules as warm
    from tldw_chatbook.MCP import server as mcp_server

    app = _PassApp()
    clock = iter(float(n) * 0.1 for n in range(10_000))
    monkeypatch.setattr(warm.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(warm, "seconds_since_navigation_input", lambda: float("inf"))
    monkeypatch.setattr(
        warm.importlib,
        "import_module",
        lambda name: app.events.append(("import", name)),
    )
    # Patched by object, not by dotted path: `warm.importlib` is the global
    # importlib, and pytest 9 resolves a dotted path through
    # importlib.import_module, which the fake above has just replaced
    # (TASK-33620.15.15: the PR lanes install pytest 9).
    monkeypatch.setattr(
        mcp_server,
        "prime_local_manifest_source",
        lambda: app.events.append(("prime", None)),
    )
    monkeypatch.setattr(
        warm,
        "freeze_long_lived_heap",
        lambda reason: app.events.append(("freeze", reason)),
        raising=False,
    )

    warm.preimport_first_send_modules(app, app._finish_first_send_warmup)

    # Each import "took" 0.1 s on the fake clock: gap 0.1 x 2.0 = 0.2 s,
    # before every later import and before the manifest parse. The
    # completion re-freezes the heap on the UI loop (TASK-33620.15.57), so it
    # is a step too: a park and the input wait come after the parse.
    assert app.pauses == (
        [0.0] + [pytest.approx(0.2)] * len(warm.FIRST_SEND_MODULES) + [0.0]
    ), "the completion was dispatched without a park after the manifest parse"
    assert app.events[:2] == [("pause", 0.0), ("import", warm.FIRST_SEND_MODULES[0])]
    assert app.events[-3:] == [
        ("prime", None),
        ("pause", 0.0),
        ("callback", (app._finish_first_send_warmup, ())),
    ]


def test_the_warm_up_waits_out_recent_input_then_parks_again(monkeypatch):
    """No step starts within the input-quiet time of navigation input (TASK-33620.15.18).

    A navigation takes the app's lock only when its click reaches the
    handler. Live (fix head d9320f721e, 160x45, idle host), the pass's park
    checked the lock 1-7 ms after a Library click arrived, found it free and
    started the next step: ``Canvas.gateway``, 46 ms, inside the click's
    navigation; the lock was held by 27-53 ms. At a random moment of the
    window a click drew Library's first frame a paired median +9 ms later
    than without the warm-up (10 launches), keys +0.3 ms.

    So before each step the warm-up waits until no navigation input has arrived for
    ``INPUT_QUIET_SECONDS``, then parks again for a navigation that started
    meanwhile. Negative control: with no recent input it waits for nothing.
    """
    from tldw_chatbook.Chat import console_first_send_modules as warm
    from tldw_chatbook.MCP import server as mcp_server

    app = _PassApp()
    ages = iter([0.04, 0.12, float("inf")])  # a click 40 ms ago, then quiet
    monkeypatch.setattr(
        warm, "seconds_since_navigation_input", lambda: next(ages, float("inf"))
    )

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return 0.0

        @staticmethod
        def sleep(seconds: float) -> None:
            app.events.append(("sleep", round(seconds, 3)))

    monkeypatch.setattr(warm, "time", Clock)
    monkeypatch.setattr(
        warm.importlib,
        "import_module",
        lambda name: app.events.append(("import", name)),
    )
    monkeypatch.setattr(mcp_server, "prime_local_manifest_source", lambda: None)
    monkeypatch.setattr(
        warm, "freeze_long_lived_heap", lambda reason: None, raising=False
    )

    warm.preimport_first_send_modules(app, app._finish_first_send_warmup)

    quiet = warm.INPUT_QUIET_SECONDS
    assert app.events[:6] == [
        ("pause", 0.0),
        ("sleep", round(quiet - 0.04, 3)),
        ("pause", 0.0),
        ("sleep", round(quiet - 0.12, 3)),
        ("pause", 0.0),
        ("import", warm.FIRST_SEND_MODULES[0]),
    ], "a step started inside the input-quiet time of a click"
    # Negative control: input long past, so each later step waits for nothing.
    assert ("sleep", round(quiet, 3)) not in app.events
    assert app.events[6:8] == [("pause", 0.0), ("import", warm.FIRST_SEND_MODULES[1])]


def test_steady_typing_allows_the_manifest_and_completion_handoff(monkeypatch):
    """The daemon must return even if printable keys never stop."""
    from tldw_chatbook.Chat import console_first_send_modules as warm
    from tldw_chatbook.MCP import server
    from tldw_chatbook.Utils import ui_responsiveness

    app = _PassApp()
    steps = []
    monkeypatch.setattr(warm, "seconds_since_navigation_input", lambda: float("inf"))
    monkeypatch.setattr(ui_responsiveness, "seconds_since_user_input", lambda: 0.0)
    monkeypatch.setattr(warm.importlib, "import_module", steps.append)
    monkeypatch.setattr(
        server, "prime_local_manifest_source", lambda: steps.append("manifest")
    )
    monkeypatch.setattr(
        warm.time, "sleep", lambda _: pytest.fail("waited on steady typing")
    )
    warm._warm_first_send(app, app._finish_first_send_warmup)
    assert steps == [*warm.FIRST_SEND_MODULES, "manifest"]
    assert app.events[-1][0] == "callback"


def test_quit_stops_the_warm_up_while_it_waits_out_input(monkeypatch):
    """Quitting ends the input wait at once, whatever the user does (TASK-33620.15.18).

    Input that never pauses keeps the warm-up waiting before its next step,
    so that wait must watch for quit itself, or the pass's daemon thread
    would outlive the app's shutdown. Here every read says input arrived
    just now; quit lands in the third park, and the warm-up then imports
    nothing and freezes nothing.
    """
    from tldw_chatbook.Chat import console_first_send_modules as warm

    app = _PassApp(stop_after=3)
    imported: list[str] = []
    frozen: list[str] = []
    monkeypatch.setattr(warm, "seconds_since_navigation_input", lambda: 0.0)

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return 0.0

        @staticmethod
        def sleep(seconds: float) -> None:
            app.events.append(("sleep", round(seconds, 3)))
            assert len(app.events) < 50, "the warm-up kept waiting after quit"

    monkeypatch.setattr(warm, "time", Clock)
    monkeypatch.setattr(warm.importlib, "import_module", imported.append)
    monkeypatch.setattr(warm, "freeze_long_lived_heap", frozen.append, raising=False)

    warm.preimport_first_send_modules(app, app._finish_first_send_warmup)

    quiet = round(warm.INPUT_QUIET_SECONDS, 3)
    assert app.events == [
        ("pause", 0.0),
        ("sleep", quiet),
        ("pause", 0.0),
        ("sleep", quiet),
        ("pause", 0.0),
    ], "the warm-up did not stop waiting when the app quit"
    assert imported == [] and frozen == []


def _raise(*_args, **_kwargs):
    raise RuntimeError("the pass's pacing is unavailable")


@pytest.mark.parametrize(
    "broken", ["_screen_preimport_pacing", "_pause_between_preimports"]
)
def test_a_failing_warm_up_ends_quietly_after_the_screen_routes(monkeypatch, broken):
    """The warm-up runs on the pass's thread after the routes: a raise ends only it.

    Its pacing and park calls are the app's own, so a fault there (or in a
    later refactor of either) must not escape the pass thread, and the
    screen routes must already have run.
    """
    import tldw_chatbook.app as app_module
    from tldw_chatbook.Chat import console_first_send_modules as warm

    cls = app_module.TldwCli
    app = cls.__new__(cls)  # the pass reads only what is patched here
    app._shutting_down = False
    order: list[tuple[str, object]] = []
    monkeypatch.setattr(warm.importlib, "import_module", lambda name: None)
    monkeypatch.setattr(
        warm,
        "freeze_long_lived_heap",
        lambda r: order.append(("freeze", r)),
        raising=False,
    )
    monkeypatch.setattr(cls, broken, _raise)
    monkeypatch.setattr(cls, "_screen_preimport_route_order", lambda self: ["routes"])
    monkeypatch.setattr(
        cls, "_preimport_screens", lambda self, routes: order.append(("routes", routes))
    )
    if broken != "_screen_preimport_pacing":
        monkeypatch.setattr(cls, "_screen_preimport_pacing", lambda self: (1.0, 0.5))

    cls._preimport_heavy_screens(app)

    assert order == [("routes", ["routes"])]


def _warm_at_ui_ready(outcome: dict) -> set[str]:
    """Modules observed synchronously at the real mounted UI-ready boundary."""
    return set(outcome["ready"])


def _covered_by_the_warm_up(outcome: dict) -> set[str]:
    """Actual post-ready residency after the real routes and warm pass finish."""
    return set(outcome["after"]) - _warm_at_ui_ready(outcome)


def _not_warmed(
    seen: dict[str, str], warm: set[str], covered: set[str]
) -> dict[str, str]:
    return {
        name: where
        for name, where in seen.items()
        if name.startswith("tldw_chatbook") and name not in warm and name not in covered
    }


def test_first_send_warms_metadata_prefill_and_skill_accounting(startup_outcome):
    """Keep both send paths warm without a separate template-reader import."""
    from tldw_chatbook.Chat.console_context_window import ContextWindowCache
    from tldw_chatbook.Chat.console_reasoning_prefill_controller import (
        stream_assistant_response,
    )
    from tldw_chatbook.Chat.console_skill_cost_report import skill_report_accounting
    from tldw_chatbook.Chat.local_reasoning_metadata import (
        read_local_reasoning_metadata,
    )

    resident = set(startup_outcome["after"])
    assert {
        ContextWindowCache.__module__,
        read_local_reasoning_metadata.__module__,
        stream_assistant_response.__module__,
        skill_report_accounting.__module__,
    } <= resident
    assert "tldw_chatbook.Chat.local_reasoning_metadata" not in resident


def test_the_send_guard_counts_a_module_resident_at_ui_ready_as_warm(startup_outcome):
    """The guard uses measured residency rather than a historical cold record.

    The ADR-097 census enforces the snapshot's count, not its contents, and on
    origin/dev 7700c63a68 it lacks ``pricing_display``, which the listed
    ``console_spend_projection`` imports at module scope. The cost chip's
    rebuild re-imports it inside ``pricing_snapshot_options``; when that
    rebuild fell inside the send's frames, the harness guard below failed on
    correct code (1 run in 26, this record).
    """
    warm = _warm_at_ui_ready(startup_outcome)
    resident_dispatch = "tldw_chatbook.Chat.console_received_dispatch"
    assert resident_dispatch in warm
    assert _not_warmed({resident_dispatch: "spend projection"}, warm, set()) == {}
    flake = {
        "tldw_chatbook.UI.Console_Modules.pricing_display": "pricing_snapshot_options"
    }
    assert _not_warmed(flake, warm, _covered_by_the_warm_up(startup_outcome)) == {}
    # Historical send imports can become resident as startup evolves; the two
    # deliberately lazy Library modules must still be cold at both boundaries.
    record = {
        f"tldw_chatbook.{name}": "live"
        for name in LIVE_FIRST_SEND_IMPORTS + LIVE_LIBRARY_FIRST_SEND_IMPORTS
    }
    library = {
        f"tldw_chatbook.{name}": "live" for name in LIVE_LIBRARY_FIRST_SEND_IMPORTS
    }
    assert _not_warmed(library, warm, set()) == library
    assert (
        _not_warmed(record, warm, _covered_by_the_warm_up(startup_outcome)) == library
    )


def test_send_guard_requires_the_reply_steps_transitive_warm_closure(
    startup_outcome, tmp_path
):
    """Omitting the reply step leaves its real ordinary-turn dependency cold.

    TASK-40608: ``Agents.execution_capacity`` used to be in this record too.
    The project-chat block at the end of the warm-up list now loads it as
    well, so omitting the reply step alone no longer leaves it cold;
    ``console_ordinary_tree`` is still reached only through the reply step.
    """
    record = {
        "tldw_chatbook.Chat.console_ordinary_tree": "ordinary submission",
    }
    assert _not_warmed(record, _warm_at_ui_ready(startup_outcome), set()) == record
    assert not _not_warmed(
        record,
        _warm_at_ui_ready(startup_outcome),
        _covered_by_the_warm_up(startup_outcome),
    )
    # Remove one dependency at each boundary in the same fresh process.
    # The ordinary tool preview was cold on the UI loop in the PTY trace.
    preview = "tldw_chatbook.Chat.console_tool_surface_preview"
    assert preview not in startup_outcome["after"]
    assert preview in startup_outcome["prepared"]
    omitted = _mounted_pass_outcome(
        tmp_path, ("tldw_chatbook.Chat.console_agent_reply", preview)
    )
    assert preview not in omitted["prepared"]
    assert (
        _not_warmed(
            record, _warm_at_ui_ready(omitted), _covered_by_the_warm_up(omitted)
        )
        == record
    )


#: Frames that mark the send's own work (the acknowledgement, admission and run
#: start); the UI's ticks and polls lazily import their own modules meanwhile.
SEND_FRAMES = frozenset(
    {
        "request_visible_send",
        "schedule_acknowledged_send",
        "_start_send",
        "_send_console_message_from_visible_action",
        "_run_custodied_turn",
        "run_received_intent",
        "_run_received_intent_bound",
    }
)


def _in_send() -> bool:
    frame = sys._getframe(2)
    while frame is not None:
        if frame.f_code.co_name in SEND_FRAMES:
            return True
        frame = frame.f_back
    return False


@contextlib.contextmanager
def _recording_send_imports() -> Iterator[dict[str, str]]:
    """Record every function-local import statement the send's frames run.

    Yields the record (module name -> the importing function's qualname),
    filled while the block runs. Import statements are recorded whether or
    not the module is already loaded, so the record does not depend on what
    earlier tests imported.
    """
    seen: dict[str, str] = {}
    real = builtins.__import__
    main = threading.main_thread()

    def recording(name, globals=None, locals=None, fromlist=(), level=0):
        full = None
        if threading.current_thread() is main:
            caller = sys._getframe(1).f_code
            if caller.co_name != "<module>" and _in_send():
                full = name
                if level:
                    package = (globals or {}).get("__package__")
                    full = importlib.util.resolve_name("." * level + name, package)
                seen.setdefault(full, caller.co_qualname)
        module = real(name, globals, locals, fromlist, level)
        if full is not None:
            # ``from pkg import submodule`` imports the submodule inside the
            # import system, past this hook; record each fromlist name that
            # is a loaded submodule, or the package (covered as a parent of
            # a listed module) would hide it.
            for item in fromlist or ():
                if item != "*" and f"{full}.{item}" in sys.modules:
                    seen.setdefault(f"{full}.{item}", caller.co_qualname)
        return module

    builtins.__import__ = recording
    try:
        yield seen
    finally:
        builtins.__import__ = real


@contextlib.contextmanager
def _recording_cold_send_loads() -> Iterator[dict[str, str]]:
    """Observe successful cold loads on the UI thread under send frames."""
    seen: dict[str, str] = {}
    real = importlib._bootstrap._find_and_load
    main = threading.main_thread()

    def recording(name, import_):
        cold = (
            threading.current_thread() is main
            and name not in sys.modules
            and _in_send()
        )
        if cold:
            frame = sys._getframe(1)
            stack = []
            while frame is not None:
                stack.append(
                    f"{frame.f_globals.get('__name__')}:{frame.f_code.co_qualname}"
                )
                frame = frame.f_back
        module = real(name, import_)
        if cold:
            seen.setdefault(name, " -> ".join(stack))
        return module

    importlib._bootstrap._find_and_load = recording
    try:
        yield seen
    finally:
        importlib._bootstrap._find_and_load = real


def test_cold_send_load_recorder_observes_module_scope_external_dependencies(
    tmp_path, monkeypatch
):
    root = "pr3339_recorder_root"
    package = "pr3339_recorder_external"
    (tmp_path / f"{root}.py").write_text(
        f"from {package} import child\n", encoding="utf-8"
    )
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / package / "child.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    names = {root, package, f"{package}.child"}
    assert names.isdisjoint(sys.modules)

    def _start_send(name=root):
        return importlib.import_module(name)

    real_loader = importlib._bootstrap._find_and_load
    with _recording_cold_send_loads() as seen:
        _start_send()
    assert names <= seen.keys(), seen
    assert importlib._bootstrap._find_and_load is real_loader

    (tmp_path / "pr3339_recorder_failure.py").write_text(
        "raise ValueError('loader failure')\n", encoding="utf-8"
    )
    importlib.invalidate_caches()

    with pytest.raises(ValueError, match="loader failure"):
        with _recording_cold_send_loads() as failed:
            _start_send("pr3339_recorder_failure")
    assert "pr3339_recorder_failure" not in failed
    assert importlib._bootstrap._find_and_load is real_loader


@pytest.mark.asyncio
async def test_a_harness_send_imports_nothing_lazy_beyond_the_list(
    startup_outcome, monkeypatch
):
    """Each function-local send import is resident after stock startup and warming.

    The mounted harness's send (llama.cpp, a held gateway, no agent tools)
    covers admission, hooks and the durable commit; the live record covers
    the agent's tool providers. Function-local import statements under the
    send's own frames are recorded whether or not the module is already
    loaded, so the check does not depend on what earlier tests imported.
    Which UI-loop work lands inside those frames depends on timing (the
    cost chip's rebuild sometimes does). Both boundaries are measured in a
    fresh mounted app, independently of this pytest process's imports.
    """
    from Tests.UI.test_console_send_acknowledgement import (
        build,
        eager_tasks,
        press,
        ready_console,
        until,
    )

    from tldw_chatbook.Chat import console_first_send_modules as warm

    ready = _warm_at_ui_ready(startup_outcome)
    covered = _covered_by_the_warm_up(startup_outcome)
    preparation_threads = []
    prepare = warm.prepare_send_imports

    def record_preparation(provider):
        preparation_threads.append(threading.get_ident())
        prepare(provider)

    monkeypatch.setattr(warm, "prepare_send_imports", record_preparation)
    host, gateway, _timeline = build()
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            await ready_console(host, pilot, gateway)
            with _recording_send_imports() as seen:

                def _start_send():
                    from tldw_chatbook.Chat import console_voice_input

                    return console_voice_input

                # Exercise this installed recorder's fromlist expansion in a
                # send frame; the real send need not perform dictation sync.
                _start_send()
                assert "tldw_chatbook.Chat.console_voice_input" in seen
                seen.clear()
                press(host, "enter", "\r")
                await until(gateway.validation_started.is_set)
                assert preparation_threads
                assert threading.get_ident() not in preparation_threads
                gateway.validation_release.set()
                await until(lambda: gateway.stream_calls == 1)

    lazy = _not_warmed(seen, ready, covered)
    assert not lazy, f"imported on the UI loop by the send, not warmed: {lazy}"
    assert "tldw_chatbook.Agents.hooks_v2.lifecycle" in seen, "the send never ran hooks"


_EVIDENCE = "The Fresnel lens lets a lighthouse beam reach ships far away."


class _EvidenceLibrary:
    """A started Library whose search finds one note, as the live BM25 run did."""

    def __init__(self, note_id: str) -> None:
        self.note_id = note_id
        self.prewarms = 0
        self.searches = 0

    async def prewarm(self) -> bool:
        self.prewarms += 1
        return True

    async def search(self, query, source_types, mode, **kwargs):
        self.searches += 1
        return {
            "runtime_backend": "local",
            "results": [
                {
                    "source_id": self.note_id,
                    "chunk_id": "chunk-1",
                    "title": "Lighthouse keeping notes",
                    "snippet": _EVIDENCE,
                    "score": 0.9,
                    "source_type": "notes",
                }
            ],
        }


@pytest.mark.asyncio
@private_profile_test
async def test_an_automatic_library_send_loads_only_the_two_library_modules_lazily(
    startup_outcome,
    request,
    monkeypatch,
    tmp_path,
):
    """A private provider-direct Automatic send cold-loads only the Library pair.

    Real preimports run first; a file-backed note passes actual source authority
    and evidence capture before its text reaches the provider request. The old
    statement guard remains independent of the all-namespace cold-load guard.
    Historical timings and the owner decision are documented in the task.
    """
    from types import SimpleNamespace

    from Tests.UI.test_console_send_acknowledgement import (
        build,
        eager_tasks,
        press,
        ready_console,
        until,
    )
    from tldw_chatbook.Chat.console_library_policy import (
        ConsoleAssistantLibraryAccess,
        ConsoleAutoRetrieve,
        ConsoleLibraryPolicyCandidate,
    )

    from Tests.UI.app_factory import (
        _created_databases,
        attach_chachanotes_db,
        swap_app_aliases,
    )
    from tldw_chatbook import config as config_module

    private_root = Path(os.environ["TLDW_TEST_CONFIG_ROOT"]).resolve(strict=True)
    assert config_module.get_cli_config_path().resolve().is_relative_to(private_root)
    assert config_module.save_setting_to_cli_config("console", "agent_runtime", False)
    ready = _warm_at_ui_ready(startup_outcome)
    covered = _covered_by_the_warm_up(startup_outcome)
    host, gateway, _timeline = build()
    app = host.app_instance
    app.app_config.setdefault("console", {})["agent_runtime"] = False
    # The factory retires Console workers before closing their Notes DB.
    db = attach_chachanotes_db(
        app, db_path=tmp_path / "notes.sqlite", client_id="first-send-imports"
    )

    def verify_notes_retired():
        with db.quiesce_connections(timeout_seconds=5):
            assert db.registered_connection_count() == 0

    # The factory drains the runtime and executor first. Its LIFO teardown
    # then verifies quiescence before closing the Notes DB.
    _created_databases.append(SimpleNamespace(close=verify_notes_retired))
    app._wire_chat_conversation_services()
    note_id = db.add_note(title="Lighthouse keeping notes", content=_EVIDENCE)
    library = _EvidenceLibrary(note_id)
    # Last, so the re-published ``app.services`` carries this DB and the
    # citation repository the rewiring rebuilt (the evidence capture reads it).
    swap_app_aliases(app, library_rag_search_service=library)
    requests: list[object] = []
    held_stream = gateway.stream_chat

    async def recorded_stream(resolution, messages, **kwargs):
        requests.append(messages)
        async for chunk in held_stream(resolution, messages, **kwargs):
            yield chunk

    gateway.stream_chat = recorded_stream
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, _composer = await ready_console(host, pilot, gateway)
            store = console._ensure_console_chat_controller().store
            store.stage_session_library_policy(
                store.active_session_id,
                ConsoleLibraryPolicyCandidate(
                    auto_retrieve=ConsoleAutoRetrieve.AUTOMATIC,
                    assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
                ),
            )
            from tldw_chatbook.Chat import console_first_send_modules as warm
            from tldw_chatbook.MCP import server

            completed = []
            prime = server.prime_local_manifest_source

            def record_prime():
                result = prime()
                completed.append(True)
                return result

            monkeypatch.setattr(server, "prime_local_manifest_source", record_prime)
            monkeypatch.setattr(
                host.app_instance, "_pause_between_preimports", lambda gap: None
            )
            await asyncio.to_thread(host.app_instance._preimport_heavy_screens)
            assert completed == [True], (
                "first-send preimport did not finish manifest prime"
            )
            assert warm.FIRST_SEND_MODULES[-1] in sys.modules, (
                "last first-send module absent"
            )
            pair = {f"tldw_chatbook.{name}" for name in LIVE_LIBRARY_FIRST_SEND_IMPORTS}
            assert pair.isdisjoint(sys.modules), (
                f"Library modules already resident: {pair & sys.modules.keys()}"
            )
            assert {
                "pr3339_cold_dependency_probe",
                "pr3339_cold_dependency_probe.child",
            }.isdisjoint(sys.modules)
            with (
                _recording_send_imports() as seen,
                _recording_cold_send_loads() as cold,
            ):
                press(host, "enter", "\r")
                await until(gateway.validation_started.is_set)
                gateway.validation_release.set()
                await until(lambda: gateway.stream_calls == 1)

    assert set(cold) == pair, f"unexpected cold UI-thread send loads: {cold}"
    # Non-vacuity: the send searched the Library, found the note and carried it.
    assert (library.prewarms, library.searches) == (1, 1)
    assert len(requests) == 1 and _EVIDENCE in str(requests[0]), requests
    for name in LIVE_LIBRARY_FIRST_SEND_IMPORTS:
        assert f"tldw_chatbook.{name}" in seen, f"the send never imported {name}"
    lazy = _not_warmed(seen, ready, covered)
    assert set(lazy) == {
        f"tldw_chatbook.{name}" for name in LIVE_LIBRARY_FIRST_SEND_IMPORTS
    }, (
        "an Automatic send's UI-loop imports are no longer exactly the two "
        f"Library modules left lazy on 2026-10-31: {lazy}"
    )


def test_manual_preparation_covers_live_first_send_imports(startup_outcome):
    """Check both warm boundaries against the live PTY record (TASK-33620.15.56)."""
    resident = set(startup_outcome["after"])
    assert {
        "tldw_chatbook.Agents.archive_recovery_tool_provider",
        "tldw_chatbook.Agents.first_request_schemas",
        "tldw_chatbook.Agents.first_request_window",
        "tldw_chatbook.Agents.legacy_hook_ownership",
        "tldw_chatbook.Backup_Recovery.dictionary_source_job",
        "tldw_chatbook.Chat.console_change_review_read",
        "tldw_chatbook.Chat.console_token_rate",
        "tldw_chatbook.RAG_Search.simplified.active_config",
    } <= resident
    assert {
        "tldw_chatbook.Chat.console_gateway_reasoning",
        "tldw_chatbook.Chat.console_compaction_native_prefill",
        "tldw_chatbook.Chat.console_tool_surface_preview",
        "tldw_chatbook.RAG_Search.scope_evidence",
        "tldw_chatbook.Chat.console_external_file_search",
        "tldw_chatbook.Chat.console_local_review_hook",
        "tldw_chatbook.Chat.console_agent_canvas",
        "tldw_chatbook.LLM_Management.llamacpp_connection",
    } <= set(startup_outcome["prepared"])
