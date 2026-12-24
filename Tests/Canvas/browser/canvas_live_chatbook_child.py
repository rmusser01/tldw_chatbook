"""Actual TldwCli child driven by a deterministic local provider double."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import Any

# Bind the selected profile and guards before importing application owners.
if os.environ.get("TLDW_MOBILE_CANONICAL_FIXTURE") == "1":
    import sys

    from Tests.network_guard import NetworkMode, install, set_mode
    from Tests.real_profile_guard import install as install_profile_guard

    install_profile_guard()
    install()
    set_mode(NetworkMode.LOOPBACK_ONLY)
    for module in ("sounddevice", "pyaudio"):
        sys.modules[module] = None

from textual.widgets import Button

from Tests.UI.app_factory import (
    _build_test_app,
    drain_active_service_patches,
    drain_created_dirs,
)
from Tests.UI.test_console_native_chat_flow import (
    _configure_native_ready_console,
    _ReadyResolutionGateway,
)
from tldw_chatbook import config as config_module
from tldw_chatbook.Agents.agent_models import FENCE_TOOL_RESULT_PREFIX
from tldw_chatbook.Agents.plain_chat_tool_surface import FULL_AGENT_TOOLS_GATE_KEY
from tldw_chatbook.Chat.console_library_destination import (
    resolve_console_destination,
)
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderResolution
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Widgets.Console.console_canvas_card import ConsoleCanvasCard


async def _wait_for_exact_canvas_card(
    screen: Any,
    *,
    target_revision: str | None,
    attempts: int,
    interval: float,
) -> tuple[ConsoleCanvasCard, Button]:
    """Wait for the exact mounted card action in the current Console session."""

    cards: list[ConsoleCanvasCard] = []
    revision_matches: list[ConsoleCanvasCard] = []
    mounted_matches: list[ConsoleCanvasCard] = []
    session_matches: list[ConsoleCanvasCard] = []
    exact_pairs: list[tuple[ConsoleCanvasCard, Button]] = []
    enabled_pairs: list[tuple[ConsoleCanvasCard, Button]] = []
    store = None
    active_session = None
    for attempt in range(attempts):
        store = getattr(screen, "_console_chat_store", None)
        active_session = getattr(store, "active_session_id", None)
        cards = list(screen.query(ConsoleCanvasCard))
        revision_matches = [
            card for card in cards if card.presentation.revision_id == target_revision
        ]
        if type(target_revision) is not str or not target_revision:
            revision_matches = []
        mounted_matches = [card for card in revision_matches if card.is_mounted]
        session_matches = (
            [card for card in mounted_matches if card.session_id == active_session]
            if type(active_session) is str and active_session
            else []
        )
        exact_pairs = [
            (card, button)
            for card in session_matches
            for button in card.query(Button)
            if button.id == f"canvas-open-revision-{card._id_suffix}"
        ]
        enabled_pairs = [
            (card, button)
            for card, button in exact_pairs
            if button.is_mounted and not button.disabled
        ]
        if enabled_pairs:
            return enabled_pairs[0]
        if attempt + 1 < attempts:
            await asyncio.sleep(interval)

    raise RuntimeError(
        "canvas_card_not_ready("
        f"cards={min(len(cards), 32)},"
        f"revision_matches={min(len(revision_matches), 32)},"
        f"mounted_matches={min(len(mounted_matches), 32)},"
        f"store_present={'true' if store is not None else 'false'},"
        "active_session="
        f"{'true' if type(active_session) is str and bool(active_session) else 'false'},"
        f"session_matches={min(len(session_matches), 32)},"
        f"buttons={min(len(exact_pairs), 32)},"
        f"enabled_buttons={min(len(enabled_pairs), 32)})"
    )


def _document(version: str) -> str:
    return (
        "<!doctype html><html><body>"
        '<h1 id="chatbook-app-canvas">CHATBOOK_APP_CANVAS</h1>'
        f'<p id="chatbook-app-revision">{version}</p>'
        + (
            (
                '<pre data-canvas-diagram="mermaid">flowchart TD\nA[Tea]'
                + (
                    " --> A"
                    if version == "v2"
                    and os.environ.get("TLDW_CANVAS_TEST_PREVIEW_FAILURE") == "1"
                    else ""
                )
                + "</pre>"
            )
            if os.environ.get("TLDW_CANVAS_TEST_CANDIDATE") == "1"
            or os.environ.get("TLDW_CANVAS_RELEASE_POLICY") == "candidate"
            else ""
        )
        + (
            '<button id="release-submit">Send result</button><script>document.getElementById("release-submit").addEventListener("click",()=>canvas.submit({result:"owned pending receipt"}));</script>'
            if os.environ.get("TLDW_CANVAS_RELEASE_POLICY")
            else ""
        )
        + "</body></html>"
    )


def _publish_counter(path: Path, value: int) -> None:
    staged = path.with_name(f".{path.name}.tmp")
    staged.write_text(str(value), encoding="ascii")
    staged.replace(path)


def _publish_owner_receipt(path: Path, value: dict) -> None:
    staged = path.with_name(f".{path.name}.tmp")
    staged.write_text(json.dumps(value), encoding="ascii")
    staged.replace(path)


def _terminal_layout_receipt(app: Any, region: Any) -> dict[str, Any]:
    """Bind pointer geometry to the native compositor's completed root layout."""
    screen = app.screen
    return {
        "width": app.size.width,
        "height": app.size.height,
        "layout_size": list(screen._compositor.size),
        "layout_pending": bool(
            app._resize_event is not None
            or app._resize_timer is not None
            or screen._layout_required
            or screen._recompose_required
            or screen._layout_widgets
        ),
        "composer_region": [region.x, region.y, region.width, region.height],
    }


class _ScriptedCanvasGateway(_ReadyResolutionGateway):
    """Replay two genuine agent/tool cycles without contacting a provider."""

    def __init__(self) -> None:
        self.calls = 0
        self._run_phase = "initial"
        self._discovery = False
        self._canvas_id: str | None = None
        self._revision_id: str | None = None
        self._call_count_path = (
            Path(
                os.environ.get(
                    "TLDW_CANVAS_TEST_DATA_ROOT", os.environ.get("XDG_DATA_HOME", "")
                )
            )
            / "canvas-live-gateway-calls"
        )
        self._tool_status_path = (
            Path(
                os.environ.get(
                    "TLDW_CANVAS_TEST_DATA_ROOT", os.environ.get("XDG_DATA_HOME", "")
                )
            )
            / "canvas-live-tool-status"
        )
        self._disclosure_path = (
            Path(
                os.environ.get(
                    "TLDW_CANVAS_TEST_DATA_ROOT", os.environ.get("XDG_DATA_HOME", "")
                )
            )
            / "canvas-live-tool-disclosure"
        )
        _publish_counter(self._call_count_path, 0)
        self._tool_status_path.write_text("pending", encoding="ascii")
        self._disclosure_path.write_text("pending", encoding="ascii")

    def cached_context_window(self, settings):
        """Use the same offline fallback as the existing native stream fixtures."""
        from tldw_chatbook.Utils.token_counter import resolve_context_window

        return resolve_context_window(settings.provider, settings.model or "")

    async def resolve_context_window(self, settings):
        return self.cached_context_window(settings)

    async def resolve_for_send(self, selection):
        resolution = ConsoleProviderResolution(
            provider=selection.provider,
            base_url=selection.base_url or "http://127.0.0.1:9099",
            model=selection.explicit_model
            or selection.configured_model
            or "canvas-live-model",
            ready=True,
            visible_copy="",
        )
        return replace(
            resolution, resolved_destination=resolve_console_destination(resolution)
        )

    @staticmethod
    def _json_content(content: str):
        candidate = content
        if content.startswith(FENCE_TOOL_RESULT_PREFIX):
            separator = content.find(": ")
            candidate = content[separator + 2 :] if separator >= 0 else ""
        return json.loads(candidate)

    def _latest_canvas(self, messages) -> tuple[str, str]:
        for message in reversed(messages):
            content = message.get("content") if isinstance(message, Mapping) else None
            if not isinstance(content, str):
                continue
            try:
                value = self._json_content(content)
            except json.JSONDecodeError:
                continue
            canvas = value.get("canvas") if isinstance(value, dict) else None
            if (
                isinstance(canvas, dict)
                and isinstance(canvas.get("canvas_id"), str)
                and isinstance(canvas.get("revision_id"), str)
            ):
                return canvas["canvas_id"], canvas["revision_id"]
        raise RuntimeError("canvas_tool_result_missing")

    def _tool_result_status(self, messages, name: str) -> str:
        prefix = f"{FENCE_TOOL_RESULT_PREFIX}{name}: "
        for message in reversed(messages):
            content = message.get("content") if isinstance(message, Mapping) else None
            if not isinstance(content, str) or not content.startswith(prefix):
                continue
            candidate = content[len(prefix) :]
            if candidate.startswith("ERROR: "):
                try:
                    error = json.loads(candidate.removeprefix("ERROR: "))
                except json.JSONDecodeError:
                    return "error:nonjson"
                return f"error:{error.get('code', 'unknown')}"
            try:
                value = json.loads(candidate)
            except json.JSONDecodeError:
                return "result:nonjson"
            return (
                "staged"
                if isinstance(value, dict)
                and value.get("status") == "staged"
                and isinstance(value.get("canvas"), dict)
                else "result:unexpected"
            )
        return "missing"

    @staticmethod
    def _system_prompt(messages) -> str:
        return "\n".join(
            str(message.get("content"))
            for message in messages
            if isinstance(message, Mapping)
            and message.get("role") == "system"
            and isinstance(message.get("content"), str)
        )

    async def stream_chat(self, _resolution, messages, **_kwargs):
        self.calls += 1
        _publish_counter(self._call_count_path, self.calls)
        pause = os.environ.get("TLDW_RETAINED_CONSOLE_PAUSE")
        while self.calls == 1 and pause and not Path(pause).exists():
            await asyncio.sleep(0.02)
        system_prompt = self._system_prompt(messages)
        if self._run_phase in {"initial", "update_initial"}:
            self._discovery = "use find_tools, then load_tools" in system_prompt
            self._disclosure_path.write_text(
                "mode="
                + ("discovery" if self._discovery else "direct")
                + f";find_tools={'find_tools' in system_prompt}"
                + f";load_tools={'load_tools' in system_prompt}"
                + f";canvas_create={'canvas_create' in system_prompt}",
                encoding="ascii",
            )
            if self._discovery:
                self._run_phase = (
                    "update_find" if self._run_phase == "update_initial" else "find"
                )
                yield '```tool_call\n{"name":"find_tools","arguments":{"query":"canvas"}}\n```'
                return
            self._run_phase = (
                "update_create" if self._run_phase == "update_initial" else "create"
            )

        if self._run_phase in {"find", "update_find"}:
            self._run_phase = (
                "update_load" if self._run_phase == "update_find" else "load"
            )
            yield (
                '```tool_call\n{"name":"load_tools","arguments":{"ids":'
                '["canvas:canvas_create","canvas:canvas_update"]}}\n```'
            )
            return

        if self._run_phase in {"load", "update_load"}:
            self._run_phase = (
                "update_create" if self._run_phase == "update_load" else "create"
            )

        if self._run_phase == "create":
            arguments = {
                "title": "Actual Chatbook Canvas",
                "html": _document("v1"),
            }
            self._run_phase = "create_result"
            yield (
                "```tool_call\n"
                + json.dumps({"name": "canvas_create", "arguments": arguments})
                + "\n```"
            )
            return

        if self._run_phase == "update_create":
            if self._canvas_id is None or self._revision_id is None:
                raise RuntimeError("canvas_tool_result_missing")
            arguments = {
                "canvas_id": self._canvas_id,
                "expected_parent_revision_id": self._revision_id,
                "html": _document("v2"),
            }
            self._run_phase = "update_result"
            yield (
                "```tool_call\n"
                + json.dumps({"name": "canvas_update", "arguments": arguments})
                + "\n```"
            )
            return

        if self._run_phase == "create_result":
            self._canvas_id, self._revision_id = self._latest_canvas(messages)
            status = "missing"
            roles: list[str] = []
            for message in reversed(messages):
                if isinstance(message, Mapping):
                    roles.append(str(message.get("role", "unknown")))
                    content = message.get("content")
                else:
                    roles.append(type(message).__name__)
                    content = None
                if not isinstance(content, str):
                    continue
                try:
                    value = self._json_content(content)
                except json.JSONDecodeError:
                    if content.startswith(FENCE_TOOL_RESULT_PREFIX):
                        lowered = content.lower()
                        labels = [
                            label
                            for label in (
                                "unknown",
                                "unavailable",
                                "not found",
                                "scope",
                                "conversation",
                                "session",
                                "authority",
                                "disabled",
                                "temporary",
                                "loaded",
                                "registered",
                                "allowed",
                                "approval",
                                "invalid",
                                "failed",
                            )
                            if label in lowered
                        ]
                        status = (
                            "tool_result_error:" + ",".join(labels or ["other"])
                            if ": error:" in lowered
                            else "tool_result_nonjson"
                        )
                        break
                    continue
                if isinstance(value, dict):
                    status = (
                        "canvas"
                        if isinstance(value.get("canvas"), dict)
                        else str(value.get("error", "non_canvas"))
                    )
                    break
            if status == "missing":
                status = "roles:" + ",".join(roles)
            self._tool_status_path.write_text(status, encoding="utf-8")
            self._run_phase = "update_initial"
            yield "CHATBOOK_CANVAS_CREATED"
            return

        if self._run_phase == "update_result":
            self._tool_status_path.write_text(
                "canvas_create," + self._tool_result_status(messages, "canvas_update"),
                encoding="ascii",
            )
            self._run_phase = "complete"
            yield "CHATBOOK_CANVAS_UPDATED"
            return
        yield "CHATBOOK_CANVAS_UPDATED"


class _ScriptedConsoleGateway(_ScriptedCanvasGateway):
    """One real provider invocation per exact prompt, held after native admission."""

    def __init__(self, root):
        self.root = root
        self.calls = 0
        self._call_lock = Lock()

    async def stream_chat(self, _resolution, messages, **_kwargs):
        prompt = next(
            str(row.get("content", ""))
            for row in reversed(messages)
            if row.get("role") == "user"
        )
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        with self._call_lock:
            self.calls += 1
            _publish_owner_receipt(
                self.root / f"console-entry-{digest}.json",
                {"pid": os.getpid(), "call": self.calls, "prompt": prompt},
            )
            _publish_counter(self.root / "console-gateway-calls", self.calls)
        if os.environ.get("TLDW_LIFECYCLE_BLOCK") == "1":
            import time

            time.sleep(2.5)  # noqa: ASYNC251 - intentional bounded provider stall proves retained fence.
            yield "EXACT_REPLY:" + prompt
            return
        while not (self.root / f"console-release-{digest}").exists():
            await asyncio.sleep(0.02)
        yield "EXACT_REPLY:" + prompt


class _ScriptedFleetConsoleGateway(_ScriptedConsoleGateway):
    """Controlled native tool/worker turns; barriers never grant tool permission."""

    def __init__(self, root):
        super().__init__(root)
        self.phases = {}

    async def stream_chat(self, resolution, messages, **kwargs):
        markers = ("EXACT_FLEET_PARENT", "EXACT_WORKER_A", "EXACT_WORKER_B")
        prompt = next(
            (
                str(row.get("content", ""))
                for row in messages
                if row.get("role") == "user" and str(row.get("content", "")) in markers
            ),
            None,
        )
        if prompt is None:
            async for chunk in super().stream_chat(resolution, messages, **kwargs):
                yield chunk
            return
        with self._call_lock:
            phase = self.phases.get(prompt, 0)
            self.phases[prompt] = phase + 1
            self.calls += 1
            _publish_counter(self.root / "console-gateway-calls", self.calls)
            _publish_owner_receipt(
                self.root / f"fleet-entry-{prompt}-{phase}.json",
                {
                    "pid": os.getpid(),
                    "call": self.calls,
                    "phase": phase,
                    "prompt": prompt,
                    "received": [
                        str(row.get("content", ""))
                        for row in messages
                        if row.get("role") in {"user", "tool"}
                    ],
                },
            )
        if prompt.startswith("EXACT_WORKER_"):
            while not (self.root / f"fleet-release-{prompt}-{phase}").exists():
                await asyncio.sleep(0.02)
            if phase == 0:
                tool = {"name": "find_tools", "arguments": {"query": "date time"}}
                yield "```tool_call\n" + json.dumps(tool) + "\n```"
            else:
                yield "EXACT_WORKER_REPLY:" + prompt
            return
        script = (
            {"name": "spawn_subagent", "arguments": {"task": "EXACT_WORKER_A"}},
            {"name": "spawn_subagent", "arguments": {"task": "EXACT_WORKER_B"}},
            {"name": "find_tools", "arguments": {"query": "character_search ask_user"}},
            {
                "name": "load_tools",
                "arguments": {"ids": ["local:character_search", "local:ask_user"]},
            },
            {"name": "character_search", "arguments": {"limit": 1}},
            {
                "name": "ask_user",
                "arguments": {
                    "questions": [
                        {
                            "header": "Fixture",
                            "question": "Choose the exact fixture answer.",
                            "options": [
                                {"label": "EXACT_ANSWER_A"},
                                {"label": "EXACT_ANSWER_B"},
                            ],
                        }
                    ]
                },
            },
        )
        if phase < len(script):
            yield "```tool_call\n" + json.dumps(script[phase]) + "\n```"
            return
        while not (
            (self.root / f"fleet-release-parent-{phase}").exists()
            or (self.root / "fleet-release-parent").exists()
        ):
            await asyncio.sleep(0.02)
        yield "EXACT_FLEET_PARENT_REPLY"


_FLEET_THREAD_REFS = {}


def _fleet_thread_states():
    return {
        run_id: dict(
            identity,
            alive=bool((thread := reference()) is not None and thread.is_alive()),
        )
        for run_id, (reference, identity) in tuple(_FLEET_THREAD_REFS.items())
    }


def _observe_fleet_lifetimes():
    """Observe finite native call/return sites without replacing guarded methods."""
    import sys
    import threading
    import time
    import traceback
    import weakref

    from tldw_chatbook.Agents.agent_service import AgentService
    from tldw_chatbook.Agents.fleet_coordinator import FleetCoordinator
    from tldw_chatbook.Agents.ordinary_tree import OrdinaryTurn
    from tldw_chatbook.Agents.run_context import current_run_id
    from tldw_chatbook.Agents.run_hooks import RunHooksEngine
    from tldw_chatbook.Agents.run_log import RunLogWriter
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.Chat.console_scratch_space import ConsoleScratchSpaceManager

    path = (
        Path(os.environ["TLDW_CANVAS_TEST_DATA_ROOT"]).parent / "fleet-lifecycle.jsonl"
    )
    lock = threading.Lock()
    sequence = 0
    sites = {}
    for cls, names in (
        (
            ConsoleScratchSpaceManager,
            ("snapshot", "lease", "close", "dispose", "tombstone_all"),
        ),
        (RunHooksEngine, ("fire", "close")),
        (RunLogWriter, ("bind", "append", "close")),
        (AgentService, ("_run_one", "cancel_subagent")),
        (FleetCoordinator, ("finish",)),
        (OrdinaryTurn, ("_retire_scratch",)),
        (ConsoleRuntime, ("_persist_first_send_when_quiescent",)),
        (_ScriptedFleetConsoleGateway, ("stream_chat",)),
    ):
        for name in names:
            function = getattr(cls, name)
            while hasattr(function, "__wrapped__"):
                function = function.__wrapped__
            sites[function.__code__] = cls.__name__ + "." + name

    def observe(frame, event, returned):
        nonlocal sequence
        label = sites.get(frame.f_code)
        if label is None:
            return
        values = frame.f_locals
        owner = values.get("self")
        if (
            label == "AgentService._run_one"
            and event == "call"
            and values.get("agent_kind") == "subagent"
        ):
            thread = threading.current_thread()
            _FLEET_THREAD_REFS[values["precreated_run_id"]] = (
                weakref.ref(thread),
                {"object_id": id(thread), "ident": thread.ident, "name": thread.name},
            )
        state = {"owner_id": id(owner)}
        if isinstance(owner, RunHooksEngine):
            state["closed"] = owner._closed.is_set()
        if isinstance(owner, RunLogWriter):
            state.update(
                active=owner._active, counter=owner._counter, log_dir=str(owner.log_dir)
            )
        if isinstance(owner, ConsoleScratchSpaceManager):
            with owner._condition:
                state.update(
                    disposed=owner._disposed,
                    records=[
                        {
                            "session_id": row.session_id,
                            "root": str(row.snapshot.root),
                            "leases": row.leases,
                            "tombstoned": row.tombstoned,
                        }
                        for row in owner._records.values()
                    ],
                )
        identity = {
            key: values[key]
            for key in (
                "session_id",
                "run_id",
                "parent_run_id",
                "requested_run_id",
                "precreated_run_id",
                "agent_kind",
                "task",
                "handle_id",
                "status",
                "kind",
                "type",
                "event",
            )
            if key in values
        }
        if isinstance(owner, OrdinaryTurn):
            identity["session_id"] = owner.session.id
            state["retired"] = owner.retired.done()
        snapshot = values.get("snapshot")
        if snapshot is not None:
            identity["scratch_root"] = str(snapshot.root)
        row = {
            "time_ns": time.monotonic_ns(),
            "pid": os.getpid(),
            "thread": threading.get_ident(),
            "run_id": current_run_id(),
            "event": label + "." + event,
            "identity": identity,
            "state": state,
            "result": {
                key: getattr(returned, key)
                for key in ("run_id", "status", "blocked", "reason")
                if hasattr(returned, key)
            },
            "returned": returned if isinstance(returned, (int, bool)) else None,
        }
        if (
            frame.f_code.co_name in ("close", "dispose", "tombstone_all")
            and event == "call"
        ):
            row["stack"] = traceback.format_stack(frame, limit=8)
        if frame.f_code.co_name == "stream_chat":
            row["prompts"] = [
                m.get("content") for m in values["messages"] if m.get("role") == "user"
            ]
        with lock:
            sequence += 1
            if sequence > 8192:
                return
            row["sequence"] = sequence
            with path.open("a") as output:
                output.write(json.dumps(row, default=str) + "\n")

    # Local Python 3.12 monitoring touches only these exact original code bodies.
    # PY_RETURN is final completion; PY_YIELD is separately labelled and never
    # counted as coroutine/generator retirement. No native frame is retained.
    monitoring = sys.monitoring
    tool_id = next(
        index for index in range(5, -1, -1) if monitoring.get_tool(index) is None
    )
    monitoring.use_tool_id(tool_id, "task11-fleet-lifetimes")

    def started(code, offset):
        observe(sys._getframe(1), "call", None)

    def finished(code, offset, value):
        observe(sys._getframe(1), "return", value)

    def yielded(code, offset, value):
        observe(sys._getframe(1), "yield", value)

    def cleanup():
        for code in sites:
            monitoring.set_local_events(tool_id, code, monitoring.events.NO_EVENTS)
        for event in (
            monitoring.events.PY_START,
            monitoring.events.PY_RETURN,
            monitoring.events.PY_YIELD,
        ):
            monitoring.register_callback(tool_id, event, None)
        monitoring.free_tool_id(tool_id)
        (path.parent / "fleet-monitor-cleanup.json").write_text(
            json.dumps(
                {
                    "records": sequence,
                    "tool_released": monitoring.get_tool(tool_id) is None,
                }
            )
        )

    try:
        monitoring.register_callback(tool_id, monitoring.events.PY_START, started)
        monitoring.register_callback(tool_id, monitoring.events.PY_RETURN, finished)
        monitoring.register_callback(tool_id, monitoring.events.PY_YIELD, yielded)
        for code, label in sites.items():
            events = monitoring.events.PY_START | monitoring.events.PY_RETURN
            if label == "ConsoleScratchSpaceManager.lease":
                events |= monitoring.events.PY_YIELD
            monitoring.set_local_events(tool_id, code, events)

    except BaseException:
        cleanup()
        raise

    return cleanup


def main() -> None:
    diagnostic_root = os.environ.get("TLDW_CANVAS_TEST_DB_DIAGNOSTICS")
    if diagnostic_root:
        import faulthandler
        import threading
        import time

        diagnostic_path = Path(diagnostic_root)
        diagnostic_path.mkdir(parents=True, exist_ok=True)
        fault_file = (diagnostic_path / f"child-{os.getpid()}-fault.txt").open("w")
        faulthandler.enable(file=fault_file, all_threads=True)
        connect = sqlite3.connect
        rows = []
        diagnostic_lock = threading.Lock()
        owned_root = Path(
            os.environ.get(
                "TLDW_CANVAS_TEST_DATA_ROOT", os.environ.get("XDG_DATA_HOME", "")
            )
        ).resolve()

        def observed_connect(database, *args, **kwargs):
            value = os.fspath(database)
            if value.startswith("file:"):
                value = value[5:].split("?", 1)[0]
            relative = (
                ":memory:"
                if value == ":memory:"
                else str(Path(value).resolve().relative_to(owned_root))
            )
            connection = connect(database, *args, **kwargs)

            def trace(statement):
                # No SQL text, arguments, or generated source crosses this seam.
                operation = statement.lstrip().split(None, 1)[0].upper()
                if operation not in {
                    "SELECT",
                    "INSERT",
                    "UPDATE",
                    "DELETE",
                    "PRAGMA",
                    "BEGIN",
                    "COMMIT",
                    "ROLLBACK",
                    "CREATE",
                    "ALTER",
                    "DROP",
                }:
                    operation = "OTHER"
                with diagnostic_lock:
                    rows.append(
                        {
                            "time": time.monotonic(),
                            "thread": threading.get_ident(),
                            "database": relative,
                            "operation": operation,
                        }
                    )
                    (diagnostic_path / f"child-{os.getpid()}-db.json").write_text(
                        json.dumps(rows[-80:]), encoding="utf-8"
                    )

            connection.set_trace_callback(trace)
            return connection

        sqlite3.connect = observed_connect
    if os.environ.get("TLDW_CANVAS_RELEASE_POLICY"):
        from Tests.Canvas.browser.canvas_release_policy import release_snapshot
        from tldw_chatbook.Canvas import profiles

        snapshot = release_snapshot(os.environ["TLDW_CANVAS_RELEASE_POLICY"])
        profiles.load_profile_snapshot = lambda: snapshot
    elif os.environ.get("TLDW_CANVAS_TEST_CANDIDATE") == "1":
        from dataclasses import replace

        from tldw_chatbook.Canvas import profiles

        base = profiles.load_profile_snapshot()
        snapshot = replace(
            base,
            profiles=tuple(
                replace(row, executable=True, reason=None)
                if row.profile_id == "canvas-v2-mermaid-1"
                else row
                for row in base.profiles
            ),
            default_diagram_profile="canvas-v2-mermaid-1",
        )
        profiles.load_profile_snapshot = lambda: snapshot
    app = None
    database = None
    stop_fleet_observation = None
    try:
        canonical_mode = os.environ.get("TLDW_MOBILE_CANONICAL_FIXTURE") == "1"
        if canonical_mode:
            from tldw_chatbook.app import TldwCli

            if os.environ.get("TLDW_FLEET_FIXTURE") == "1":
                from tldw_chatbook import app_served

                original_control = app_served._handle_served_control_request

                async def observed_control(*args, **kwargs):
                    try:
                        return await original_control(*args, **kwargs)
                    except BaseException:
                        import traceback

                        path = (
                            Path(os.environ["TLDW_CANVAS_TEST_DATA_ROOT"])
                            / "fleet-control-errors.txt"
                        )
                        with path.open("a") as output:
                            output.write(traceback.format_exc())
                        raise

                app_served._handle_served_control_request = observed_control
            app = TldwCli()
        else:
            app = _build_test_app(configured_default="chat")
        data_root = Path(
            os.environ.get(
                "TLDW_CANVAS_TEST_DATA_ROOT", os.environ.get("XDG_DATA_HOME", "")
            )
        )
        data_root.mkdir(parents=True, exist_ok=True)
        if canonical_mode:
            from tldw_chatbook.Backup_Recovery.profile_paths import (
                canonical_console_paths,
            )

            database = app.chachanotes_db
            assert database.db_path == canonical_console_paths(app.app_config)[0]
        else:
            database = CharactersRAGDB(
                data_root / "canvas-live-chatbook.sqlite", "canvas-live-chatbook"
            )
            app.chachanotes_db = database
        # The app factory initially wires services with no DB. Bind the normal
        # saved-conversation reader to this same owned durable database as well.
        app._wire_chat_conversation_services()
        if not canonical_mode:
            _configure_native_ready_console(app, model="gpt-4o")
            if not config_module.save_settings_to_cli_config(
                {
                    "first_run": {"setup_completed": True},
                    "model_catalog": {
                        "auto_refresh_enabled": False,
                        "refresh_consent_recorded": True,
                    },
                }
            ):
                raise RuntimeError("canvas_live_first_run_config_failed")
        app.app_config = config_module.load_settings(force_reload=True)
        app.chat_api_provider_value = "llama_cpp"
        app.chat_api_model_value = "gpt-4o"
        gateway = (
            (
                _ScriptedFleetConsoleGateway(data_root)
                if os.environ.get("TLDW_FLEET_FIXTURE") == "1"
                else _ScriptedConsoleGateway(data_root)
            )
            if canonical_mode
            else _ScriptedCanvasGateway()
        )
        app.console_provider_gateway_factory = lambda: gateway
        recovered_root_revision = None

        async def load_saved_conversation():
            nonlocal recovered_root_revision
            path = data_root / "canvas-live-chatbook.sqlite"
            with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as saved:
                roots = saved.execute(
                    "SELECT d.conversation_id, r.id FROM canvas_documents d "
                    "JOIN canvas_revisions r ON r.canvas_id=d.id "
                    "WHERE d.deleted_at IS NULL AND r.deleted_at IS NULL AND r.sequence=1"
                ).fetchall()
            if len(roots) != 1:
                raise RuntimeError("expected one owned saved Canvas root")
            conversation_id, recovered_root_revision = roots[0]
            loaded = await app.screen._workspace.open_console_workspace_conversation(
                conversation_id
            )
            (data_root / "canvas-live-saved-loaded").write_text(
                "loaded-without-provider"
                if loaded is True and gateway.calls == 0
                else "provider-called"
                if gateway.calls
                else "load-false"
                if loaded is False
                else "load-none",
                encoding="ascii",
            )

        app.action_canvas_fixture_load_saved = load_saved_conversation
        app._bindings.bind("f10", "canvas_fixture_load_saved", priority=True)

        async def reopen_exact_created_card():
            # Test keyboard adapter presses the real transcript-card button;
            # routing, selected revision and authority remain production-owned.
            target_revision = recovered_root_revision or gateway._revision_id
            _card, button = await _wait_for_exact_canvas_card(
                app.screen,
                target_revision=target_revision,
                attempts=300 if recovered_root_revision is not None else 100,
                interval=0.05 if recovered_root_revision is not None else 0.02,
            )
            screen = app.screen
            original_open = screen._open_console_canvas_selection

            def acknowledge_applied_selection():
                handler = app.served_canvas_handler
                scope = handler.scope
                exact = scope is not None and scope.revision_id == target_revision
                pinned = (
                    exact and not handler._authority.describe_selection(scope).following
                )
                if recovered_root_revision is not None:
                    (data_root / "canvas-live-restored-provider-calls").write_text(
                        str(gateway.calls), encoding="ascii"
                    )
                (data_root / "canvas-live-card-pressed").write_text(
                    "selected-pinned" if pinned else "selection-not-applied",
                    encoding="ascii",
                )

            async def observe_open_completion(**kwargs):
                screen._open_console_canvas_selection = original_open
                result = await original_open(**kwargs)
                # The real card handler has no further await after this call;
                # acknowledge on the next refresh, after its dispatch returns.
                app.call_after_refresh(acknowledge_applied_selection)
                return result

            screen._open_console_canvas_selection = observe_open_completion
            button.press()

        app.action_canvas_fixture_reopen = reopen_exact_created_card
        app._bindings.bind("f12", "canvas_fixture_reopen", priority=True)

        observed_input_threads = []

        def acknowledge_composer_focus():
            if os.environ.get("TLDW_CANVAS_TEST_PREVIEW_FAILURE") == "1":
                draft = app.screen.query_one("#console-native-composer").draft_text()
                _publish_owner_receipt(
                    data_root / "canvas-live-repair-receipt",
                    {
                        "draft_sha256": hashlib.sha256(draft.encode()).hexdigest(),
                        "draft_bytes": len(draft.encode()),
                        "provider_calls": gateway.calls,
                    },
                )
            _publish_owner_receipt(
                data_root / "canvas-live-delivery-owner",
                {
                    "served": app._served_canvas_mode,
                    "native_gateway": app.screen._console_runtime().canvas_gateway
                    is not None,
                    "enabled": app.screen._console_runtime()._canvas_enabled(),
                    "control": app.served_canvas_control is not None,
                },
            )
            import threading

            input_thread = app._driver._key_thread
            if not any(thread is input_thread for thread in observed_input_threads):
                observed_input_threads.append(input_thread)
            composer = app.screen.query_one("#console-native-composer")
            region = composer.query_one("#console-command-visible-text").region
            _publish_owner_receipt(
                data_root / "canvas-live-terminal-state",
                {
                    "pid": os.getpid(),
                    "core_path": str(database.db_path),
                    "session_id": app.screen._console_chat_store.active_session_id,
                    "input_thread": input_thread.ident,
                    "input_thread_object": id(input_thread),
                    "input_thread_objects_observed": len(observed_input_threads),
                    "fleet_threads": _fleet_thread_states(),
                    "input_threads": sum(
                        t.name == "textual-input" for t in threading.enumerate()
                    ),
                    **_terminal_layout_receipt(app, region),
                    "draft": composer.draft_text(),
                    "focused_id": app.focused.id if app.focused else None,
                    "mouse": list(app.mouse_position),
                },
            )
            focused = app.focused
            while focused is not None and focused.id != "console-native-composer":
                focused = focused.parent
            (data_root / "canvas-live-composer-focused").write_text(
                "focused" if focused is not None else "other", encoding="ascii"
            )

        if canonical_mode:
            original_setup = app._post_mount_setup

            async def observed_setup():
                nonlocal stop_fleet_observation
                result = await original_setup()
                if os.environ.get("TLDW_FLEET_FIXTURE") == "1":
                    stop_fleet_observation = _observe_fleet_lifetimes()
                _publish_owner_receipt(
                    data_root / "console-app-ready.json",
                    {"pid": os.getpid(), "ui_ready": app._ui_ready},
                )
                return result

            app._post_mount_setup = observed_setup

        if canonical_mode and os.environ.get("TLDW_SECURITY_FIXTURE") == "1":
            from Tests.Backup_Recovery.thread_diagnostics import _error_metadata
            from tldw_chatbook.Canvas.control_protocol import ControlProtocolError

            client = app.served_canvas_control
            if client is not None:
                native_control_start = client.start

                async def observed_control_start():
                    try:
                        return await native_control_start()
                    except BaseException as error:
                        try:
                            record = _error_metadata(error)
                            record["truncated"] = len(record["frames"]) > 8
                            record["frames"] = record["frames"][:8]
                            native_codes = {
                                "authentication_failed",
                                "authentication_required",
                                "authority_unavailable",
                                "backpressure",
                                "broker_not_started",
                                "child_not_connected",
                                "child_revoked",
                                "client_not_connected",
                                "connection_closed",
                                "connection_deadline_exceeded",
                                "console_payload_too_large",
                                "deadline_exceeded",
                                "frame_too_large",
                                "invalid_deadline",
                                "invalid_envelope",
                                "invalid_handler_response",
                                "invalid_host_identity",
                                "invalid_json",
                                "invalid_payload",
                                "invalid_payload_field",
                                "invalid_payload_key",
                                "invalid_payload_value",
                                "invalid_runtime_snapshot_id",
                                "invalid_spawn_environment",
                                "missing_field",
                                "missing_payload_field",
                                "non_loopback_endpoint",
                                "non_loopback_listener",
                                "non_loopback_peer",
                                "out_of_order_reply",
                                "payload_collection_too_large",
                                "payload_too_deep",
                                "payload_value_too_large",
                                "runtime_snapshot_mismatch",
                                "unexpected_child_message",
                                "unexpected_parent_message",
                                "unknown_child",
                                "unknown_field",
                                "unknown_payload_field",
                                "unsupported_relay_type",
                                "unsupported_request_type",
                                "unsupported_type",
                                "unsupported_version",
                            }
                            record["code"] = (
                                error.code
                                if type(error) is ControlProtocolError
                                and error.code in native_codes
                                else "unknown"
                            )
                            while len(json.dumps(record).encode("ascii")) > 4096:
                                record["frames"].pop()
                                record["truncated"] = True
                            _publish_owner_receipt(
                                data_root / "console-control-start-error.json", record
                            )
                        except Exception:  # noqa: BLE001, S110 - optional evidence must preserve native failure.
                            pass
                        raise

                client.start = observed_control_start

            runtime = app.console_runtime
            native_turn = runtime._run_custodied_turn

            async def observed_turn_return(record, **options):
                session_id, turn_id = record.session_id, record.turn_id
                result = await native_turn(record, **options)

                def publish(_completed=None):
                    from tldw_chatbook.Backup_Recovery.inventory import (
                        read_profile_config,
                    )

                    persisted = read_profile_config(
                        config_module._get_effective_config_path()
                    )
                    _publish_owner_receipt(
                        data_root / ("console-turn-returned-" + session_id + ".json"),
                        {
                            "pid": os.getpid(),
                            "session_id": session_id,
                            "turn_id": turn_id,
                            "turn_returned": True,
                            "accepted": getattr(result, "accepted", False) is True,
                            "first_send_persisted": persisted.get("console", {})
                            .get("onboarding", {})
                            .get("first_send_completed")
                            is True,
                        },
                    )

                # Persistence waits for this turn's custody to return.
                pending = runtime._first_send_task
                if pending is None or pending.done():
                    publish()
                else:
                    pending.add_done_callback(publish)
                return result

            runtime._run_custodied_turn = observed_turn_return
            native_receipts = runtime.ensure_remote_receipts

            def observed_receipts(identity, **options):
                receipts = native_receipts(identity, **options)
                if not getattr(receipts, "_fixture_clock_installed", False):
                    native_clock = receipts.monotonic_ns
                    offset = data_root / "fixture-command-clock-offset-ns"
                    receipts.monotonic_ns = lambda: (
                        native_clock()
                        + (int(offset.read_text()) if offset.exists() else 0)
                    )
                    receipts._fixture_clock_installed = True
                return receipts

            runtime.ensure_remote_receipts = observed_receipts

            def request_unsupported_review():
                session_id = runtime.chat_store.active_session_id
                app.run_worker(
                    runtime._select_project_instruction_binding(
                        session_id, (), "no_eligible_folders"
                    ),
                    name="fixture-native-unsupported-review",
                    group="fixture-native-review",
                    exclusive=True,
                )

            def create_native_library_note():
                note_id = app.chachanotes_db.add_note(
                    "EXACT_CANONICAL_LIBRARY_NOTE",
                    'EXACT_CANONICAL_LIBRARY_BODY<img src=x onerror="window.__task11Executed=1">'
                    "<script>window.__task11Executed=2</script>",
                )
                _publish_owner_receipt(
                    data_root / "fixture-native-note.json",
                    {"id": note_id, "core_path": str(app.chachanotes_db.db_path)},
                )

            app.action_fixture_native_note = create_native_library_note
            app._bindings.bind("f8", "fixture_native_note", priority=True)
            app.action_fixture_native_review = request_unsupported_review
            app._bindings.bind("f9", "fixture_native_review", priority=True)

        app.action_canvas_fixture_focus_ack = acknowledge_composer_focus
        app._bindings.bind("f11", "canvas_fixture_focus_ack", priority=True)
        app.run()
    finally:
        if stop_fleet_observation is not None:
            stop_fleet_observation()
        if database is not None:
            database.close()
        drain_active_service_patches()
        drain_created_dirs()


if __name__ == "__main__":
    main()
