"""TASK-34000.33 (L-33c): the queue's "Preparing search index" line.

The import row is already DONE when indexing starts, so the line is queue
state on the registry -- never a job, never persisted -- and reaches it from
the indexer's thread through ``app.call_from_thread``.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tldw_chatbook.Library.library_ingest_jobs import (
    LibraryIngestJobRegistry,
    index_preparation_notifier,
)
from tldw_chatbook.Library.library_ingest_state import (
    LibraryIngestFormState,
    build_library_ingest_state,
)

LINE = "Preparing search index — one-time model download: m from Hugging Face…"
REPO_ROOT = Path(__file__).resolve().parents[2]


def test_the_line_is_queue_state_with_one_notification_per_change():
    registry = LibraryIngestJobRegistry()
    notified: list[int] = []
    registry.add_listener(lambda: notified.append(1))

    registry.set_index_preparation(LINE)
    registry.set_index_preparation(LINE)
    assert registry.index_preparation == LINE
    assert notified == [1]
    assert registry.jobs() == ()

    registry.set_index_preparation(None)
    assert registry.index_preparation == ""
    assert notified == [1, 1]


def test_listeners_can_tell_a_preparation_change_from_a_job_change():
    """preflight-2a row 12: the line must not disarm a pending "Clear finished"."""
    registry = LibraryIngestJobRegistry()
    seen: list[bool] = []
    registry.add_listener(lambda: seen.append(registry.notifying_preparation_only))

    registry.set_index_preparation(LINE)
    registry.submit(source_path="/tmp/a.md")

    assert seen == [True, False]
    assert registry.notifying_preparation_only is False


class _App:
    def __init__(self, registry, *, running: bool = True):
        self.library_ingest_jobs = registry
        self.running = running
        self.marshalled: list[str] = []

    def call_from_thread(self, callback, *args):
        if not self.running:
            raise RuntimeError("App is not running")
        self.marshalled.append(callback.__name__)
        return callback(*args)


def test_the_notifier_marshals_onto_the_app_thread():
    registry = LibraryIngestJobRegistry()
    app = _App(registry)
    notify = index_preparation_notifier(app)

    notify(LINE)
    assert registry.index_preparation == LINE
    assert app.marshalled == ["set_index_preparation"]
    notify(None)
    assert registry.index_preparation == ""


def test_the_notifier_drops_the_line_when_the_app_is_not_running():
    registry = LibraryIngestJobRegistry()
    index_preparation_notifier(_App(registry, running=False))(LINE)
    assert registry.index_preparation == ""


def test_the_canvas_state_carries_the_line():
    state = build_library_ingest_state(
        (), form=LibraryIngestFormState(), index_preparation_line=LINE
    )
    assert state.index_preparation_line == LINE
    assert build_library_ingest_state((), form=LibraryIngestFormState()).index_preparation_line == ""


def test_the_app_passes_the_preparation_notifier_to_the_indexing_hook():
    """Wiring pin (source text, not behaviour); Task 8's live run is the behaviour proof."""
    tree = ast.parse((REPO_ROOT / "tldw_chatbook" / "app.py").read_text(encoding="utf-8"))
    hooks = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "install_media_ingest_hook"
    ]
    assert len(hooks) == 1
    keyword = next(k for k in hooks[0].keywords if k.arg == "preparation_notifier")
    assert isinstance(keyword.value, ast.Call)
    assert getattr(keyword.value.func, "id", None) == "index_preparation_notifier"
    assert [a.id for a in keyword.value.args if isinstance(a, ast.Name)] == ["self"]
