"""How often a wrapped provider call reads the reconnect history when it enters.

Entering a call wrapped by ``recovery_review.unqualified`` read the history
twice in a row: ``_ordinary_operation`` read it, and ``_using`` read it again
on the next line. On Windows each read observes every evidence input, and the
second was 6 of the 12 fresh reads of a Console turn (TASK-40608, counted
2026-11-23), so there the entry trusts the read its own line before made
(``_SKIP_REPEATED_ENTRY_READ``). Every other platform reads twice, as before:
a skipped check is Windows only unless the decision record says otherwise.

These tests run on every platform and select each rule in turn. They were in
``test_windows_admission_evidence_window.py``, which only runs on Windows, so
nothing on Linux or macOS exercised either rule.
"""

from __future__ import annotations

import asyncio
import sys

import pytest

from tldw_chatbook.LLM_Calls import recovery_review


@pytest.fixture
def history(monkeypatch):
    """Stand-ins for a provider wrapper's storage; counts the history reads."""
    state = {"reads": 0, "history": ()}

    class Lease:
        def close(self):
            pass

    def read(path, lease, *, fresh=True):
        state["reads"] += 1
        return state["history"]

    monkeypatch.setattr(recovery_review, "acquire_storage", lambda path: Lease())
    monkeypatch.setattr(recovery_review, "_history", read)
    return state


def test_the_repeated_entry_read_is_skipped_on_windows_only():
    assert recovery_review._SKIP_REPEATED_ENTRY_READ is (sys.platform == "win32")


@pytest.mark.parametrize(("skip", "per_entry"), [(True, 1), (False, 2)], ids=["windows", "posix"])
def test_a_provider_call_reads_the_history_on_entry(monkeypatch, history, skip, per_entry):
    monkeypatch.setattr(recovery_review, "_SKIP_REPEATED_ENTRY_READ", skip)

    inner = recovery_review.unqualified(lambda: "sent")
    assert inner() == "sent"
    assert history["reads"] == per_entry

    history["reads"] = 0
    outer = recovery_review.unqualified(lambda: inner())
    assert outer() == "sent"
    # The outer call makes the operation; the nested one checks the active one.
    assert history["reads"] == 2 * per_entry

    @recovery_review.unqualified
    async def asynchronous():
        return "sent"

    @recovery_review.unqualified
    async def stream():
        yield "item"

    async def items():
        return [item async for item in stream()]

    history["reads"] = 0
    assert asyncio.run(asynchronous()) == "sent"
    assert history["reads"] == per_entry
    history["reads"] = 0
    assert asyncio.run(items()) == ["item"]
    assert history["reads"] == per_entry


@pytest.mark.parametrize("skip", [True, False], ids=["windows", "posix"])
def test_a_history_change_after_entry_is_still_refused(monkeypatch, history, skip):
    monkeypatch.setattr(recovery_review, "_SKIP_REPEATED_ENTRY_READ", skip)
    seen = []

    def provider_call():
        operation = recovery_review._current.get()[0]
        operation.check()  # unchanged since entry
        seen.append("unchanged")
        history["history"] = ({"generation": "restored-meanwhile"},)
        with pytest.raises(recovery_review.ProviderReconnectRequired):
            operation.check()
        with pytest.raises(recovery_review.ProviderReconnectRequired):
            operation.check_request("https://example.invalid/chat/completions", "key")
        seen.append("refused")
        return "done"

    assert recovery_review.unqualified(provider_call)() == "done"
    assert seen == ["unchanged", "refused"]

    # A nested call under the changed history is refused where it enters.
    history["history"] = ()
    nested = recovery_review.unqualified(lambda: "sent")

    def changes_then_calls():
        history["history"] = ({"generation": "restored-meanwhile"},)
        return nested()

    with pytest.raises(recovery_review.ProviderReconnectRequired):
        recovery_review.unqualified(changes_then_calls)()


@pytest.mark.parametrize("skip", [True, False], ids=["windows", "posix"])
def test_entering_with_a_closed_operation_is_refused_without_reading(
    monkeypatch, history, skip
):
    monkeypatch.setattr(recovery_review, "_SKIP_REPEATED_ENTRY_READ", skip)
    operation = recovery_review._Operation(recovery_review.bootstrap.effective_config_path())
    history["reads"] = 0
    operation.close()
    with pytest.raises(recovery_review.ProviderReconnectRequired):
        with recovery_review._using(operation, just_read=True):
            pass
    assert history["reads"] == 0
