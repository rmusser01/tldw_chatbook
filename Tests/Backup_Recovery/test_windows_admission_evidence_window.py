"""TASK-40608 D1: Windows reuses admission evidence inside a bounded window.

ADR-126's 2026-11-21 amendment (owner decisions O1 and O3) turns the PERF-07/08
evidence reuse on for Windows. Every stamp there is a native handle open per
path component, so a positive re-observation of confirmed evidence is kept for
``_EVIDENCE_OBSERVATION_SECONDS`` instead of being repeated on every call:

* with the window at 0, reuse and the full derivation agree after every
  mutation, as on POSIX (the oracle below runs the mutations Windows supports);
* inside the window a warm acquisition takes no checked stat at all;
* a change another process makes is seen once the window ends, and reuse then
  agrees with the full derivation after every mutation, including a
  permission change on a folder above the profile;
* an in-process admission write and a local pause end the window at once.

The provider-entry read tests that were here run on every platform now
(``test_reconnect_entry_read.py``).
"""

from __future__ import annotations

import os
import subprocess
import time

import pytest

from Tests.Backup_Recovery.test_admission_evidence_reuse import (
    MUTATIONS,
    REFUSED_BY_THE_DERIVATION,
    _count_derivations,
    _verdict,
)
from Tests.Backup_Recovery.test_bootstrap import local_scope  # noqa: F401
from tldw_chatbook.Backup_Recovery import storage_admission as storage
from tldw_chatbook.Backup_Recovery.control_records import bind_profile

pytestmark = pytest.mark.skipif(os.name != "nt", reason="the window exists on Windows only")

#: The catalog entries that need no POSIX mode bits or symbolic links.
WINDOWS_MUTATIONS = (
    "control-no-change",
    "pending-record-from-subprocess",
    "unrelated-pending-from-subprocess",
    "registry-replaced-from-subprocess",
    "registry-intent-file",
    "profile-record-edited-in-place",
    "enrollment-marker-replaced",
    "config-selector-edited",
    "data-dir-renamed-and-recreated",
    "bootstrap-root-removed",
)


@pytest.fixture
def settled(monkeypatch):
    """Evidence recorded milliseconds ago is reusable (the worst case)."""
    monkeypatch.setattr(storage, "_EVIDENCE_SETTLE_NS", 0)
    monkeypatch.setattr(storage, "_EVIDENCE_REUSE", True)


def test_the_window_is_on_for_windows_only():
    assert storage._EVIDENCE_OBSERVATION_SECONDS == 1.0


@pytest.mark.parametrize("bound", [True, False], ids=["bound", "unbound"])
@pytest.mark.parametrize("mutation", WINDOWS_MUTATIONS)
def test_with_the_window_off_reuse_matches_the_full_derivation(
    local_scope, settled, monkeypatch, tmp_path, mutation, bound  # noqa: F811
):
    monkeypatch.setattr(storage, "_EVIDENCE_OBSERVATION_SECONDS", 0.0)
    root, config, data, _ = local_scope
    if mutation == "profile-record-edited-in-place" and not bound:
        pytest.skip("an unbound selection has no profile record to edit")
    if bound:
        bind_profile(root, config, ("profile",), root / "admission")
    target = data / "store.db"
    startup = storage.acquire_storage()
    try:
        for _ in range(3):  # record evidence, confirm it, then serve from it
            assert _verdict(target)[0] == "allowed"
        MUTATIONS[mutation](root, config, data, tmp_path)
        reused = _verdict(target)
        monkeypatch.setattr(storage, "_EVIDENCE_REUSE", False)
        derived = _verdict(target)
    finally:
        startup.close()

    assert reused == derived, f"{mutation}: reuse gave {reused}, derivation {derived}"
    if mutation in REFUSED_BY_THE_DERIVATION:
        assert derived[0] == "refused", f"{mutation} was expected to refuse: {derived}"


@pytest.mark.parametrize("bound", [True, False], ids=["bound", "unbound"])
def test_a_warm_acquisition_neither_derives_nor_observes(
    local_scope, settled, monkeypatch, bound  # noqa: F811
):
    root, config, data, _ = local_scope
    if bound:
        bind_profile(root, config, ("profile",), root / "admission")
    target = data / "store.db"
    # Wider than the product's one second: on a busy machine five acquisitions
    # can outlast that, and this test is about the stats, not the time.
    monkeypatch.setattr(storage, "_EVIDENCE_OBSERVATION_SECONDS", 30.0)
    startup = storage.acquire_storage()
    try:
        for _ in range(3):
            assert _verdict(target)[0] == "allowed"
        calls = _count_derivations(monkeypatch)
        observed = []
        observe = storage._Evidence.observe

        def counted(self):
            observed.append(self)
            return observe(self)

        monkeypatch.setattr(storage._Evidence, "observe", counted)
        # The windowed path never calls ``observe``; what it must not do is
        # take a checked stat. WindowsOS binds its methods onto the instance.
        stats = []
        checked_stat = storage.os.stat

        def counted_stat(path, *args, **kwargs):
            stats.append(path)
            return checked_stat(path, *args, **kwargs)

        monkeypatch.setattr(storage.os, "stat", counted_stat)
        warm = [_verdict(target) for _ in range(5)]
        monkeypatch.setattr(storage.os, "stat", checked_stat)
        # The control: with the confirmations discarded the same call does stat.
        with storage._lock:
            storage._forget_observations()
        assert _verdict(target)[0] == "allowed"
        monkeypatch.setattr(storage.os, "stat", counted_stat)
        cold_before = len(stats)
        with storage._lock:
            storage._forget_observations()
        assert _verdict(target)[0] == "allowed"
        cold = len(stats) - cold_before
    finally:
        startup.close()

    assert all(verdict[0] == "allowed" for verdict in warm)
    assert calls == {"permission": 0, "scope": 0}, calls
    assert observed == [], "a warm acquisition inside the window re-read stamps"
    assert stats[:cold_before] == [], "a warm acquisition inside the window took a checked stat"
    assert cold > 0, "the control: an acquisition with nothing confirmed stats its inputs"


def test_a_change_from_outside_is_refused_once_the_window_ends(
    local_scope, settled, monkeypatch, tmp_path  # noqa: F811
):
    root, config, data, _ = local_scope
    bind_profile(root, config, ("profile",), root / "admission")
    target = data / "store.db"
    startup = storage.acquire_storage()
    try:
        # Long while the test is inside the window, short only to end it:
        # the "inside" check must not depend on how busy the machine is.
        monkeypatch.setattr(storage, "_EVIDENCE_OBSERVATION_SECONDS", 30.0)
        for _ in range(3):
            assert _verdict(target)[0] == "allowed"
        # No in-process hook sees this write: only the stamps can.
        MUTATIONS["registry-intent-file"](root, config, data, tmp_path)
        inside = _verdict(target)
        monkeypatch.setattr(storage, "_EVIDENCE_OBSERVATION_SECONDS", 0.05)
        time.sleep(0.1)
        after = _verdict(target)
    finally:
        startup.close()

    assert inside[0] == "allowed", "the bounded window is the approved trade (O3)"
    assert after[0] == "refused", after


@pytest.mark.parametrize("bound", [True, False], ids=["bound", "unbound"])
@pytest.mark.parametrize("mutation", WINDOWS_MUTATIONS)
def test_once_the_window_ends_reuse_matches_the_full_derivation(
    local_scope, settled, monkeypatch, tmp_path, mutation, bound  # noqa: F811
):
    """The oracle in the product's own configuration: the window on.

    The oracle above runs with the window at 0, which is the POSIX path. Here
    the evidence is confirmed with the window on, the mutation is made, and
    the comparison is made once the window has ended.
    """
    root, config, data, _ = local_scope
    if mutation == "profile-record-edited-in-place" and not bound:
        pytest.skip("an unbound selection has no profile record to edit")
    if bound:
        bind_profile(root, config, ("profile",), root / "admission")
    target = data / "store.db"
    startup = storage.acquire_storage()
    try:
        for _ in range(3):
            assert _verdict(target)[0] == "allowed"
        MUTATIONS[mutation](root, config, data, tmp_path)
        monkeypatch.setattr(storage, "_EVIDENCE_OBSERVATION_SECONDS", 0.05)
        time.sleep(0.1)
        reused = _verdict(target)
        monkeypatch.setattr(storage, "_EVIDENCE_REUSE", False)
        derived = _verdict(target)
    finally:
        startup.close()

    assert reused == derived, f"{mutation}: reuse gave {reused}, derivation {derived}"
    if mutation in REFUSED_BY_THE_DERIVATION:
        assert derived[0] == "refused", f"{mutation} was expected to refuse: {derived}"


_EVERYONE = "*S-1-1-0"


def _icacls(*arguments: str) -> None:
    completed = subprocess.run(
        ["icacls", *arguments], capture_output=True, text=True, timeout=60, check=False
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.fixture
def ancestor_writable_by_everyone(tmp_path):
    """Grant Everyone modify rights on a folder above the profile; undo it after.

    Yields:
        A function that makes the change, as another process would.
    """
    yield lambda: _icacls(str(tmp_path), "/grant", f"{_EVERYONE}:(M)")
    _icacls(str(tmp_path), "/remove:g", _EVERYONE)


@pytest.mark.parametrize("window", [0.0, 0.05], ids=["window-off", "window-ended"])
def test_a_permission_change_above_the_profile_is_seen_like_the_derivation_sees_it(
    local_scope, settled, monkeypatch, tmp_path, ancestor_writable_by_everyone, window  # noqa: F811
):
    """The first thing the accepted trade names, changed for real.

    "A change made by another process to the owner or permissions of a folder
    above the profile ... is seen within one second." No test changed a
    permission on Windows: the catalogue's entry for it is a POSIX ``chmod``.
    """
    root, config, data, _ = local_scope
    bind_profile(root, config, ("profile",), root / "admission")
    target = data / "store.db"
    startup = storage.acquire_storage()
    try:
        monkeypatch.setattr(storage, "_EVIDENCE_OBSERVATION_SECONDS", 30.0)
        for _ in range(3):
            assert _verdict(target)[0] == "allowed"
        before = storage._posture(tmp_path)
        ancestor_writable_by_everyone()
        with storage.fresh_observation():
            changed = storage._posture(tmp_path)
        assert changed != before, "the control: the checked stat sees the new permissions"
        inside = _verdict(target)
        monkeypatch.setattr(storage, "_EVIDENCE_OBSERVATION_SECONDS", window)
        time.sleep(0.1)
        reused = _verdict(target)
        monkeypatch.setattr(storage, "_EVIDENCE_REUSE", False)
        derived = _verdict(target)
    finally:
        startup.close()

    assert inside[0] == "allowed", "inside the window: the approved trade (O3)"
    assert reused == derived, f"reuse gave {reused}, the derivation {derived}"
    assert derived[0] == "refused", derived


def test_a_fresh_observation_sees_a_change_from_outside_at_once(
    local_scope, settled, tmp_path  # noqa: F811
):
    """The OpenAI reconnect gates do not use the window.

    ``LLM_Calls.recovery_review._history`` reads inside ``fresh_observation``:
    with the window, a review, its approval and a request were accepted
    against an activation record deleted a moment earlier
    (``Tests/Backup_Recovery/test_activation_openai_reconnect.py``).
    """
    root, config, data, _ = local_scope
    bind_profile(root, config, ("profile",), root / "admission")
    target = data / "store.db"
    startup = storage.acquire_storage()
    try:
        for _ in range(3):
            assert _verdict(target)[0] == "allowed"
        MUTATIONS["registry-intent-file"](root, config, data, tmp_path)
        assert storage._observation_window() == 1.0
        with storage.fresh_observation():
            assert storage._observation_window() == 0.0
            with storage.fresh_observation():
                fresh = _verdict(target)
            assert storage._observation_window() == 0.0
        assert storage._observation_window() == 1.0
    finally:
        startup.close()

    assert fresh[0] == "refused", fresh


def test_only_the_next_item_of_an_admitted_stream_uses_the_window(monkeypatch):
    """A provider request is admitted by a read with no window; its items are not.

    One full derivation per streamed item was 1.3 of this gate's 2.2 CPU
    seconds in a two-turn Console journey (2026-11-23), and a real answer has
    hundreds of items.
    """
    from tldw_chatbook.LLM_Calls import recovery_review

    windows = []
    monkeypatch.setattr(
        recovery_review,
        "_witnesses",
        lambda path, lease: windows.append(storage._observation_window()) or (),
    )
    assert recovery_review._history("config", None) == ()
    assert recovery_review._history("config", None, fresh=False) == ()
    assert windows == [0.0, 1.0]

    class Operation:
        def __init__(self):
            self.checks = []

        def check(self, *, fresh=True):
            self.checks.append(fresh)

        def close(self):
            self.checks.append("closed")

    operation = Operation()
    with recovery_review._using(operation):
        pass
    items = (item for item in ("first", "second"))
    stream = recovery_review._OpenAIStream(items, "config", operation)
    assert list(stream) == ["first", "second"]
    # Request admission, two items, and the read that finds the stream exhausted.
    assert operation.checks == [True, False, False, False, "closed"]


def test_an_in_process_admission_write_ends_the_window_at_once(
    local_scope, settled, monkeypatch  # noqa: F811
):
    from tldw_chatbook.Backup_Recovery import bootstrap

    root, config, data, _ = local_scope
    bind_profile(root, config, ("profile",), root / "admission")
    target = data / "store.db"
    startup = storage.acquire_storage()
    try:
        for _ in range(3):
            assert _verdict(target)[0] == "allowed"
        bootstrap.advance_admission_epoch()
        calls = _count_derivations(monkeypatch)
        assert _verdict(target)[0] == "allowed"
    finally:
        startup.close()

    assert calls["scope"] >= 1, "an epoch change must run the derivation again"


def test_a_local_pause_forgets_every_observation(local_scope, settled):  # noqa: F811
    root, config, data, _ = local_scope
    bind_profile(root, config, ("profile",), root / "admission")
    target = data / "store.db"
    startup = storage.acquire_storage()
    try:
        for _ in range(3):
            assert _verdict(target)[0] == "allowed"
        with storage._lock:
            hold = storage._holds[(os.getpid(), str(root))]
            entries = [*hold.evidence.values(), *hold.path_evidence.values()]
            assert entries and any(
                entry.verified_at != storage._NEVER for entry in entries
            )
            assert storage._observed_stats and storage._writable_volumes
            generation = storage._observation_generation
        pause = storage._begin_local_pause()
        try:
            with storage._lock:
                assert all(entry.verified_at == storage._NEVER for entry in entries)
                assert storage._writable_volumes == {}
                assert storage._observed_stats == {} and storage._resolutions == {}
                assert storage._observation_generation == generation + 1
            # Nothing is kept while the pause lasts either.
            assert storage._observation_window() == 0.0
        finally:
            # The startup lease stays in place, as in the running app.
            with storage._changed:
                storage._pause = None
                storage._changed.notify_all()
            del pause
    finally:
        startup.close()
