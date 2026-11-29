"""One switch for every reused look, and one discard for all of them (TASK-40608).

On Windows the storage layer reuses several looks for a second (owner
decisions O1 and O3, ADR-126). A review found that the switch and the discard
each reached only some of them:

* ``fresh_observation()`` left path resolution, a pinned parent's identity,
  the volume state and three ``profile_paths`` looks windowed;
* a local pause left the ``profile_paths`` looks and the qualification file's
  look standing, and a look that began before the pause could be stored
  after it;
* the evidence layer's stat sat on top of the native layer's own reuse, so
  "seen within one second" was two for a folder above a pin.

Every reused look now asks ``storage_admission._observation_window()``. These
tests force the window on, so they run on every platform; elsewhere the
default is no window.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from tldw_chatbook.Backup_Recovery import profile_paths, qualification
from tldw_chatbook.Backup_Recovery import storage_admission as storage

WINDOW = 30.0


@pytest.fixture(autouse=True)
def window_on(monkeypatch):
    """The window forced on, reuse on, no pause, and empty tables around each test."""
    monkeypatch.setattr(storage, "_EVIDENCE_OBSERVATION_SECONDS", WINDOW)
    monkeypatch.setattr(storage, "_EVIDENCE_REUSE", True)
    monkeypatch.setattr(profile_paths, "_SELECTED_DATA_DIR_SECONDS", WINDOW)
    monkeypatch.setattr(profile_paths, "_POSTURE_HELD_SECONDS", WINDOW)
    monkeypatch.setattr(profile_paths, "_DATA_DIR_HELD_SECONDS", WINDOW)
    assert storage._pause is None
    with storage._lock:
        storage._forget_observations()
    yield
    with storage._lock:
        storage._forget_observations()


@contextmanager
def _paused(monkeypatch):
    with monkeypatch.context() as during:
        during.setattr(storage, "_pause", object())
        yield


# --- the switch ---------------------------------------------------------------


def test_there_is_a_window_only_outside_the_three_states(monkeypatch):
    assert storage._observation_window() == WINDOW
    with storage.fresh_observation():
        assert storage._observation_window() == 0.0
        with storage.fresh_observation():
            assert storage._observation_window() == 0.0
        assert storage._observation_window() == 0.0
    assert storage._observation_window() == WINDOW
    with _paused(monkeypatch):
        assert storage._observation_window() == 0.0
    assert storage._observation_window() == WINDOW
    with monkeypatch.context() as off:
        off.setattr(storage, "_EVIDENCE_REUSE", False)
        assert storage._observation_window() == 0.0
    assert storage._observation_window() == WINDOW


def test_a_fresh_observation_also_enters_the_native_layers_switch(monkeypatch):
    entered = []

    @contextmanager
    def native():
        entered.append("in")
        yield
        entered.append("out")

    monkeypatch.setattr(storage, "_native_looks_now", native)
    with storage.fresh_observation():
        assert entered == ["in"]
    assert entered == ["in", "out"]


def _no_window_states(monkeypatch):
    """Each state in which a reused look must be taken now, as a context manager."""

    @contextmanager
    def reuse_off():
        with monkeypatch.context() as off:
            off.setattr(storage, "_EVIDENCE_REUSE", False)
            yield

    return {
        "fresh_observation": storage.fresh_observation,
        "local pause": lambda: _paused(monkeypatch),
        "reuse off": reuse_off,
    }


def test_a_kept_resolution_is_used_only_where_there_is_a_window(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_in_pinned_folder", lambda path: True)
    path = tmp_path / "store.db"
    kept = Path(tmp_path / "kept-answer")
    with storage._lock:
        storage._resolutions[path] = (time.monotonic(), kept)

    assert storage._resolved(path) == kept
    for name, state in _no_window_states(monkeypatch).items():
        with state():
            assert storage._resolved(path) == path.resolve(), name
    with storage._lock:
        assert storage._resolutions[path][1] == kept, "a look made now replaced the kept one"


def test_a_resolution_outside_a_pinned_folder_is_never_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_in_pinned_folder", lambda path: False)
    path = tmp_path / "store.db"
    assert storage._resolved(path) == path.resolve()
    assert path not in storage._resolutions


def test_a_pinned_parents_kept_stat_is_used_only_where_there_is_a_window(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(storage, "is_pinned_root", lambda path: True)
    kept = object()
    with storage._lock:
        storage._observed_stats[tmp_path] = (time.monotonic(), kept)

    assert storage._parent_stat(tmp_path) is kept
    for name, state in _no_window_states(monkeypatch).items():
        with state():
            info = storage._parent_stat(tmp_path)
            assert info is not kept and info.st_ino == storage.os.stat(tmp_path).st_ino, name


def test_a_parent_that_is_not_pinned_is_read_on_every_check(tmp_path, monkeypatch):
    """Any other parent can be replaced, so its identity is never a kept look."""
    monkeypatch.setattr(storage, "is_pinned_root", lambda path: False)
    with storage._lock:
        storage._observed_stats[tmp_path] = (time.monotonic(), object())
    info = storage._parent_stat(tmp_path)
    assert info.st_ino == storage.os.stat(tmp_path).st_ino


# --- the evidence layer's own stat --------------------------------------------


def test_the_evidence_stat_is_taken_now_by_the_native_layer_too(tmp_path, monkeypatch):
    """Two windows must not stack: this layer's look is a real look.

    The native layer reuses a stat of a folder above a pin for a second. The
    evidence layer stamped that result with its own call time and believed it
    for another second.
    """
    entered = []

    @contextmanager
    def native():
        entered.append(1)
        yield

    monkeypatch.setattr(storage, "_native_looks_now", native)
    generation = storage._observation_generation
    began, info = storage._observed_stat(tmp_path, time.monotonic(), WINDOW, generation)
    assert entered == [1] and info is not None
    assert storage._observed_stat(tmp_path, time.monotonic(), WINDOW, generation) == (began, info)
    assert entered == [1], "a stat served from this layer's table looked again"


def _discarding_look(monkeypatch):
    """Make every native look coincide with a discard of all windows."""

    @contextmanager
    def native():
        with storage._lock:
            storage._forget_observations()
        yield

    monkeypatch.setattr(storage, "_native_looks_now", native)


def test_a_stat_begun_before_a_discard_is_not_kept_after_it(tmp_path, monkeypatch):
    storage._observed_stat(tmp_path, time.monotonic(), WINDOW, storage._observation_generation)
    assert tmp_path in storage._observed_stats, "the control: a look is kept"
    with storage._lock:
        storage._forget_observations()
    _discarding_look(monkeypatch)

    _, info = storage._observed_stat(
        tmp_path, time.monotonic(), WINDOW, storage._observation_generation
    )

    assert info is not None
    assert tmp_path not in storage._observed_stats


def test_evidence_confirmed_by_a_look_begun_before_a_discard_stays_unconfirmed(
    tmp_path, monkeypatch
):
    entry = storage._Evidence(("fixture",), (tmp_path,), ())
    assert entry.verified_at == storage._NEVER
    assert storage._current_stamps(entry) == entry.stamps()
    assert entry.verified_at != storage._NEVER, "the control: a matching look confirms"

    entry.verified_at = storage._NEVER
    with storage._lock:
        storage._forget_observations()
    _discarding_look(monkeypatch)

    assert storage._current_stamps(entry) == entry.stamps()
    assert entry.verified_at == storage._NEVER


def test_a_resolution_begun_before_a_discard_is_not_kept_after_it(tmp_path, monkeypatch):
    path = tmp_path / "store.db"

    def pinned_and_discarding(candidate):
        return True

    monkeypatch.setattr(storage, "_in_pinned_folder", pinned_and_discarding)
    assert storage._resolved(path) == path.resolve()
    assert path in storage._resolutions, "the control: a resolution is kept"
    with storage._lock:
        storage._forget_observations()

    class Discarding(type(path)):
        def resolve(self, strict=False):
            with storage._lock:
                storage._forget_observations()
            return Path(str(self)).resolve()

    discarding = Discarding(path)
    assert storage._resolved(discarding) == path.resolve()
    assert discarding not in storage._resolutions


# --- the discard ----------------------------------------------------------------


def test_a_discard_reaches_every_layers_kept_looks(tmp_path, monkeypatch):
    """What a local pause calls: nothing kept anywhere survives it."""
    now = time.monotonic()
    with storage._lock:
        generation = storage._observation_generation
        storage._observed_stats[tmp_path] = (now, object())
        storage._resolutions[tmp_path] = (now, tmp_path)
        storage._writable_volumes["C:\\"] = now
    paths_generation = profile_paths._window_generation
    monkeypatch.setattr(
        profile_paths, "_selected_data_dir", (tmp_path, tmp_path, now, paths_generation)
    )
    monkeypatch.setattr(
        profile_paths, "_posture_held", (object(), (), tmp_path, now, paths_generation)
    )
    monkeypatch.setattr(profile_paths, "_data_dir_held", ((), now, paths_generation))
    monkeypatch.setattr(qualification, "_EVIDENCE_OBSERVED", now)
    evidence_generation = qualification._EVIDENCE_GENERATION

    with storage._lock:
        storage._forget_observations()

    assert storage._observation_generation == generation + 1
    assert storage._observed_stats == {} and storage._resolutions == {}
    assert storage._writable_volumes == {}
    assert profile_paths._selected_data_dir is None
    assert profile_paths._posture_held is None
    assert profile_paths._data_dir_held is None
    assert profile_paths._window_generation == paths_generation + 1
    assert qualification._EVIDENCE_OBSERVED == float("-inf")
    assert qualification._EVIDENCE_GENERATION == evidence_generation + 1


def test_a_pause_that_fails_while_beginning_leaves_no_pause_behind(monkeypatch):
    """An interrupt in a pause listener must not refuse storage for good."""

    def interrupted():
        raise KeyboardInterrupt

    restored = []
    monkeypatch.setattr(storage, "_pause_listeners", [interrupted])
    monkeypatch.setattr(storage, "_release_folder_pins", lambda: None)
    monkeypatch.setattr(storage, "_restore_folder_pins", lambda: restored.append(1))

    with pytest.raises(KeyboardInterrupt):
        storage._begin_local_pause()

    assert storage._pause is None
    assert restored == [1], "the folder pins were not taken again"


def test_a_listener_that_raises_an_ordinary_error_does_not_stop_the_pause(monkeypatch):
    def broken():
        raise RuntimeError("listener failed")

    monkeypatch.setattr(storage, "_pause_listeners", [broken])
    monkeypatch.setattr(storage, "_release_folder_pins", lambda: None)
    pause = storage._begin_local_pause()
    try:
        assert storage._pause is pause
    finally:
        with storage._changed:
            storage._pause = None
            storage._changed.notify_all()


# --- profile_paths ----------------------------------------------------------------


def test_a_profile_window_follows_the_storage_switch(monkeypatch):
    assert profile_paths._window(0.0) == 0.0
    assert profile_paths._window(WINDOW) == WINDOW
    for name, state in _no_window_states(monkeypatch).items():
        with state():
            assert profile_paths._window(WINDOW) == 0.0, name
    monkeypatch.setattr(storage, "_EVIDENCE_OBSERVATION_SECONDS", 0.0)
    assert profile_paths._window(WINDOW) == 0.0


def test_the_default_root_selection_is_kept_only_where_there_is_a_window(
    tmp_path, monkeypatch
):
    selections = []
    answer = [tmp_path / "selected"]

    def select(conventional):
        selections.append(conventional)
        return answer[0]

    monkeypatch.setattr(profile_paths, "_select_default_base_data_dir", select)
    first = profile_paths.selected_default_base_data_dir()
    assert profile_paths.selected_default_base_data_dir() == first
    assert len(selections) == 1
    kept = profile_paths._selected_data_dir
    for name, state in _no_window_states(monkeypatch).items():
        with state():
            before = len(selections)
            fresh = profile_paths.selected_default_base_data_dir()
            assert len(selections) == before + 1 and fresh == first, name
    assert profile_paths._selected_data_dir is kept, "a look made now replaced the kept selection"

    # A look made now that finds another root ends the kept answer for everyone.
    answer[0] = tmp_path / "moved"
    with storage.fresh_observation():
        assert profile_paths.selected_default_base_data_dir() == tmp_path / "moved"
    assert profile_paths._selected_data_dir is None
    before = len(selections)
    assert profile_paths.selected_default_base_data_dir() == tmp_path / "moved"
    assert len(selections) == before + 1


def test_the_config_posture_is_kept_only_where_there_is_a_window(tmp_path, monkeypatch):
    observed = []
    settings, posture = object(), ("posture",)

    def observe(path):
        observed.append(path)
        return posture

    assert profile_paths.posture_holds(tmp_path, settings, posture, observe)
    assert profile_paths.posture_holds(tmp_path, settings, posture, observe)
    assert len(observed) == 1
    for name, state in _no_window_states(monkeypatch).items():
        with state():
            before = len(observed)
            assert profile_paths.posture_holds(tmp_path, settings, posture, observe)
            assert len(observed) == before + 1, name


def test_a_failed_posture_look_made_now_ends_the_kept_confirmation(tmp_path):
    settings, posture = object(), ("posture",)
    answer = [posture]

    def observe(path):
        return answer[0]

    assert profile_paths.posture_holds(tmp_path, settings, posture, observe)
    kept = profile_paths._posture_held
    assert kept is not None, "the control: a confirmation is kept"
    with storage.fresh_observation():
        assert profile_paths.posture_holds(tmp_path, settings, posture, observe)
    assert profile_paths._posture_held is kept, "a look made now replaced the kept one"

    answer[0] = ("changed",)
    with storage.fresh_observation():
        assert not profile_paths.posture_holds(tmp_path, settings, posture, observe)
    assert profile_paths._posture_held is None


def test_a_posture_look_begun_before_a_discard_is_not_kept_after_it(tmp_path):
    settings, posture = object(), ("posture",)

    def observe(path):
        profile_paths.forget_windows()
        return posture

    assert profile_paths.posture_holds(tmp_path, settings, posture, observe)
    assert profile_paths._posture_held is None


def test_a_selection_begun_before_a_discard_is_not_kept_after_it(tmp_path, monkeypatch):
    def select(conventional):
        profile_paths.forget_windows()
        return tmp_path

    monkeypatch.setattr(profile_paths, "_select_default_base_data_dir", select)
    assert profile_paths.selected_default_base_data_dir() == tmp_path
    assert profile_paths._selected_data_dir is None


def test_a_data_directory_look_begun_before_a_discard_is_not_kept_after_it():
    memo = ("key", ("stamps",), "directory")

    def observe(paths):
        profile_paths.forget_windows()
        return memo[1]

    assert profile_paths.data_dir_holds(memo, (), observe)
    assert profile_paths._data_dir_held is None


# --- the witness read for a gate --------------------------------------------------


def test_the_gate_read_looks_at_every_input_now(monkeypatch):
    from tldw_chatbook.Backup_Recovery import generation_witnesses

    windows = []

    def witnesses(path, lease):
        windows.append(storage._observation_window())
        return ["witness"]

    monkeypatch.setattr(generation_witnesses, "_witnesses", witnesses)
    assert generation_witnesses._witnesses_now("path", "lease") == ["witness"]
    assert windows == [0.0]
    assert storage._observation_window() == WINDOW


# --- control-record reads served from a snapshot -------------------------------
# ``_control_snapshot`` serves the registry and the bootstrap records from the
# previous read while the live hold's confirmed evidence is current. Nothing
# tested it directly: it could have gone on serving after an epoch advance, or
# handed out the stored object itself, and the suite would have passed.


@pytest.fixture
def served_root(tmp_path, monkeypatch):
    """A serving hold with confirmed evidence for a selector, as an admitted app has."""
    import os
    import threading
    from collections import OrderedDict
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery import bootstrap

    selector = tmp_path / "config.toml"
    selector.write_text("x")
    monkeypatch.setattr(storage, "effective_config_path", lambda: selector)
    evidence = storage._Evidence(("fixture",), (tmp_path,), (selector,))
    evidence.confirmed = True
    ready, stop = threading.Event(), threading.Event()
    ready.set()
    key = (os.getpid(), str(tmp_path))
    hold = SimpleNamespace(
        key=key,
        names=("fixture",),
        ready=ready,
        stop=stop,
        error=None,
        evidence={str(selector): evidence},
        path_evidence=OrderedDict(),
        derived_evidence=OrderedDict(),
        control_reads=OrderedDict(),
    )
    monkeypatch.setitem(storage._holds, key, hold)
    reads = []

    def read():
        reads.append(1)
        return {"records": [len(reads)]}

    return SimpleNamespace(
        root=tmp_path, hold=hold, evidence=evidence, read=read, reads=reads, bootstrap=bootstrap
    )


def _snapshot(case, key=("records", ())):
    return storage._control_snapshot(case.root, key, case.read)


def test_a_control_read_is_served_as_a_private_copy_while_its_evidence_is_current(served_root):
    first = _snapshot(served_root)
    second = _snapshot(served_root)
    assert served_root.reads == [1], "an unchanged control read was read again"
    assert second == first and second is not first
    # Neither the caller that made the read nor one that was served a copy
    # can change what the next caller gets.
    first["records"].append("changed by the first caller")
    second["records"].append("changed by the caller")
    assert _snapshot(served_root) == {"records": [1]}, "a caller's change reached the kept read"
    assert _snapshot(served_root, ("registry", ())) == {"records": [2]}  # another reader, another entry


@pytest.mark.parametrize(
    "state",
    ["epoch advanced", "local pause", "maintenance thread", "reuse off", "fresh observation",
     "evidence unconfirmed", "another evidence object", "hold not serving", "input changed"],
)
def test_a_control_read_is_read_from_the_files_in_every_other_state(
    served_root, monkeypatch, state
):
    assert _snapshot(served_root) == {"records": [1]}
    assert _snapshot(served_root) == {"records": [1]}  # the control: served
    fresh = None
    if state == "epoch advanced":
        monkeypatch.setattr(
            served_root.bootstrap, "_admission_epoch", served_root.bootstrap._admission_epoch + 1
        )
    elif state == "local pause":
        monkeypatch.setattr(storage, "_pause", object())
    elif state == "maintenance thread":
        monkeypatch.setattr(storage._local, "admitted", True, raising=False)
    elif state == "reuse off":
        monkeypatch.setattr(storage, "_EVIDENCE_REUSE", False)
    elif state == "fresh observation":
        fresh = storage.fresh_observation()
    elif state == "evidence unconfirmed":
        served_root.evidence.confirmed = False
    elif state == "another evidence object":
        replacement = storage._Evidence(("fixture",), (served_root.root,), ())
        replacement.confirmed = True
        served_root.hold.evidence[str(storage.effective_config_path())] = replacement
    elif state == "hold not serving":
        served_root.hold.stop.set()
    elif state == "input changed":
        (served_root.root / "config.toml").write_text("changed and longer")
        with storage._lock:
            storage._forget_observations()
    if fresh is not None:
        with fresh:
            assert _snapshot(served_root) == {"records": [2]}
    else:
        assert _snapshot(served_root) == {"records": [2]}
    assert len(served_root.reads) == 2, f"{state}: the kept read was served"


def test_a_failed_control_read_is_never_kept(served_root):
    def failing():
        raise ValueError("registry_pending")

    with pytest.raises(ValueError, match="registry_pending"):
        storage._control_snapshot(served_root.root, ("records", ()), failing)
    assert not served_root.hold.control_reads
    assert _snapshot(served_root) == {"records": [1]}


def test_the_kept_control_reads_of_a_hold_are_bounded(served_root, monkeypatch):
    monkeypatch.setattr(storage, "_CONTROL_READS_MAX", 3)
    for index in range(7):
        _snapshot(served_root, ("records", (("option", index),)))
    assert len(served_root.hold.control_reads) == 3
    assert list(served_root.hold.control_reads)[-1] == ("records", (("option", 6),))


# --- a discard that lands after the window was read (review, pass 2) ----------
# A pause can begin between a look's read of its window and its read of the
# generation. Read in that order, the look took the new generation and was
# kept during the pause. Each look now reads the generation first.


def _discard_right_after_the_window_is_read(monkeypatch):
    """Every read of the window is followed at once by a discard of all windows."""
    real = storage._observation_window

    def window_then_discard():
        window = real()
        with storage._lock:
            storage._forget_observations()
        return window

    monkeypatch.setattr(storage, "_observation_window", window_then_discard)


def test_a_resolution_is_not_kept_when_a_discard_follows_the_window_read(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_in_pinned_folder", lambda path: True)
    path = tmp_path / "store.db"
    assert storage._resolved(path) == path.resolve()
    assert path in storage._resolutions, "the control: a resolution is kept"
    with storage._lock:
        storage._forget_observations()
    _discard_right_after_the_window_is_read(monkeypatch)
    assert storage._resolved(path) == path.resolve()
    assert path not in storage._resolutions


def test_evidence_is_not_confirmed_when_a_discard_follows_the_window_read(tmp_path, monkeypatch):
    entry = storage._Evidence(("fixture",), (tmp_path,), ())
    _discard_right_after_the_window_is_read(monkeypatch)
    assert storage._current_stamps(entry) == entry.stamps()
    assert entry.verified_at == storage._NEVER
    assert tmp_path not in storage._observed_stats


def test_no_profile_look_is_kept_when_a_discard_follows_the_window_read(tmp_path, monkeypatch):
    settings, posture = object(), ("posture",)
    memo = ("key", ("stamps",), "directory")
    monkeypatch.setattr(profile_paths, "_select_default_base_data_dir", lambda conventional: tmp_path)
    assert profile_paths.posture_holds(tmp_path, settings, posture, lambda path: posture)
    assert profile_paths.data_dir_holds(memo, (), lambda paths: memo[1])
    assert profile_paths.selected_default_base_data_dir() == tmp_path
    assert None not in (
        profile_paths._posture_held,
        profile_paths._data_dir_held,
        profile_paths._selected_data_dir,
    ), "the control: each look is kept"
    with storage._lock:
        storage._forget_observations()

    _discard_right_after_the_window_is_read(monkeypatch)
    assert profile_paths.posture_holds(tmp_path, settings, posture, lambda path: posture)
    assert profile_paths._posture_held is None
    assert profile_paths.data_dir_holds(memo, (), lambda paths: memo[1])
    assert profile_paths._data_dir_held is None
    assert profile_paths.selected_default_base_data_dir() == tmp_path
    assert profile_paths._selected_data_dir is None


# --- the volume-writable look (review, pass 2: it had no test) -----------------

windows_only = pytest.mark.skipif(os.name != "nt", reason="the volume look is kept on Windows only")


@windows_only
def test_the_volume_look_is_kept_only_where_there_is_a_window(tmp_path, monkeypatch):
    looks = []
    monkeypatch.setattr(storage, "volume_read_only", lambda path: looks.append(path) or False)
    key = Path(tmp_path).anchor

    for name, state in _no_window_states(monkeypatch).items():
        with state():
            assert storage._mount_read_only(tmp_path) is False, name
            assert key not in storage._writable_volumes, f"{name}: a look with no window was kept"
    assert len(looks) == 3

    assert storage._mount_read_only(tmp_path) is False
    assert storage._mount_read_only(tmp_path) is False
    assert len(looks) == 4, "one look stands for the window"
    assert key in storage._writable_volumes
    for name, state in _no_window_states(monkeypatch).items():
        with state():
            before = len(looks)
            assert storage._mount_read_only(tmp_path) is False, name
            assert len(looks) == before + 1, f"{name}: the kept look was used"


@windows_only
@pytest.mark.parametrize("failure", [True, OSError("gone"), ValueError("bad")])
def test_a_volume_that_is_read_only_or_unreadable_is_refused_and_never_kept(
    tmp_path, monkeypatch, failure
):
    answers = [False, failure]

    def look(path):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(storage, "volume_read_only", look)
    assert storage._mount_read_only(tmp_path) is False
    assert Path(tmp_path).anchor in storage._writable_volumes, "the control: the first look is kept"
    with storage.fresh_observation():
        assert storage._mount_read_only(tmp_path) is True
    assert Path(tmp_path).anchor not in storage._writable_volumes


@windows_only
def test_a_volume_look_begun_before_a_discard_is_not_kept_after_it(tmp_path, monkeypatch):
    def discarding(path):
        with storage._lock:
            storage._forget_observations()
        return False

    monkeypatch.setattr(storage, "volume_read_only", discarding)
    assert storage._mount_read_only(tmp_path) is False
    assert not storage._writable_volumes


@windows_only
def test_a_volume_look_is_not_kept_when_a_discard_follows_the_window_read(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "volume_read_only", lambda path: False)
    _discard_right_after_the_window_is_read(monkeypatch)
    assert storage._mount_read_only(tmp_path) is False
    assert not storage._writable_volumes


def test_a_pinned_parents_stat_is_not_kept_when_a_discard_follows_the_window_read(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(storage, "is_pinned_root", lambda parent: True)
    assert storage._parent_stat(tmp_path) is not None
    assert tmp_path in storage._observed_stats, "the control: a pinned parent's stat is kept"
    with storage._lock:
        storage._forget_observations()
    _discard_right_after_the_window_is_read(monkeypatch)
    assert storage._parent_stat(tmp_path) is not None
    assert tmp_path not in storage._observed_stats


# --- a kept look carries its generation (review, pass 3) -----------------------
# No lock joins a profile look's comparison of the generation with its store,
# so a discard can run between the two and the store then puts back a look
# that began before the pause. The stamp makes such an entry unusable.


def test_a_profile_look_stored_after_a_discard_is_never_used(tmp_path, monkeypatch):
    settings, posture = object(), ("posture",)
    memo = ("key", ("stamps",), "directory")
    conventional = profile_paths.default_base_data_dir()
    stale = profile_paths._window_generation
    profile_paths.forget_windows()
    now = time.monotonic()
    # What a look that began before the discard would store after it.
    monkeypatch.setattr(profile_paths, "_posture_held", (settings, posture, tmp_path, now, stale))
    monkeypatch.setattr(profile_paths, "_data_dir_held", (memo, now, stale))
    monkeypatch.setattr(
        profile_paths, "_selected_data_dir", (conventional, tmp_path / "stale", now, stale)
    )
    looks = []

    def observe_posture(path):
        looks.append("posture")
        return posture

    def observe_stamps(paths):
        looks.append("data")
        return memo[1]

    def select(root):
        looks.append("selection")
        return tmp_path / "fresh"

    monkeypatch.setattr(profile_paths, "_select_default_base_data_dir", select)
    assert profile_paths.posture_holds(tmp_path, settings, posture, observe_posture)
    assert profile_paths.data_dir_holds(memo, (), observe_stamps)
    assert profile_paths.selected_default_base_data_dir() == tmp_path / "fresh"
    assert looks == ["posture", "data", "selection"]

    # The control: looks stored under the current generation are used.
    assert profile_paths.posture_holds(tmp_path, settings, posture, observe_posture)
    assert profile_paths.data_dir_holds(memo, (), observe_stamps)
    assert profile_paths.selected_default_base_data_dir() == tmp_path / "fresh"
    assert looks == ["posture", "data", "selection"]


def test_a_profile_look_made_now_that_raises_ends_the_kept_answer(tmp_path, monkeypatch):
    settings, posture = object(), ("posture",)
    memo = ("key", ("stamps",), "directory")
    monkeypatch.setattr(profile_paths, "_select_default_base_data_dir", lambda root: tmp_path)
    assert profile_paths.posture_holds(tmp_path, settings, posture, lambda path: posture)
    assert profile_paths.data_dir_holds(memo, (), lambda paths: memo[1])
    assert profile_paths.selected_default_base_data_dir() == tmp_path
    assert None not in (
        profile_paths._posture_held,
        profile_paths._data_dir_held,
        profile_paths._selected_data_dir,
    ), "the control: each look is kept"

    def failing(*arguments):
        raise OSError("gone")

    monkeypatch.setattr(profile_paths, "_select_default_base_data_dir", failing)
    with storage.fresh_observation():
        with pytest.raises(OSError):
            profile_paths.posture_holds(tmp_path, settings, posture, failing)
        assert profile_paths._posture_held is None
        with pytest.raises(OSError):
            profile_paths.data_dir_holds(memo, (), failing)
        assert profile_paths._data_dir_held is None
        with pytest.raises(OSError):
            profile_paths.selected_default_base_data_dir()
        assert profile_paths._selected_data_dir is None


def test_forgetting_the_qualification_window_takes_no_lock():
    """The storage layer calls it under its coordinator lock; a look holds the cache lock throughout."""
    import threading

    done = threading.Event()

    def forget():
        qualification.forget_window()
        done.set()

    generation = qualification._EVIDENCE_GENERATION
    with qualification._EVIDENCE_CACHE_LOCK:
        worker = threading.Thread(target=forget, name="test-forget-window", daemon=True)
        worker.start()
        assert done.wait(10), "forget_window waited for the lock a look holds"
    worker.join(10)
    assert qualification._EVIDENCE_GENERATION == generation + 1


def test_a_selection_in_flight_when_the_kept_one_is_dropped_is_not_kept(tmp_path, monkeypatch):
    """Review, pass 4: ``selection`` drops the kept root and decides again from the disk."""

    def select(conventional):
        # The drop lands while this look is being made.
        profile_paths.forget_selected_default_base_data_dir()
        return tmp_path

    monkeypatch.setattr(profile_paths, "_select_default_base_data_dir", select)
    assert profile_paths.selected_default_base_data_dir() == tmp_path
    assert profile_paths._selected_data_dir is None

    # The drop reports whether there was a kept selection, and ends the other
    # kept looks' standing too (one generation for the module).
    monkeypatch.setattr(profile_paths, "_select_default_base_data_dir", lambda conventional: tmp_path)
    assert profile_paths.selected_default_base_data_dir() == tmp_path
    assert profile_paths._selected_data_dir is not None
    generation = profile_paths._window_generation
    assert profile_paths.forget_selected_default_base_data_dir() is True
    assert profile_paths.forget_selected_default_base_data_dir() is False
    assert profile_paths._window_generation == generation + 2
