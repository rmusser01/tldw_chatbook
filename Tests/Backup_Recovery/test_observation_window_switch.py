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
    began, info = storage._observed_stat(tmp_path, time.monotonic(), WINDOW)
    assert entered == [1] and info is not None
    assert storage._observed_stat(tmp_path, time.monotonic(), WINDOW) == (began, info)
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
    storage._observed_stat(tmp_path, time.monotonic(), WINDOW)
    assert tmp_path in storage._observed_stats, "the control: a look is kept"
    with storage._lock:
        storage._forget_observations()
    _discarding_look(monkeypatch)

    _, info = storage._observed_stat(tmp_path, time.monotonic(), WINDOW)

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
    monkeypatch.setattr(profile_paths, "_selected_data_dir", (tmp_path, tmp_path, now))
    monkeypatch.setattr(profile_paths, "_posture_held", (object(), (), tmp_path, now))
    monkeypatch.setattr(profile_paths, "_data_dir_held", ((), now))
    monkeypatch.setattr(qualification, "_EVIDENCE_OBSERVED", now)
    paths_generation = profile_paths._window_generation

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

    def select(conventional):
        selections.append(conventional)
        return tmp_path / f"selected-{len(selections)}"

    monkeypatch.setattr(profile_paths, "_select_default_base_data_dir", select)
    first = profile_paths.selected_default_base_data_dir()
    assert profile_paths.selected_default_base_data_dir() == first
    assert len(selections) == 1
    for name, state in _no_window_states(monkeypatch).items():
        with state():
            before = len(selections)
            fresh = profile_paths.selected_default_base_data_dir()
            assert len(selections) == before + 1 and fresh != first, name
    assert profile_paths.selected_default_base_data_dir() == first, (
        "a look made now replaced the kept selection"
    )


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
