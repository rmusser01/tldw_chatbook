"""The shared preparation helper: one process, every check, bounded life (TASK-43480).

ADR-125's 2026-11-29 amendment lets one helper answer every ordinary
``prepare`` instead of one process per connection. These tests pin what the
amendment promises: each request is checked again from nothing, the helper
takes no other operation, and it ends at a refusal, a fault, its idle limit,
a local pause, quit, its parent's death and a fork.

Real helper processes throughout, except where a test says it stands one in.
The helper is POSIX only, so most of this file is too.
"""

from __future__ import annotations

import io
import os
import select
import signal
import sqlite3
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from tldw_chatbook.DB import private_sqlite
from tldw_chatbook.DB import private_sqlite_helper as helper
from tldw_chatbook.DB import private_sqlite_process as process
from tldw_chatbook.DB import private_sqlite_protocol as protocol

posix_only = pytest.mark.skipif(
    os.name != "posix", reason="the SQLite helper process is POSIX only"
)
SUFFIXES = ("", "-wal", "-shm", "-journal")
OPEN = {"version": 1, "operation": "serve_prepare"}


def _deadline(seconds: float = 5.0):
    return process.OperationDeadline(time.monotonic() + seconds)


def _request(path, *, writable: bool = True, create: bool = True):
    return protocol.PrepareRequest(str(path), writable, create, False)


def _frame(
    path, operation: str = "prepare", *, writable=True, create=True, number=None
):
    frame = {
        "version": 1,
        "operation": operation,
        "path": str(path),
        "writable": writable,
        "create_if_missing": create,
        "preserve_source_mode": False,
    }
    if number is not None:
        frame["sequence"] = number
    return frame


def _ok(shared, path):
    response = shared.prepare(_request(path), deadline=_deadline())
    assert response is not None and response["status"] == "ok", response
    return response


@pytest.fixture
def shared(monkeypatch):
    """The process's shared helper with sharing pinned on; none outlives the test."""
    monkeypatch.setattr(process, "_SHARE_PREPARE_HELPER", True)
    owner = process.SHARED_PREPARE_HELPER
    assert owner.retire()
    owner._not_before = 0.0
    yield owner
    retired = owner.retire()
    owner._not_before = 0.0
    assert retired and owner.pid is None


def _leaf_bootstrap() -> str:
    """Source that makes the leaf modules importable without the package."""
    package = Path(process.__file__).resolve().parents[1]
    return f"""
import os, sys, time
from types import ModuleType
from pathlib import Path
package = Path({str(package)!r})
for name, directory in (("tldw_chatbook", package), ("tldw_chatbook.DB", package / "DB"), ("tldw_chatbook.Utils", package / "Utils")):
    namespace = ModuleType(name)
    namespace.__path__ = [str(directory)]
    sys.modules[name] = namespace
"""


def _helper_with(setting: str) -> list[str]:
    """The real helper loop, started with one module setting changed."""
    code = (
        _leaf_bootstrap()
        + f"""
from tldw_chatbook.DB import private_sqlite_helper as helper
{setting}
os.environ.pop("_TLDW_PRIVATE_SQLITE_PARENT_PID", None)
raise SystemExit(helper.run(os.getppid()))
"""
    )
    return [sys.executable, "-I", "-S", "-c", code]


#: A stand-in that opens as the shared helper, reads one more frame, and then
#: does whatever the test appends. ``ok()`` is a well-formed "ok" that repeats
#: the request's number, as the real helper does.
_STAND_IN = """
import json, os, struct, time
def read():
    head = b''
    while len(head) < 4:
        part = os.read(0, 4 - len(head))
        if not part:
            os._exit(0)
        head += part
    size = struct.unpack('!I', head)[0]
    body = b''
    while len(body) < size:
        body += os.read(0, size - len(body))
    return body
def write(body):
    os.write(1, struct.pack('!I', len(body)) + body)
def ok(number):
    body = {"version": 1, "operation": "prepare", "status": "ok", "result": {
        "main_identity": dict.fromkeys(("dev", "ino", "mode", "uid", "gid", "nlink", "size", "mtime_ns", "ctime_ns"), 1),
        "artifacts": ["already_private", "absent", "absent", "absent"]}}
    if number is not None:
        body["sequence"] = number
    return json.dumps(body, separators=(",", ":")).encode()
read()
write(b'{"version":1,"operation":"serve_prepare","status":"ok"}')
N = json.loads(read())["sequence"]
"""


def _stand_in(then: str) -> list[str]:
    return [sys.executable, "-I", "-S", "-c", _STAND_IN + then]


class _RawChild:
    """A real helper driven frame by frame, as the parent's transport would."""

    def __init__(self, command: list[str] | None = None) -> None:
        self.process = subprocess.Popen(
            command or process.SharedPrepareHelper._command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={**os.environ, "_TLDW_PRIVATE_SQLITE_PARENT_PID": str(os.getpid())},
            bufsize=0,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=5)
        for stream in (self.process.stdin, self.process.stdout):
            stream.close()

    def ask(self, payload):
        self.process.stdin.write(protocol.encode_frame(payload))
        return self.read()

    def read(self, timeout: float = 5.0):
        data = b""
        expected = 4
        while len(data) < expected:
            ready, _, _ = select.select([self.process.stdout], [], [], timeout)
            assert ready, "the helper did not answer"
            part = os.read(self.process.stdout.fileno(), expected - len(data))
            assert part, "the helper closed its output"
            data += part
            if len(data) == 4 and expected == 4:
                expected += struct.unpack("!I", data)[0]
        return protocol.decode_frame(data)


# --- the protocol (every platform) -------------------------------------------


def test_the_opening_frame_carries_no_path_and_its_reply_no_result():
    assert protocol.SHARED_OPERATION in protocol.OPERATIONS
    assert protocol.decode_frame(protocol.encode_frame(OPEN)) == OPEN
    reply = {**OPEN, "status": "ok"}
    assert protocol.decode_frame(protocol.encode_frame(reply)) == reply
    for wrong in (
        {**OPEN, "path": "/tmp/db"},
        _frame("/tmp/db", "serve_prepare"),
        {**reply, "result": {}},
        {**reply, "identity": {}},
    ):
        with pytest.raises(protocol.ProtocolError):
            protocol.encode_frame(wrong)


def test_a_request_number_is_accepted_on_prepare_and_its_reply_only():
    numbered = _frame("/tmp/db", number=5)
    assert protocol.decode_frame(protocol.encode_frame(numbered)) == numbered
    refusal = {
        "version": 1,
        "operation": "prepare",
        "status": "private_path_error",
        "privacy_status": "operation_failed",
        "reason": "missing_sqlite_artifact",
        "sequence": 5,
    }
    assert protocol.decode_frame(protocol.encode_frame(refusal)) == refusal
    for wrong in (
        _frame("/tmp/db", number=-1),
        _frame("/tmp/db", number=True),
        _frame("/tmp/db", number=5.0),
        _frame("/tmp/db", number=protocol.MAX_SEQUENCE + 1),
        _frame("/tmp/db", "pin_source", writable=False, create=False, number=5),
        {**OPEN, "sequence": 5},
        {"version": 1, "operation": "close", "sequence": 5},
        {**numbered, "extra": 1},
    ):
        with pytest.raises(protocol.ProtocolError):
            protocol.encode_frame(wrong)


@pytest.mark.parametrize(
    "frame",
    [
        _frame("/tmp/db", number=0),
        {"version": 1, "operation": "prepare", "status": "timeout", "sequence": 5},
    ],
)
def test_numbered_frames_are_validated_once_per_codec_boundary(monkeypatch, frame):
    numbers = []
    validate = protocol.validate_payload

    def observe(payload):
        numbers.append(payload.get("sequence"))
        return validate(payload)

    monkeypatch.setattr(protocol, "validate_payload", observe)
    assert protocol.decode_frame(protocol.encode_frame(frame)) == frame
    assert numbers == [frame["sequence"], frame["sequence"]]


@pytest.mark.parametrize("pinned", [None, True, False])
def test_sharing_is_the_posix_default_and_off_under_pytest(monkeypatch, pinned):
    monkeypatch.setattr(process, "_SHARE_PREPARE_HELPER", pinned)
    assert "PYTEST_CURRENT_TEST" in os.environ
    assert process._sharing() is (pinned if pinned is not None else False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    in_the_app = os.name == "posix"
    assert process._sharing() is (pinned if pinned is not None else in_the_app)


def test_the_parent_stops_reusing_a_helper_before_the_helper_ends_itself():
    assert 0 < process._SHARED_REUSE_SECONDS < helper.SHARED_IDLE_SECONDS


def test_an_idle_wait_between_frames_ends_the_shared_helper_only(monkeypatch):
    """The limit applies while no frame has begun; a begun frame has its own."""
    monkeypatch.setattr(helper.os, "set_blocking", lambda fd, blocking: None)
    monkeypatch.setattr(helper.os, "getppid", lambda: 42)
    monkeypatch.setattr(helper.time, "monotonic", lambda: 10.0)
    monkeypatch.setattr(
        helper.select, "select", lambda reads, writes, errors, timeout: (reads, [], [])
    )
    pipe = helper._PrivatePipe(42)
    pipe._wait(0)  # a one-shot helper has no idle limit
    pipe.idle_until = 10.0
    with pytest.raises(helper._IdleExpired):
        pipe._wait(0)
    pipe.deadline = 11.0  # a frame has begun: its round-trip deadline governs
    pipe._wait(0)


# --- the helper's own loop, in this process ----------------------------------


def _memory_pipe(monkeypatch, *payloads) -> io.BytesIO:
    incoming = io.BytesIO(b"".join(protocol.encode_frame(row) for row in payloads))
    outgoing = io.BytesIO()

    class MemoryPipe:
        deadline = None

        def __init__(self, parent_pid: int) -> None:
            self.parent_pid = parent_pid

        def read(self, count: int) -> bytes:
            return incoming.read(count)

        def write(self, frame: bytes) -> None:
            outgoing.write(frame)

    monkeypatch.setattr(helper, "_PrivatePipe", MemoryPipe)
    return outgoing


def _replies(stream: io.BytesIO) -> list[tuple[str, str]]:
    stream.seek(0)
    rows = []
    while reply := protocol.read_frame(stream):
        rows.append((reply["operation"], reply["status"]))
    return rows


@posix_only
def test_a_helper_found_holding_a_descriptor_answers_and_then_ends(
    tmp_path, monkeypatch
):
    """The reply stands (its checks ran); the next request gets another process."""
    outgoing = _memory_pipe(
        monkeypatch,
        OPEN,
        _frame(tmp_path / "a", number=1),
        _frame(tmp_path / "b", number=2),
        _frame(tmp_path / "c", number=3),
    )
    clean = frozenset({0, 1, 2})
    census = iter([clean, clean, clean, clean | {9}])
    monkeypatch.setattr(helper, "_descriptor_census", lambda: next(census))

    assert helper.run(os.getppid()) == 0

    assert _replies(outgoing) == [
        ("serve_prepare", "ok"),
        ("prepare", "ok"),
        ("prepare", "ok"),
    ]
    assert (tmp_path / "b").exists() and not (tmp_path / "c").exists()


def test_a_helper_that_cannot_list_its_descriptors_does_not_become_shared(
    tmp_path, monkeypatch
):
    """Without the look between requests there is no shared mode, only refusal."""
    outgoing = _memory_pipe(monkeypatch, OPEN, _frame(tmp_path / "a", number=1))
    monkeypatch.setattr(helper, "_descriptor_census", lambda: None)

    assert helper.run(os.getppid()) == 0

    assert _replies(outgoing) == [("serve_prepare", "helper_unavailable")]
    assert not (tmp_path / "a").exists()


@posix_only
def test_the_descriptor_census_sees_one_more_open_file():
    before = helper._descriptor_census()
    if before is None:
        pytest.skip("no descriptor listing on this platform")
    fd = os.open(os.devnull, os.O_RDONLY)
    try:
        assert helper._descriptor_census() == before | {fd}
    finally:
        os.close(fd)
    assert helper._descriptor_census() == before


# --- a real helper, frame by frame -------------------------------------------


@posix_only
@pytest.mark.parametrize(
    "operation", ["pin_source", "tts_exact_current", "recheck_source", "serve_prepare"]
)
def test_the_shared_helper_takes_nothing_but_prepare(tmp_path, operation):
    """A pin or a proof would keep descriptors from one request to the next."""
    path = tmp_path / "db"
    path.touch(mode=0o600)
    payload = (
        _frame(path, operation, writable=False, create=False)
        if operation in {"pin_source", "tts_exact_current"}
        else {"version": 1, "operation": operation}
    )
    with _RawChild() as child:
        assert child.ask(OPEN)["status"] == "ok"
        assert child.ask(_frame(path, create=False, number=1))["status"] == "ok"
        assert child.ask(payload) == {
            "version": 1,
            "operation": operation,
            "status": "protocol_error",
        }
        assert child.process.wait(timeout=5) == 0


@posix_only
@pytest.mark.parametrize("first", ["prepare", "pin_source"])
def test_a_helper_started_for_one_operation_cannot_become_the_shared_one(
    tmp_path, first
):
    path = tmp_path / "db"
    path.touch(mode=0o600)
    with _RawChild() as child:
        opened = child.ask(
            _frame(path, first, writable=first == "prepare", create=False)
        )
        assert opened["status"] == "ok"
        assert child.ask(OPEN)["status"] == "protocol_error"
        assert child.process.wait(timeout=5) == 0


@posix_only
def test_a_real_helper_ends_itself_at_its_idle_limit(tmp_path):
    with _RawChild(_helper_with("helper.SHARED_IDLE_SECONDS = 1.5")) as child:
        assert child.ask(OPEN)["status"] == "ok"
        assert child.ask(_frame(tmp_path / "db", number=1))["status"] == "ok"
        started = time.monotonic()
        assert child.process.wait(timeout=8) == 0
        assert time.monotonic() - started < 6
        ready, _, _ = select.select([child.process.stdout], [], [], 1)
        assert ready and os.read(child.process.stdout.fileno(), 1) == b""


@posix_only
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_real_helper_holds_only_its_pipes_between_requests(tmp_path):
    with _RawChild() as child:
        assert child.ask(OPEN)["status"] == "ok"
        for index in range(3):
            target = tmp_path / f"db{index}"
            for suffix in SUFFIXES:
                Path(f"{target}{suffix}").touch()
            reply = child.ask(_frame(target, create=False, number=index + 1))
            assert reply["status"] == "ok"
            deadline = time.monotonic() + 2.0
            fds = []
            while time.monotonic() < deadline:
                fds = sorted(os.listdir(f"/proc/{child.process.pid}/fd"))
                if fds == ["0", "1", "2"]:
                    break
                time.sleep(0.05)
            assert fds == ["0", "1", "2"]
        assert child.process.poll() is None


@posix_only
def test_a_real_shared_helper_repeats_each_requests_number_and_requires_one(tmp_path):
    """Its pipes are reused, so every reply names the request it answers."""
    with _RawChild() as child:
        assert child.ask(OPEN)["status"] == "ok"
        for number in (7, 3, 2**53):
            reply = child.ask(_frame(tmp_path / f"db{number}", number=number))
            assert reply["status"] == "ok" and reply["sequence"] == number
        refused = child.ask(_frame(tmp_path / "absent", create=False, number=9))
        assert refused["status"] == "private_path_error" and refused["sequence"] == 9
        assert child.process.wait(timeout=5) == 0
    with _RawChild() as child:
        assert child.ask(OPEN)["status"] == "ok"
        assert child.ask(_frame(tmp_path / "unnumbered"))["status"] == "protocol_error"
        assert child.process.wait(timeout=5) == 0
    assert not (tmp_path / "unnumbered").exists()


# --- the owner in the app's process ------------------------------------------


@posix_only
def test_one_helper_answers_many_preparations(tmp_path, shared):
    started = shared.started
    pids = set()
    for index in range(12):
        path = tmp_path / f"db{index}"
        response = _ok(shared, path)
        assert response["result"]["artifacts"] == [
            "created_private",
            "absent",
            "absent",
            "absent",
        ]
        assert response["result"]["main_identity"]["ino"] == path.stat().st_ino
        assert path.stat().st_mode & 0o777 == 0o600
        pids.add(shared.pid)
    assert len(pids) == 1 and None not in pids
    assert shared.started == started + 1


@posix_only
def test_every_request_is_checked_again_from_nothing(tmp_path, shared):
    """Nothing is remembered: what was fine a moment ago is refused once it is not."""
    path = tmp_path / "db"
    _ok(shared, path)
    first = shared.pid
    path.unlink()
    path.symlink_to(tmp_path / "elsewhere")

    refused = shared.prepare(_request(path), deadline=_deadline())

    assert refused["status"] == "private_path_error"
    assert str(tmp_path) not in str(refused)
    assert not (tmp_path / "elsewhere").exists()
    # A refusal ends that helper; the next request starts another.
    assert shared.pid is None
    path.unlink()
    _ok(shared, path)
    assert shared.pid not in (None, first)


@posix_only
def test_a_later_request_repairs_sidecars_made_readable_since(tmp_path, shared):
    """The preparation also repairs, so it must run for every connection."""
    path = tmp_path / "db"
    _ok(shared, path)
    pid = shared.pid
    for suffix in SUFFIXES[1:]:
        sidecar = Path(f"{path}{suffix}")
        sidecar.touch()
        sidecar.chmod(0o644)

    response = _ok(shared, path)

    assert (
        response["result"]["artifacts"]
        == ["already_private"] + ["hardened_private"] * 3
    )
    assert all(
        Path(f"{path}{suffix}").stat().st_mode & 0o777 == 0o600 for suffix in SUFFIXES
    )
    assert shared.pid == pid


@posix_only
def test_requests_from_several_threads_share_one_helper(tmp_path, shared):
    started = shared.started
    barrier = threading.Barrier(6)

    def work(worker: int) -> set:
        barrier.wait(5)
        pids = set()
        for index in range(15):
            _ok(shared, tmp_path / f"db-{worker}-{index}")
            pids.add(shared.pid)
        return pids

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = [
            future.result(60) for future in [pool.submit(work, n) for n in range(6)]
        ]

    assert set().union(*results) == {shared.pid}
    assert shared.started == started + 1
    assert len(list(tmp_path.glob("db-*"))) == 90


@posix_only
@pytest.mark.parametrize("spawn_without_fork", [False, True])
def test_the_shared_helper_is_launched_as_a_one_shot_helper_is(
    tmp_path, shared, monkeypatch, spawn_without_fork
):
    """Same fixed entry, parent pid and launch choice (TASK-33620.15.55)."""
    real_popen = subprocess.Popen
    launches = []

    def recording(command, **options):
        launches.append((command, options))
        return real_popen(command, **options)

    # Both names, so this stands in for the real constructor, not a test's.
    monkeypatch.setattr(process.subprocess, "Popen", recording)
    monkeypatch.setattr(process, "_REAL_POPEN", recording)
    monkeypatch.setattr(process, "_SPAWN_WITHOUT_FORK", spawn_without_fork)

    _ok(shared, tmp_path / "db")
    assert shared.retire()

    ((command, options),) = launches
    assert command[:3] == [sys.executable, "-I", "-S"]
    assert command[3].endswith("private_sqlite_helper_entry.py") and len(command) == 4
    assert options["close_fds"] is (not spawn_without_fork)
    assert options["env"]["_TLDW_PRIVATE_SQLITE_PARENT_PID"] == str(os.getpid())
    assert options["stderr"] == subprocess.DEVNULL and options["bufsize"] == 0


@posix_only
def test_an_expired_budget_refuses_before_any_helper_starts(tmp_path, shared):
    started = shared.started
    with pytest.raises(process.HelperTimeoutError):
        shared.prepare(
            _request(tmp_path / "db"),
            deadline=process.OperationDeadline(time.monotonic() - 1),
        )
    assert shared.started == started and not (tmp_path / "db").exists()


@posix_only
def test_a_helper_killed_while_idle_is_replaced_by_the_next_request(tmp_path, shared):
    _ok(shared, tmp_path / "a")
    child = shared._child
    os.kill(child.pid, signal.SIGKILL)
    ready, _, _ = select.select([child.stdout], [], [], 5.0)
    assert ready  # kernel closed stdout once the killed child exited; not reaped yet

    _ok(shared, tmp_path / "b")

    assert shared.pid not in (None, child.pid)
    assert child.returncode == -signal.SIGKILL
    assert child.stdin.closed and child.stdout.closed


@posix_only
def test_a_helper_past_its_idle_limit_is_replaced(tmp_path, shared, monkeypatch):
    monkeypatch.setattr(
        shared, "_command", lambda: _helper_with("helper.SHARED_IDLE_SECONDS = 1.0")
    )
    _ok(shared, tmp_path / "a")
    first = shared._child
    assert first.wait(timeout=5) == 0  # this test is the only thread using it

    _ok(shared, tmp_path / "b")

    assert shared.pid not in (None, first.pid)


@posix_only
def test_the_parent_replaces_a_helper_it_has_not_used_for_a_while(
    tmp_path, shared, monkeypatch
):
    _ok(shared, tmp_path / "a")
    first = shared._child
    monkeypatch.setattr(process, "_SHARED_REUSE_SECONDS", 0.0)

    _ok(shared, tmp_path / "b")

    assert shared.pid not in (None, first.pid)
    assert first.returncode == 0  # ended by end-of-file, not by a signal


@posix_only
def test_a_helper_that_ends_without_answering_hands_the_call_to_a_one_shot_helper(
    tmp_path, shared, monkeypatch
):
    """Nothing was decided, so a fresh process decides it, exactly as before."""
    monkeypatch.setattr(shared, "_command", lambda: _stand_in("os._exit(0)"))
    path = tmp_path / "db"

    assert shared.prepare(_request(path), deadline=_deadline()) is None

    assert shared.pid is None and not path.exists()
    # No second shared helper is tried for a while ...
    started = shared.started
    assert shared.prepare(_request(path), deadline=_deadline()) is None
    assert shared.started == started
    # ... and the seam's entry falls back to a helper of the call's own.
    with process.HELPER_ADMISSION.reserve(
        transient=1, retained=0, deadline=_deadline()
    ) as owner:
        lease = process.HelperLease.prepared(
            _request(path), reservation=owner, deadline=_deadline()
        )
        assert type(lease) is process.HelperLease
        assert lease.initial_response["status"] == "ok"
    assert lease.cleanup_state == "reaped"
    assert path.stat().st_mode & 0o777 == 0o600


@posix_only
@pytest.mark.parametrize(
    "then,error,budget",
    [
        ("time.sleep(30)", "HelperTimeoutError", 1.5),
        (
            "os.write(1, b'\\x00\\x00\\x00\\x02{}'); time.sleep(30)",
            "HelperProtocolError",
            5.0,
        ),
        ("os.write(1, b'\\x00'); os._exit(0)", "HelperProtocolError", 5.0),
        (
            'write(b\'{"version":1,"operation":"close","status":"ok"}\'); time.sleep(30)',
            "HelperProtocolError",
            5.0,
        ),
        (
            'write(b\'{"version":1,"operation":"prepare","status":"helper_unavailable"}\'); time.sleep(30)',
            "HelperUnavailableError",
            5.0,
        ),
        # An "ok" for another request, and one for no request in particular.
        ("write(ok(N + 1)); time.sleep(30)", "HelperProtocolError", 5.0),
        ("write(ok(None)); time.sleep(30)", "HelperProtocolError", 5.0),
    ],
)
def test_a_faulty_reply_refuses_the_call_and_the_helper_is_reaped(
    tmp_path, shared, monkeypatch, then, error, budget
):
    """A timeout or a malformed reply refuses, as it does for a one-shot helper.

    Only the timeout case has a short budget: a slow interpreter start on a
    busy machine must not turn the other cases into timeouts.
    """
    monkeypatch.setattr(shared, "_command", lambda: _stand_in(then))
    started = time.monotonic()

    with pytest.raises(getattr(process, error)) as caught:
        shared.prepare(_request(tmp_path / "secret"), deadline=_deadline(budget))

    assert str(tmp_path) not in str(caught.value)
    assert time.monotonic() - started < 10
    assert shared.pid is None and not shared._unreaped
    assert not (tmp_path / "secret").exists()


@posix_only
def test_a_well_formed_reply_with_the_requests_number_is_accepted(
    tmp_path, shared, monkeypatch
):
    """The control for the two wrong-number cases above."""
    monkeypatch.setattr(
        shared, "_command", lambda: _stand_in("write(ok(N)); time.sleep(30)")
    )
    reply = shared.prepare(_request(tmp_path / "a"), deadline=_deadline())
    assert reply["status"] == "ok" and "sequence" not in reply


@posix_only
def test_a_reply_nobody_asked_for_is_refused_not_taken_as_the_next_answer(
    tmp_path, shared, monkeypatch
):
    """Refused by the call it follows, or failing that by the call it precedes."""
    monkeypatch.setattr(
        shared,
        "_command",
        lambda: _stand_in("write(ok(N)); write(ok(N)); time.sleep(30)"),
    )
    try:
        first = shared.prepare(_request(tmp_path / "a"), deadline=_deadline())
    except process.HelperProtocolError:
        first = None  # the second frame was already there when the first was read
    if first is not None:
        assert first["status"] == "ok"
        time.sleep(0.5)
        with pytest.raises(process.HelperProtocolError):
            shared.prepare(_request(tmp_path / "b"), deadline=_deadline())

    assert shared.pid is None and not shared._unreaped


@posix_only
def test_a_helper_that_cannot_be_started_leaves_the_call_to_a_one_shot_helper(
    tmp_path, shared, monkeypatch
):
    monkeypatch.setattr(
        shared,
        "_command",
        lambda: [sys.executable, "-I", "-S", "-c", "raise SystemExit(3)"],
    )
    assert shared.prepare(_request(tmp_path / "db"), deadline=_deadline()) is None
    assert shared.pid is None and not shared._unreaped
    started = shared.started
    assert shared.prepare(_request(tmp_path / "db"), deadline=_deadline()) is None
    assert shared.started == started


@posix_only
def test_a_predecessor_that_is_not_reaped_keeps_a_second_helper_from_starting(
    tmp_path, shared, monkeypatch
):
    """At most one shared helper is ever alive."""
    _ok(shared, tmp_path / "a")
    child = shared._child
    real_settle = process._settle
    monkeypatch.setattr(process, "_settle", lambda held, **options: False)
    assert shared.retire() is False
    started = shared.started

    assert shared.prepare(_request(tmp_path / "b"), deadline=_deadline()) is None

    assert shared.started == started and not (tmp_path / "b").exists()
    assert child.poll() is None
    monkeypatch.setattr(process, "_settle", real_settle)
    assert shared.retire() is True and child.poll() is not None


@posix_only
def test_cycles_of_use_and_retire_do_not_grow_children_or_descriptors(tmp_path, shared):
    fd_root = "/dev/fd" if sys.platform == "darwin" else "/proc/self/fd"
    _ok(shared, tmp_path / "warm")
    assert shared.retire()
    before = len(os.listdir(fd_root))
    children = []
    for cycle in range(5):
        for index in range(4):
            _ok(shared, tmp_path / f"db-{cycle}-{index}")
        children.append(shared._child)
        assert shared.retire()
    assert [child.returncode for child in children] == [0] * 5
    assert len({child.pid for child in children}) == 5
    assert len(os.listdir(fd_root)) <= before  # nothing new is left open


# --- through the connection seam ---------------------------------------------


def _other_process_can_begin_write(path) -> bool:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sqlite3, sys
connection = sqlite3.connect(sys.argv[1], timeout=0.05, isolation_level=None)
try:
    connection.execute('BEGIN IMMEDIATE')
except sqlite3.OperationalError as error:
    print(error.sqlite_errorcode)
else:
    print(0)
    connection.rollback()
finally:
    connection.close()
""",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    code = int(result.stdout.strip())
    assert code in {0, sqlite3.SQLITE_BUSY}, f"unexpected child SQLite result: {code}"
    return code == 0


@posix_only
@pytest.mark.parametrize("journal_mode", ["WAL", "DELETE"])
def test_connects_through_the_shared_helper_keep_a_live_writers_lock(
    tmp_path, shared, monkeypatch, journal_mode
):
    """ADR-125's own regression, with the helper reused across the connects."""

    def no_one_shot(*args, **kwargs):
        raise AssertionError("a one-shot helper was started")

    monkeypatch.setattr(process.HelperLease, "start", classmethod(no_one_shot))
    path = tmp_path.resolve() / "owned.sqlite"
    started = shared.started
    with closing(sqlite3.connect(path, isolation_level=None)) as owner:
        owner.execute(f"PRAGMA journal_mode={journal_mode}")
        owner.execute("CREATE TABLE sample(value INTEGER)")
        owner.execute("BEGIN IMMEDIATE")
        try:
            assert not _other_process_can_begin_write(path)
            for _ in range(3):
                with closing(
                    private_sqlite.connect_private_sqlite(
                        "db.chachanotes.primary", path
                    )
                ):
                    assert not _other_process_can_begin_write(path)
                assert not _other_process_can_begin_write(path)
            assert owner.in_transaction
        finally:
            owner.rollback()
    assert _other_process_can_begin_write(path)
    assert shared.started == started + 1 and shared.pid is not None
    assert all(
        Path(f"{path}{suffix}").stat().st_mode & 0o777 == 0o600
        for suffix in SUFFIXES
        if Path(f"{path}{suffix}").exists()
    )


@posix_only
def test_a_refusal_from_the_shared_helper_reaches_the_caller_as_before(
    tmp_path, shared, monkeypatch
):
    def no_one_shot(*args, **kwargs):
        raise AssertionError("a one-shot helper was started")

    monkeypatch.setattr(process.HelperLease, "start", classmethod(no_one_shot))
    path = tmp_path.resolve() / "absent.sqlite"
    started = shared.started
    with pytest.raises(private_sqlite.PrivatePathError) as caught:
        private_sqlite.connect_private_sqlite(
            "db.chachanotes.primary", path, must_exist=True
        )
    assert caught.value.result.reason == "missing_sqlite_artifact"
    assert not path.exists()
    # The shared helper gave that answer, and a refusal ended it.
    assert shared.started == started + 1 and shared.pid is None


@posix_only
def test_the_seam_refuses_another_threads_reservation_before_asking_the_helper(
    tmp_path, shared
):
    started = shared.started
    with process.HELPER_ADMISSION.reserve(
        transient=1, retained=0, deadline=_deadline()
    ) as owner:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                process.HelperLease.prepared,
                _request(tmp_path / "db"),
                reservation=owner,
                deadline=_deadline(),
            )
            with pytest.raises(process.HelperUnavailableError):
                future.result(10)
    assert shared.started == started and not (tmp_path / "db").exists()


@posix_only
def test_a_test_that_replaces_popen_sees_every_spawn(tmp_path, shared, monkeypatch):
    real_popen = subprocess.Popen
    spawned = []

    def recording(*args, **kwargs):
        child = real_popen(*args, **kwargs)
        spawned.append(child)
        return child

    _ok(shared, tmp_path / "before")
    earlier = shared._child
    monkeypatch.setattr(process.subprocess, "Popen", recording)

    assert not shared.usable()
    with process.HELPER_ADMISSION.reserve(
        transient=1, retained=0, deadline=_deadline()
    ) as owner:
        lease = process.HelperLease.prepared(
            _request(tmp_path / "db"), reservation=owner, deadline=_deadline()
        )
        assert type(lease) is process.HelperLease
    assert len(spawned) == 1 and lease.cleanup_state == "reaped"
    # The helper from before the replacement was closed, not left running.
    assert shared.pid is None and earlier.returncode == 0


# --- what ends it: a local pause, quit, the parent's death, a fork ------------


@posix_only
def test_a_local_pause_closes_the_helper_and_every_connect_starts_its_own(
    tmp_path, shared, monkeypatch
):
    from tldw_chatbook.Backup_Recovery import storage_admission as storage

    monkeypatch.setattr(shared, "_pause_hook", False)
    listeners = list(storage._pause_listeners)
    monkeypatch.setattr(storage, "_pause_listeners", listeners)
    _ok(shared, tmp_path / "a")
    child = shared._child
    assert shared.retire in listeners

    monkeypatch.setattr(storage, "_pause", object())
    for listener in tuple(listeners):  # as _begin_local_pause calls them
        if listener == shared.retire:
            listener()

    assert shared.pid is None and child.returncode == 0
    assert not shared.usable()
    started = shared.started
    assert shared.prepare(_request(tmp_path / "paused"), deadline=_deadline()) is None
    assert shared.started == started and not (tmp_path / "paused").exists()
    with process.HELPER_ADMISSION.reserve(
        transient=1, retained=0, deadline=_deadline()
    ) as owner:
        lease = process.HelperLease.prepared(
            _request(tmp_path / "b"), reservation=owner, deadline=_deadline()
        )
        assert type(lease) is process.HelperLease
    assert lease.cleanup_state == "reaped" and shared.started == started
    monkeypatch.setattr(storage, "_pause", None)
    _ok(shared, tmp_path / "c")
    assert shared.started == started + 1


@posix_only
def test_a_helper_still_open_when_a_pause_is_noticed_is_closed_first(
    tmp_path, shared, monkeypatch
):
    """Without the listener: the first connect of the pause closes it."""
    from tldw_chatbook.Backup_Recovery import storage_admission as storage

    _ok(shared, tmp_path / "a")
    child = shared._child
    monkeypatch.setattr(storage, "_pause", object())
    with process.HELPER_ADMISSION.reserve(
        transient=1, retained=0, deadline=_deadline()
    ) as owner:
        lease = process.HelperLease.prepared(
            _request(tmp_path / "b"), reservation=owner, deadline=_deadline()
        )
        assert type(lease) is process.HelperLease
    assert shared.pid is None and child.returncode == 0


@posix_only
def test_quit_closes_and_reaps_the_helper(tmp_path, shared, monkeypatch):
    registered = []
    monkeypatch.setattr("atexit.register", lambda function: registered.append(function))
    monkeypatch.setattr(shared, "_exit_hook", False)
    _ok(shared, tmp_path / "a")
    child = shared._child
    assert shared.retire in registered

    assert registered[registered.index(shared.retire)]() is True

    assert child.returncode == 0  # asked to close, not signalled
    assert shared.pid is None and child.stdin.closed and child.stdout.closed
    assert shared.retire() is True  # a second quit hook has nothing left to do


@posix_only
@pytest.mark.parametrize("inherit_write_end", [False, True])
def test_the_parents_death_ends_the_helper_even_with_an_inherited_pipe(
    tmp_path, inherit_write_end
):
    """No exit hook runs here: end-of-file or the parent check must end it."""
    witness = """
import os,select,sys
ready,_,_=select.select([int(sys.argv[1])],[],[],3.5)
if ready and os.read(int(sys.argv[1]),1)==b'':
    print('helper_eof',flush=True)
else:
    print('helper_still_alive',flush=True)
"""
    code = (
        _leaf_bootstrap()
        + f"""
import subprocess
from tldw_chatbook.DB import private_sqlite_process as process
from tldw_chatbook.DB.private_sqlite_protocol import PrepareRequest
process._SHARE_PREPARE_HELPER = True
owner = process.SHARED_PREPARE_HELPER
reply = owner.prepare(PrepareRequest({str(tmp_path / "db")!r},True,True,False),deadline=process.OperationDeadline(None))
assert reply["status"] == "ok", reply
read_fd = owner._child.stdout.fileno()
write_fd = owner._child.stdin.fileno()
subprocess.Popen([sys.executable,'-I','-S','-c',{witness!r},str(read_fd)],pass_fds=(read_fd,write_fd) if {inherit_write_end!r} else (read_fd,),stdin=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
print('parent_ready',flush=True)
os._exit(0)
"""
    )
    child = subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        stdout, stderr = child.communicate(timeout=8)
        assert child.returncode == 0 and not stderr, stderr
        assert stdout.splitlines() == [b"parent_ready", b"helper_eof"]
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=3)
    assert (tmp_path / "db").stat().st_mode & 0o777 == 0o600


@posix_only
def test_a_forked_child_cannot_use_the_helper_and_drops_its_pipes(tmp_path, shared):
    _ok(shared, tmp_path / "a")
    child = shared._child
    pid = os.fork()
    if pid == 0:
        try:
            code = 0
            if shared.usable() or shared._child is not None:
                code = 8
            elif not (child.stdin.closed and child.stdout.closed):
                code = 7
            elif shared.retire() is not True:
                code = 6
            os._exit(code)
        except BaseException:  # noqa: BLE001 - a fork child must not run pytest finalizers
            os._exit(9)
    assert os.waitpid(pid, 0)[1] == 0
    # The helper is still the parent's, and still answers.
    assert child.poll() is None and not child.stdin.closed
    _ok(shared, tmp_path / "b")
    assert shared.pid == child.pid


@posix_only
def test_descriptor_census_ignores_empty_fd_dir_and_falls_back(monkeypatch):
    """An empty/unmounted /proc/self/fd must not disable the leak check."""
    from tldw_chatbook.DB import private_sqlite_helper as helper

    def fake_listdir(root: str) -> list[str]:
        if root == "/proc/self/fd":
            return []
        return ["0", "1", "2"]

    # ``helper.os`` is the process-wide ``os`` module. Undo both patches inside
    # the test body: left in place until teardown, the fake ``fstat`` reached
    # code that runs after the test in CI and read ``.st_size`` from ``object()``.
    with monkeypatch.context() as patch:
        patch.setattr(helper.os, "listdir", fake_listdir)
        patch.setattr(helper.os, "fstat", lambda fd: object())
        falls_back = helper._descriptor_census()

        # If neither candidate proves stdin/stdout are open, fail closed with None.
        patch.setattr(helper.os, "listdir", lambda _root: [])
        fails_closed = helper._descriptor_census()
    assert falls_back == frozenset({0, 1, 2})
    assert fails_closed is None


@posix_only
def test_settle_handles_poll_oserror_and_shares_orderly_deadline(monkeypatch):
    """OSError from child.poll returns False; orderly close shares one 1s budget."""

    class _FailingPollChild:
        stdin = None
        stdout = None
        args = ["helper"]

        def poll(self):
            raise OSError("waitpid failed")

    assert process._settle(_FailingPollChild(), orderly=True) is False

    class _TimedOutCloseChild:
        stdin = None
        stdout = None
        args = ["helper"]

        def __init__(self) -> None:
            self.terminated = False
            self.wait_timeouts: list[float | None] = []
            self._rc: int | None = None

        def poll(self):
            return self._rc

        def terminate(self):
            self.terminated = True
            self._rc = -signal.SIGTERM

        def wait(self, timeout=None):
            self.wait_timeouts.append(timeout)
            if not self.terminated:
                raise subprocess.TimeoutExpired(self.args, timeout)
            return self._rc

    child = _TimedOutCloseChild()
    clock = [100.0]
    monkeypatch.setattr(process.time, "monotonic", lambda: clock[0])

    def slow_close(_child, _frame, _op, deadline):
        # Simulate close consuming its entire 1.0 s orderly deadline.
        clock[0] = deadline.expires_at + 0.01
        raise process.HelperTimeoutError()

    monkeypatch.setattr(process, "_round_trip", slow_close)
    assert process._settle(child, orderly=True) is True
    # Expired orderly close escalates straight to terminate() without a second 1s wait.
    assert child.terminated is True
    assert child.wait_timeouts == [1.0]


@posix_only
def test_prepared_fallback_shares_single_five_second_budget(tmp_path, shared, monkeypatch):
    """Fallback HelperLease.start receives the anchored budget remaining after shared."""
    seen_deadlines: list[float] = []

    def slow_shared_fallback(request, *, deadline):
        seen_deadlines.append(deadline.expires_at)
        time.sleep(0.15)
        return None

    real_start = process.HelperLease.start

    def recording_start(cls, request, *, operation, reservation, deadline):
        seen_deadlines.append(deadline.expires_at)
        return real_start(
            request, operation=operation, reservation=reservation, deadline=deadline
        )

    monkeypatch.setattr(shared, "prepare", slow_shared_fallback)
    monkeypatch.setattr(process.HelperLease, "start", classmethod(recording_start))

    with process.HELPER_ADMISSION.reserve(
        transient=1, retained=0, deadline=_deadline()
    ) as owner:
        before = time.monotonic()
        lease = process.HelperLease.prepared(
            _request(tmp_path / "db"), reservation=owner, deadline=_deadline(30.0)
        )
        assert type(lease) is process.HelperLease
        lease.close()
    assert len(seen_deadlines) == 2
    # Both shared.prepare and fallback HelperLease.start share the exact anchored deadline
    # bounded to <= 5.0 s from entry (never a fresh 5 s window for fallback).
    assert seen_deadlines[0] == seen_deadlines[1]
    assert seen_deadlines[0] - before <= 5.05


@posix_only
def test_base_exception_mid_round_trip_reaps_shared_helper(tmp_path, shared, monkeypatch):
    """A KeyboardInterrupt mid-_round_trip reaps the child and leaves no leak."""
    _ok(shared, tmp_path / "a")
    child = shared._child
    assert child is not None and child.poll() is None

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt("simulated interrupt")

    monkeypatch.setattr(process, "_round_trip", interrupt)
    with pytest.raises(KeyboardInterrupt):
        shared.prepare(_request(tmp_path / "b"), deadline=_deadline())

    assert shared.pid is None
    assert child.poll() is not None
    assert not shared._unreaped


@posix_only
def test_pause_arriving_while_queued_or_mid_round_trip_drops_shared_helper(
    tmp_path, shared, monkeypatch
):
    """Pause during lock wait or mid-exchange falls back and drops the shared child."""
    from tldw_chatbook.Backup_Recovery import storage_admission as storage

    # Case 1: pause arrives while a caller is queued waiting for self._lock.
    _ok(shared, tmp_path / "a")
    first = shared._child
    assert shared._lock.acquire(timeout=2.0)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                shared.prepare, _request(tmp_path / "queued"), deadline=_deadline()
            )
            time.sleep(0.05)
            monkeypatch.setattr(storage, "_pause", object())
            shared._lock.release()
            assert fut.result(timeout=5.0) is None
    except BaseException:
        if shared._lock.locked():
            shared._lock.release()
        raise
    assert shared.pid is None and first.poll() is not None

    # Case 2: pause arrives mid-_round_trip; reply returns, helper is dropped immediately.
    monkeypatch.setattr(storage, "_pause", None)
    _ok(shared, tmp_path / "b")
    second = shared._child
    real_round_trip = process._round_trip

    def pause_mid_exchange(*args, **kwargs):
        reply = real_round_trip(*args, **kwargs)
        monkeypatch.setattr(storage, "_pause", object())
        return reply

    monkeypatch.setattr(process, "_round_trip", pause_mid_exchange)
    reply = shared.prepare(_request(tmp_path / "mid"), deadline=_deadline())
    assert reply is not None and reply["status"] == "ok"
    assert shared.pid is None and second.poll() is not None


@posix_only
def test_oversized_request_near_max_body_bytes_preserves_healthy_helper(
    tmp_path, shared
):
    """Adding SEQUENCE_FIELD past MAX_BODY_BYTES raises HelperProtocolError without dropping helper."""
    from tldw_chatbook.DB import private_sqlite_protocol as proto

    _ok(shared, tmp_path / "a")
    pid = shared.pid
    assert pid is not None

    # Craft a request whose base JSON fits MAX_BODY_BYTES, or crosses it with SEQUENCE_FIELD.
    oversized = _request(tmp_path / ("x" * proto.MAX_BODY_BYTES))
    with pytest.raises(process.HelperProtocolError):
        shared.prepare(oversized, deadline=_deadline())
    # Existing healthy helper was never touched or dropped.
    assert shared.pid == pid
    _ok(shared, tmp_path / "b")
    assert shared.pid == pid
