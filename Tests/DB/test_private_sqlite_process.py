"""Owned helper admission, bounded transport and captured-child cleanup."""

# ruff: noqa: SIM117 -- keep resource ownership and expected-failure scopes explicit

import asyncio
import importlib
import os
import select
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Barrier, Event

import pytest


def api():
    return importlib.import_module("tldw_chatbook.DB.private_sqlite_process")


def deadline(seconds=2):
    return api().OperationDeadline(time.monotonic() + seconds)


def test_retained_saturation_leaves_transient_envelope_and_atomic_refusal():
    process = api()
    admission = process.HelperAdmission()
    with ExitStack() as stack:
        for _ in range(4):
            stack.enter_context(
                admission.reserve(transient=0, retained=1, deadline=deadline())
            )
        stack.enter_context(
            admission.reserve(transient=2, retained=0, deadline=deadline())
        )
        with pytest.raises(process.HelperTimeoutError):
            admission.reserve(transient=1, retained=1, deadline=deadline(0))
        # Failed pair acquisition must not have consumed its transient half.
        stack.enter_context(
            admission.reserve(transient=2, retained=0, deadline=deadline())
        )


@pytest.mark.parametrize("transient,retained,workers", [(2, 0, 2), (1, 1, 4)])
def test_whole_operation_envelopes_admit_concurrently(transient, retained, workers):
    process = api()
    admission = process.HelperAdmission()
    held = Barrier(workers + 1)
    release = Barrier(workers + 1)

    def own():
        with admission.reserve(
            transient=transient, retained=retained, deadline=deadline()
        ):
            held.wait(3)
            release.wait(3)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(own) for _ in range(workers)]
        held.wait(3)
        try:
            with pytest.raises(process.HelperTimeoutError):
                admission.reserve(transient=1, retained=0, deadline=deadline(0))
        finally:
            release.wait(3)
        for future in futures:
            future.result(3)
    with admission.reserve(transient=4, retained=4, deadline=deadline()):
        pass


@pytest.mark.parametrize(
    "transient,retained", [(5, 0), (0, 5), (-1, 0), (True, 0), (0, 0)]
)
def test_invalid_envelopes_refuse_without_waiting(transient, retained):
    with pytest.raises(api().HelperUnavailableError):
        api().HelperAdmission().reserve(
            transient=transient, retained=retained, deadline=deadline()
        )


def test_expired_deadline_refuses_even_available_capacity():
    with pytest.raises(api().HelperTimeoutError):
        api().HelperAdmission().reserve(transient=1, retained=0, deadline=deadline(0))


def request(path):
    codec = importlib.import_module("tldw_chatbook.DB.private_sqlite_protocol")
    return codec.PrepareRequest(str(path), True, True, False)


def test_actual_preparation_and_nested_borrowing_reap(tmp_path):
    process = api()
    admission = process.HelperAdmission()
    with admission.reserve(transient=2, retained=0, deadline=deadline()) as reservation:
        with reservation.operation_scope():
            with reservation.operation_scope():
                first = process.HelperLease.start(
                    request(tmp_path / "first"),
                    operation="prepare",
                    reservation=reservation,
                    deadline=deadline(),
                )
            second = process.HelperLease.start(
                request(tmp_path / "second"),
                operation="prepare",
                reservation=reservation,
                deadline=deadline(),
            )
            response = first.initial_response
            response["result"]["artifacts"][0] = "absent"
            assert first.initial_result.artifacts[0] == "created_private"
            assert (
                first.initial_result.main_identity.ino
                == (tmp_path / "first").stat().st_ino
            )
            with pytest.raises(process.HelperUnavailableError):
                process.HelperLease.start(
                    request(tmp_path / "excess"),
                    operation="prepare",
                    reservation=reservation,
                    deadline=deadline(),
                )
            with pytest.raises(process.HelperUnavailableError):
                admission.reserve(transient=1, retained=0, deadline=deadline())
            assert not (tmp_path / "excess").exists()
            first.close()
            second.close()
    assert first.cleanup_state == second.cleanup_state == "reaped"
    with admission.reserve(transient=4, retained=4, deadline=deadline()):
        pass


@pytest.mark.skipif(
    sys.platform != "darwin" or not hasattr(select, "poll"), reason="macOS with poll"
)
def test_macos_prepare_and_close_need_no_kernel_event_queue(tmp_path, monkeypatch):
    queues = []
    open_queue = select.kqueue

    def observe_queue():
        queue = open_queue()
        queues.append(queue)
        return queue

    monkeypatch.setattr(select, "kqueue", observe_queue)
    process = api()
    path = tmp_path / "db"
    with process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=deadline()
    ) as owner:
        lease = process.HelperLease.start(
            request(path), operation="prepare", reservation=owner, deadline=deadline()
        )
        assert lease.initial_result.main_identity.ino == path.stat().st_ino
    assert lease.cleanup_state == "reaped"
    assert lease._child.returncode == 0
    assert len(queues) == 0


def test_reservation_exit_closes_its_child(tmp_path):
    process = api()
    with process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=deadline()
    ) as owner:
        lease = process.HelperLease.start(
            request(tmp_path / "db"),
            operation="prepare",
            reservation=owner,
            deadline=deadline(),
        )
    assert lease.cleanup_state == "reaped"


def test_source_pin_rechecks_only_original_identity(tmp_path):
    process = api()
    path = tmp_path / "db"
    path.touch(mode=0o600)
    codec = importlib.import_module("tldw_chatbook.DB.private_sqlite_protocol")
    with process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=deadline()
    ) as owner:
        lease = process.HelperLease.start(
            codec.PrepareRequest(str(path), False, False, True),
            operation="pin_source",
            reservation=owner,
            deadline=deadline(),
        )
        assert lease.request("recheck_source", deadline=deadline())["status"] == "ok"
        with pytest.raises(process.HelperProtocolError):
            lease.request("prepare", deadline=deadline())
        path.rename(tmp_path / "old")
        path.touch(mode=0o600)
        assert (
            lease.request("recheck_source", deadline=deadline())["status"]
            == "private_path_error"
        )


def test_private_failure_is_closed_and_has_no_success_result(tmp_path):
    process = api()
    path = tmp_path / "link"
    path.symlink_to(tmp_path / "absent")
    with process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=deadline()
    ) as owner:
        lease = process.HelperLease.start(
            request(path), operation="prepare", reservation=owner, deadline=deadline()
        )
        assert lease.initial_response["status"] == "private_path_error"
        assert str(path) not in str(lease.initial_response)
        with pytest.raises(process.HelperUnavailableError):
            _ = lease.initial_result


@pytest.fixture
def fault_child(monkeypatch):
    """Replace only process creation; actual IPC, deadlines and cleanup run."""
    real_popen = subprocess.Popen
    children = []

    def install(code):
        def launch(*args, **kwargs):
            child = real_popen([sys.executable, "-I", "-S", "-c", code], **kwargs)
            children.append(child)
            return child

        monkeypatch.setattr(api().subprocess, "Popen", launch)
        return children

    yield install
    for child in children:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=3)
        for stream in (child.stdin, child.stdout):
            if stream is not None:
                stream.close()


@pytest.mark.parametrize(
    "code,error",
    [
        ("import os; os._exit(7)", "HelperUnavailableError"),
        ("import os; os.write(1,b'\\x00'); os._exit(0)", "HelperProtocolError"),
        (
            "import os,struct; os.write(1,struct.pack('!I',65537)); os._exit(0)",
            "HelperProtocolError",
        ),
        (
            "import os,struct; os.write(1,struct.pack('!I',2)+b'{}'); os._exit(0)",
            "HelperProtocolError",
        ),
        (
            "import os,struct; os.write(1,struct.pack('!I',20)+b'{}'); os._exit(0)",
            "HelperProtocolError",
        ),
        ("import time; time.sleep(30)", "HelperTimeoutError"),
        ("import os,time; os.write(1,b'\\x00'); time.sleep(30)", "HelperTimeoutError"),
    ],
)
def test_real_fault_children_fail_closed_and_reap(tmp_path, fault_child, code, error):
    process = api()
    children = fault_child(code)
    admission = process.HelperAdmission()
    started = time.monotonic()
    with admission.reserve(transient=1, retained=0, deadline=deadline()) as owner:
        with pytest.raises(getattr(process, error)) as caught:
            process.HelperLease.start(
                request(tmp_path / "secret"),
                operation="prepare",
                reservation=owner,
                deadline=deadline(0.15),
            )
        assert str(tmp_path) not in str(caught.value)
    assert time.monotonic() - started < 3.8
    assert len(children) == 1 and children[0].poll() is not None
    with admission.reserve(transient=4, retained=4, deadline=deadline()):
        pass


def test_oversized_request_refuses_before_launch(tmp_path, fault_child):
    children = fault_child("raise SystemExit(99)")
    process = api()
    with process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=deadline()
    ) as owner:
        with pytest.raises(process.HelperProtocolError):
            process.HelperLease.start(
                request("x" * 65536),
                operation="prepare",
                reservation=owner,
                deadline=deadline(),
            )
    assert not children


def test_terminal_owner_keeps_one_retained_charge_after_context_exit():
    process = api()
    admission = process.HelperAdmission()
    with admission.reserve(transient=1, retained=1, deadline=deadline()) as owner:
        owner.retain_terminal_owner()
        owner.retain_terminal_owner()  # Same owner, never an additional permit.
    with admission.reserve(transient=4, retained=3, deadline=deadline()):
        with pytest.raises(process.HelperTimeoutError):
            admission.reserve(transient=0, retained=1, deadline=deadline(0))
    with pytest.raises(process.HelperUnavailableError):
        owner.retain_terminal_owner()


def test_terminal_owner_cannot_mint_retained_capacity():
    process = api()
    with process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=deadline()
    ) as owner:
        with pytest.raises(process.HelperUnavailableError):
            owner.retain_terminal_owner()


def leaf_bootstrap():
    package = Path(__file__).resolve().parents[2] / "tldw_chatbook"
    return f"""
import os, sys, time
from types import ModuleType
from pathlib import Path
package = Path({str(package)!r})
for name, directory in (("tldw_chatbook",package),("tldw_chatbook.DB",package/"DB"),("tldw_chatbook.Utils",package/"Utils")):
    namespace = ModuleType(name)
    namespace.__path__ = [str(directory)]
    sys.modules[name] = namespace
"""


def test_actual_child_output_backpressure_has_finite_deadline():
    # A blocking write after select would strand this child until killed.
    code = (
        leaf_bootstrap()
        + """
from tldw_chatbook.DB.private_sqlite_helper import _PrivatePipe
pipe = _PrivatePipe(os.getppid())
pipe.deadline = time.monotonic() + 0.2
try:
    pipe.write(b'x' * (4 * 1024 * 1024))
except TimeoutError:
    raise SystemExit(0)
raise SystemExit(9)
"""
    )
    child = subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert child.wait(timeout=2) == 0
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=3)
        child.stdin.close()
        child.stdout.close()


def test_shared_operation_budget_covers_admission_and_launch(
    tmp_path, monkeypatch, fault_child
):
    process = api()
    children = fault_child("import time; time.sleep(30)")
    clock = [100.0]
    monkeypatch.setattr(process.time, "monotonic", lambda: clock[0])
    operation = process.OperationDeadline(101.0)
    with process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=operation
    ) as owner:
        clock[0] = 101.1
        with pytest.raises(process.HelperTimeoutError):
            process.HelperLease.start(
                request(tmp_path / "late"),
                operation="prepare",
                reservation=owner,
                deadline=process.OperationDeadline(200.0),
            )
    assert not children and not (tmp_path / "late").exists()


@pytest.mark.parametrize("expires_at", [130.0, None])
def test_late_sequential_preparation_uses_operation_not_admission_phase_budget(
    tmp_path, monkeypatch, expires_at
):
    process = api()
    real_clock = time.monotonic
    clock = [100.0]
    with monkeypatch.context() as patch:
        patch.setattr(process.time, "monotonic", lambda: clock[0])
        budget = process.OperationDeadline(expires_at)
        owner = process.HelperAdmission().reserve(
            transient=1, retained=0, deadline=budget
        )
        clock[0] = 110.0
        # Map the clock to real time for subprocess waits, retaining elapsed10s.
        shift = 110.0 - real_clock()
        patch.setattr(process.time, "monotonic", lambda: real_clock() + shift)
        with owner:
            lease = process.HelperLease.start(
                request(tmp_path / "late"),
                operation="prepare",
                reservation=owner,
                deadline=budget,
            )
            assert lease.initial_response["status"] == "ok"


def test_partial_events_do_not_reset_five_second_cap(
    tmp_path, fault_child, monkeypatch
):
    process = api()
    fault_child("import os,time; os.write(1,b'\\x00'); time.sleep(30)")
    real_clock = time.monotonic
    selector_type = getattr(
        process, "_PIPE_SELECTOR", process.selectors.DefaultSelector
    )
    real_select = selector_type.select
    waits = []
    offset = [0.0]
    monkeypatch.setattr(process.time, "monotonic", lambda: real_clock() + offset[0])

    def partial_select(selector, timeout=None):
        waits.append(timeout)
        result = real_select(selector, min(timeout, 0.25))
        offset[0] += 3.0
        return result

    monkeypatch.setattr(selector_type, "select", partial_select)
    with process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=deadline(30)
    ) as owner:
        with pytest.raises(process.HelperTimeoutError):
            process.HelperLease.start(
                request(tmp_path / "db"),
                operation="prepare",
                reservation=owner,
                deadline=deadline(30),
            )
    assert waits[0] <= 5 and waits[1] < 2.1


@pytest.mark.parametrize(
    "code",
    [
        "import time; time.sleep(30)",
        "import os,time; os.write(1,b'\\x00'); time.sleep(30)",
    ],
)
def test_stalled_large_input_is_deadline_bounded(tmp_path, fault_child, code):
    process = api()
    children = fault_child(code)
    with process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=deadline()
    ) as owner:
        with pytest.raises(process.HelperTimeoutError):
            process.HelperLease.start(
                request("x" * 64000),
                operation="prepare",
                reservation=owner,
                deadline=deadline(0.1),
            )
    assert children[0].poll() is not None


def test_failed_reaping_stays_owned_and_charged_until_retry(tmp_path, monkeypatch):
    process = api()
    admission = process.HelperAdmission()
    owner = admission.reserve(transient=1, retained=0, deadline=deadline())
    lease = process.HelperLease.start(
        request(tmp_path / "db"),
        operation="prepare",
        reservation=owner,
        deadline=deadline(),
    )
    # OS wait failure cannot be induced portably. Keep the actual captured child;
    # refuse its OS operations only, then restore them for deterministic cleanup.
    with monkeypatch.context() as patch:
        patch.setattr(lease._child, "poll", lambda: None)
        patch.setattr(
            lease._child,
            "wait",
            lambda **kwargs: (_ for _ in ()).throw(
                subprocess.TimeoutExpired("owned", 0)
            ),
        )
        patch.setattr(lease._child, "terminate", lambda: None)
        patch.setattr(lease._child, "kill", lambda: None)
        with pytest.raises(process.HelperCleanupError):
            owner.__exit__(None, None, None)
        assert lease.cleanup_state == "still_owned"
        with admission.reserve(transient=3, retained=4, deadline=deadline()):
            with pytest.raises(process.HelperTimeoutError):
                admission.reserve(transient=1, retained=0, deadline=deadline(0))
    lease.close()
    assert lease.cleanup_state == "reaped"
    with admission.reserve(transient=4, retained=4, deadline=deadline()):
        pass


@pytest.mark.parametrize(
    "control", [KeyboardInterrupt, SystemExit, asyncio.CancelledError]
)
def test_cleanup_failure_does_not_mask_control_flow(tmp_path, monkeypatch, control):
    process = api()
    owner = process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=deadline()
    )
    lease = process.HelperLease.start(
        request(tmp_path / "db"),
        operation="prepare",
        reservation=owner,
        deadline=deadline(),
    )
    original = control()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                lease,
                "close",
                lambda: (_ for _ in ()).throw(process.HelperCleanupError()),
            )
            with pytest.raises(control) as caught, owner:
                raise original
            assert caught.value is original
            assert original.__notes__ == ["private_sqlite_helper_cleanup_failed"]
    finally:
        lease.close()


def test_fork_refuses_inherited_owners_and_pipes_without_harming_parent(tmp_path):
    process = api()
    admission = process.HelperAdmission()
    with admission.reserve(transient=1, retained=0, deadline=deadline()) as owner:
        path = tmp_path / "db"
        path.touch(mode=0o600)
        codec = importlib.import_module("tldw_chatbook.DB.private_sqlite_protocol")
        lease = process.HelperLease.start(
            codec.PrepareRequest(str(path), False, False, True),
            operation="pin_source",
            reservation=owner,
            deadline=deadline(),
        )
        pid = os.fork()
        if pid == 0:
            signal.alarm(60)  # never outlive a killed parent (TASK-41030)
            try:
                for action in (
                    lambda: admission.reserve(
                        transient=1, retained=0, deadline=deadline()
                    ),
                    lambda: owner.__enter__(),
                    lambda: lease.request("recheck_source", deadline=deadline()),
                    lease.close,
                ):
                    try:
                        action()
                    except process.HelperUnavailableError:
                        continue
                    os._exit(8)
                os._exit(0)
            except BaseException:  # noqa: BLE001 - fork child must not run pytest finalizers
                os._exit(9)
        assert os.waitpid(pid, 0)[1] == 0
        assert lease.request("recheck_source", deadline=deadline())["status"] == "ok"


def test_normal_and_early_failure_cycles_do_not_grow_children_or_fds(tmp_path):
    process = api()
    admission = process.HelperAdmission()
    fd_root = "/dev/fd" if sys.platform == "darwin" else "/proc/self/fd"
    before = len(os.listdir(fd_root))
    children = []
    for index in range(20):
        path = tmp_path / str(index)
        if index % 2:
            path.symlink_to(tmp_path / "absent")
        with admission.reserve(transient=1, retained=0, deadline=deadline()) as owner:
            lease = process.HelperLease.start(
                request(path),
                operation="prepare",
                reservation=owner,
                deadline=deadline(),
            )
            children.append(lease._child)
        assert lease.cleanup_state == "reaped"
    assert all(child.poll() is not None for child in children)
    assert len(os.listdir(fd_root)) == before


@pytest.mark.parametrize("inherit_write_end", [False, True])
def test_parent_exit_ends_actual_helper_even_with_inherited_pipe(
    tmp_path, inherit_write_end
):
    witness = """
import os,select,sys
ready,_,_=select.select([int(sys.argv[1])],[],[],2.5)
if ready and os.read(int(sys.argv[1]),1)==b'':
    print('helper_eof',flush=True)
else:
    print('helper_still_alive',flush=True)
"""
    code = (
        leaf_bootstrap()
        + f"""
import subprocess
from tldw_chatbook.DB.private_sqlite_process import HelperAdmission, HelperLease, OperationDeadline
from tldw_chatbook.DB.private_sqlite_protocol import PrepareRequest
owner = HelperAdmission().reserve(transient=1,retained=0,deadline=OperationDeadline(None))
lease = HelperLease.start(PrepareRequest({str(tmp_path / "db")!r},True,True,False),operation='prepare',reservation=owner,deadline=OperationDeadline(None))
read_fd = lease._child.stdout.fileno()
write_fd = lease._child.stdin.fileno()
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
        stdout, stderr = child.communicate(timeout=4)
        assert child.returncode == 0 and not stderr
        assert stdout.splitlines() == [b"parent_ready", b"helper_eof"]
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=3)


def test_force_cleanup_signals_only_captured_child(tmp_path, fault_child):
    sibling = subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        children = fault_child(
            "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(30)"
        )
        process = api()
        with process.HelperAdmission().reserve(
            transient=1, retained=0, deadline=deadline()
        ) as owner:
            with pytest.raises(process.HelperTimeoutError):
                process.HelperLease.start(
                    request(tmp_path / "db"),
                    operation="prepare",
                    reservation=owner,
                    deadline=deadline(0.15),
                )
        assert children[0].returncode == -signal.SIGKILL
        assert sibling.poll() is None
    finally:
        sibling.kill()
        sibling.wait(timeout=3)


def test_retained_handoff_releases_transient_capacity_but_keeps_live_child(
    tmp_path, monkeypatch
):
    process = api()
    # Task4 adds the fixed TTS initializer. Exercise its resource classification
    # with an actual pinned helper, without adding a test operation to production.
    monkeypatch.setitem(process._LEASE_KINDS, "pin_source", "retained")
    admission = process.HelperAdmission()
    path = tmp_path / "db"
    path.touch(mode=0o600)
    codec = importlib.import_module("tldw_chatbook.DB.private_sqlite_protocol")
    with admission.reserve(transient=1, retained=1, deadline=deadline()) as owner:
        lease = process.HelperLease.start(
            codec.PrepareRequest(str(path), False, False, True),
            operation="pin_source",
            reservation=owner,
            deadline=deadline(),
        )
        owner.handoff_retained(lease)
    try:
        with admission.reserve(transient=4, retained=3, deadline=deadline()):
            assert (
                lease.request("recheck_source", deadline=deadline())["status"] == "ok"
            )
            with pytest.raises(process.HelperTimeoutError):
                admission.reserve(transient=0, retained=1, deadline=deadline(0))
    finally:
        lease.close()
    with admission.reserve(transient=4, retained=4, deadline=deadline()):
        pass


def test_transient_helper_cannot_be_handed_off(tmp_path):
    process = api()
    with process.HelperAdmission().reserve(
        transient=1, retained=1, deadline=deadline()
    ) as owner:
        lease = process.HelperLease.start(
            request(tmp_path / "db"),
            operation="prepare",
            reservation=owner,
            deadline=deadline(),
        )
        with pytest.raises(process.HelperUnavailableError):
            owner.handoff_retained(lease)


@pytest.mark.parametrize("operation", [None, [], "tts_exact_current", "recheck_source"])
def test_invalid_launch_operation_is_source_free(tmp_path, operation):
    process = api()
    with process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=deadline()
    ) as owner:
        with pytest.raises(process.HelperProtocolError):
            process.HelperLease.start(
                request(tmp_path / "db"),
                operation=operation,
                reservation=owner,
                deadline=deadline(),
            )


@pytest.mark.parametrize("expires_at", [float("nan"), float("inf"), "secret"])
def test_invalid_deadline_refuses_source_free(expires_at):
    with pytest.raises(api().HelperUnavailableError):
        api().OperationDeadline(expires_at)


@pytest.mark.parametrize("terminal", [False, True])
def test_retained_handoff_exception_and_terminal_reap_keep_correct_charge(
    tmp_path, monkeypatch, terminal
):
    process = api()
    monkeypatch.setitem(process._LEASE_KINDS, "pin_source", "retained")
    admission = process.HelperAdmission()
    path = tmp_path / "db"
    path.touch(mode=0o600)
    codec = importlib.import_module("tldw_chatbook.DB.private_sqlite_protocol")
    owner = admission.reserve(transient=1, retained=1, deadline=deadline())
    lease = process.HelperLease.start(
        codec.PrepareRequest(str(path), False, False, True),
        operation="pin_source",
        reservation=owner,
        deadline=deadline(),
    )
    owner.handoff_retained(lease)
    if terminal:
        owner.__exit__(None, None, None)
        lease._child.kill()
        # Retain the exact owner before independently reaping lost live proof.
        lease.retain_terminal_owner()
        lease.close()
        assert lease.cleanup_state == "terminal_retained"
        with admission.reserve(transient=4, retained=3, deadline=deadline()):
            with pytest.raises(process.HelperTimeoutError):
                admission.reserve(transient=0, retained=1, deadline=deadline(0))
    else:
        original = KeyboardInterrupt()
        owner.__exit__(KeyboardInterrupt, original, None)
        assert lease.cleanup_state == "reaped"
        with admission.reserve(transient=4, retained=4, deadline=deadline()):
            pass


@pytest.mark.asyncio
async def test_cancelled_async_waiter_does_not_abandon_shielded_owner(tmp_path):
    process = api()
    ready = Event()
    release = Event()
    pids = []

    def worker():
        with process.HelperAdmission().reserve(
            transient=1, retained=0, deadline=deadline()
        ) as owner:
            lease = process.HelperLease.start(
                request(tmp_path / "db"),
                operation="prepare",
                reservation=owner,
                deadline=deadline(),
            )
            pids.append(lease._child.pid)
            ready.set()
            assert release.wait(3)
        return lease.cleanup_state

    owned = asyncio.create_task(asyncio.to_thread(worker))

    async def wait_for_owner():
        return await asyncio.shield(owned)

    waiter = asyncio.create_task(wait_for_owner())
    try:
        assert await asyncio.to_thread(ready.wait, 3)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert not owned.done()
        os.kill(pids[0], 0)
    finally:
        release.set()
    assert await asyncio.wait_for(owned, 3) == "reaped"


def test_unsolicited_extra_reply_is_rejected(tmp_path, fault_child):
    # Closed metadata is still invalid when two replies answer one request.
    codec = importlib.import_module("tldw_chatbook.DB.private_sqlite_protocol")
    path = tmp_path / "db"
    path.touch(mode=0o600)
    identity = codec.FileIdentity.from_stat(path.stat()).to_payload()
    frame = codec.encode_frame(
        {
            "version": 1,
            "operation": "prepare",
            "status": "ok",
            "result": {
                "main_identity": identity,
                "artifacts": ["already_private", "absent", "absent", "absent"],
            },
        }
    )
    fault_child(f"import os,time; os.write(1,{frame!r}*2); time.sleep(30)")
    process = api()
    with process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=deadline()
    ) as owner:
        with pytest.raises(process.HelperProtocolError):
            process.HelperLease.start(
                request(path),
                operation="prepare",
                reservation=owner,
                deadline=deadline(),
            )


def test_transient_recheck_cannot_extend_enclosing_operation_budget(
    tmp_path, monkeypatch
):
    process = api()
    codec = importlib.import_module("tldw_chatbook.DB.private_sqlite_protocol")
    path = tmp_path / "db"
    path.touch(mode=0o600)
    operation = deadline()
    with process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=operation
    ) as owner:
        lease = process.HelperLease.start(
            codec.PrepareRequest(str(path), False, False, True),
            operation="pin_source",
            reservation=owner,
            deadline=operation,
        )
        with monkeypatch.context() as patch:
            patch.setattr(process.time, "monotonic", lambda: operation.expires_at + 1)
            with pytest.raises(process.HelperTimeoutError):
                lease.request(
                    "recheck_source", deadline=process.OperationDeadline(None)
                )


@pytest.mark.parametrize(
    "primary_type", [KeyboardInterrupt, SystemExit, asyncio.CancelledError]
)
def test_owner_cleanup_interruption_preserves_primary_and_settles_other_children(
    tmp_path, monkeypatch, primary_type
):
    process = api()
    admission = process.HelperAdmission()
    owner = admission.reserve(transient=3, retained=0, deadline=deadline())
    leases = [
        process.HelperLease.start(
            request(tmp_path / str(index)),
            operation="prepare",
            reservation=owner,
            deadline=deadline(),
        )
        for index in range(2)
    ]
    primary = primary_type()
    first_exchange = leases[0]._exchange

    def interrupted_close(frame, operation, budget):
        if operation == "close":
            raise KeyboardInterrupt()
        return first_exchange(frame, operation, budget)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(leases[0], "_exchange", interrupted_close)
            with pytest.raises(BaseException) as caught:
                with owner:
                    raise primary
            assert caught.value is primary
        assert all(lease._child.poll() is not None for lease in leases)
        assert all(lease.cleanup_state == "reaped" for lease in leases)
        assert primary.__notes__ == ["private_sqlite_helper_cleanup_failed"]
        with admission.reserve(transient=4, retained=4, deadline=deadline()):
            pass
    finally:
        owner.__exit__(None, None, None)


@pytest.mark.parametrize(
    "primary_type", [KeyboardInterrupt, SystemExit, asyncio.CancelledError]
)
def test_start_failure_cleanup_interruption_keeps_original_control_flow(
    tmp_path, monkeypatch, primary_type
):
    process = api()
    admission = process.HelperAdmission()
    children = []
    real_popen = subprocess.Popen
    primary = primary_type()

    def launch(*args, **kwargs):
        child = real_popen(*args, **kwargs)
        children.append(child)
        real_wait = child.wait
        interrupted = False

        def wait(*args, **kwargs):
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                raise KeyboardInterrupt()
            return real_wait(*args, **kwargs)

        monkeypatch.setattr(child, "wait", wait)
        return child

    def initial_failure(self, frame, operation, budget):
        raise primary

    with monkeypatch.context() as patch:
        patch.setattr(process.subprocess, "Popen", launch)
        patch.setattr(process.HelperLease, "_exchange", initial_failure)
        with admission.reserve(transient=1, retained=0, deadline=deadline()) as owner:
            with pytest.raises(BaseException) as caught:
                process.HelperLease.start(
                    request(tmp_path / "db"),
                    operation="prepare",
                    reservation=owner,
                    deadline=deadline(),
                )
            assert caught.value is primary
    assert primary.__notes__ == ["private_sqlite_helper_cleanup_failed"]
    assert len(children) == 1 and children[0].poll() is not None
    assert children[0].stdin.closed and children[0].stdout.closed
    with admission.reserve(transient=4, retained=4, deadline=deadline()):
        pass


def test_delayed_fixed_entry_refuses_original_parent_death_before_prepare(tmp_path):
    codec = importlib.import_module("tldw_chatbook.DB.private_sqlite_protocol")
    target = tmp_path / "must-not-be-prepared"
    gate_read, gate_write = os.pipe()
    gate_program = f"""
import os,sys
os.read({gate_read},1)
os.close({gate_read})
os.execv(sys.executable,[sys.executable,'-I','-S',sys.argv[1]])
"""
    launcher_program = (
        leaf_bootstrap()
        + f"""
import subprocess
from tldw_chatbook.DB.private_sqlite_process import HelperAdmission,HelperLease,OperationDeadline
from tldw_chatbook.DB.private_sqlite_protocol import PrepareRequest
real_popen = subprocess.Popen
def delayed_launch(args, **kwargs):
    # pass_fds needs close_fds=True; the macOS launcher passes False (TASK-33620.15.55).
    kwargs.update(stdin=0,stdout=1,pass_fds=({gate_read},),close_fds=True)
    real_popen([sys.executable,'-I','-S','-c',{gate_program!r},args[-1]],**kwargs)
    os._exit(0)
subprocess.Popen = delayed_launch
owner = HelperAdmission().reserve(transient=1,retained=0,deadline=OperationDeadline(None))
HelperLease.start(PrepareRequest({str(target)!r},True,True,False),operation='prepare',reservation=owner,deadline=OperationDeadline(None))
"""
    )
    launcher = subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", launcher_program],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(gate_read,),
        bufsize=0,
    )
    os.close(gate_read)
    try:
        # Actual production launch captured its metadata, but actual fixed entry
        # cannot initialize until the original parent has been reaped here.
        assert launcher.wait(timeout=3) == 0
        assert launcher.stderr.read() == b""
        os.write(gate_write, b"go")
        frame = codec.encode_frame(
            {
                "version": 1,
                "operation": "prepare",
                "path": str(target),
                "writable": True,
                "create_if_missing": True,
                "preserve_source_mode": False,
            }
        )
        try:
            launcher.stdin.write(frame)
        except BrokenPipeError:
            pass
        # Keep the inherited request writer open; EOF is not the death signal.
        assert select.select([launcher.stdout], [], [], 2)[0]
        assert os.read(launcher.stdout.fileno(), 65540) == b""
        assert not target.exists()
    finally:
        os.close(gate_write)
        for stream in (launcher.stdin, launcher.stdout, launcher.stderr):
            stream.close()
        if launcher.poll() is None:
            launcher.kill()
        launcher.wait(timeout=3)


def test_launcher_overwrites_ambient_parent_metadata(tmp_path, monkeypatch):
    process = api()
    monkeypatch.setenv("_TLDW_PRIVATE_SQLITE_PARENT_PID", "untrusted-ambient-value")
    with process.HelperAdmission().reserve(
        transient=1, retained=0, deadline=deadline()
    ) as owner:
        lease = process.HelperLease.start(
            request(tmp_path / "db"),
            operation="prepare",
            reservation=owner,
            deadline=deadline(),
        )
        assert lease.initial_response["status"] == "ok"
    assert os.environ["_TLDW_PRIVATE_SQLITE_PARENT_PID"] == "untrusted-ambient-value"


@pytest.mark.parametrize("body_failed", [False, True])
def test_new_cleanup_control_flow_settles_pending_retained_handoff(
    tmp_path, monkeypatch, body_failed
):
    process = api()
    codec = importlib.import_module("tldw_chatbook.DB.private_sqlite_protocol")
    monkeypatch.setitem(process._LEASE_KINDS, "pin_source", "retained")
    admission = process.HelperAdmission()
    owner = admission.reserve(transient=2, retained=1, deadline=deadline())
    path = tmp_path / "source"
    path.touch(mode=0o600)
    retained = process.HelperLease.start(
        codec.PrepareRequest(str(path), False, False, True),
        operation="pin_source",
        reservation=owner,
        deadline=deadline(),
    )
    owner.handoff_retained(retained)
    transient = process.HelperLease.start(
        request(tmp_path / "target"),
        operation="prepare",
        reservation=owner,
        deadline=deadline(),
    )
    cancellation = asyncio.CancelledError()

    def interrupted_close(frame, operation, budget):
        raise cancellation

    try:
        with monkeypatch.context() as patch:
            patch.setattr(transient, "_exchange", interrupted_close)
            with pytest.raises(BaseException) as caught:
                with owner:
                    if body_failed:
                        raise ValueError("source-sensitive-body-failure")
            assert caught.value is cancellation
        assert retained._child.poll() is not None
        assert transient._child.poll() is not None
        with admission.reserve(transient=4, retained=4, deadline=deadline()):
            pass
    finally:
        retained.close()
        transient.close()
        owner.__exit__(None, None, None)


def test_new_start_cleanup_control_flow_supersedes_ordinary_launch_failure(
    tmp_path, monkeypatch
):
    process = api()
    admission = process.HelperAdmission()
    children = []
    real_popen = subprocess.Popen
    cancellation = asyncio.CancelledError()

    def launch(*args, **kwargs):
        child = real_popen(*args, **kwargs)
        children.append(child)
        real_wait = child.wait
        interrupted = False

        def wait(*args, **kwargs):
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                raise cancellation
            return real_wait(*args, **kwargs)

        monkeypatch.setattr(child, "wait", wait)
        return child

    def initial_failure(self, frame, operation, budget):
        raise process.HelperProtocolError()

    with monkeypatch.context() as patch:
        patch.setattr(process.subprocess, "Popen", launch)
        patch.setattr(process.HelperLease, "_exchange", initial_failure)
        with admission.reserve(transient=1, retained=0, deadline=deadline()) as owner:
            with pytest.raises(BaseException) as caught:
                process.HelperLease.start(
                    request(tmp_path / "db"),
                    operation="prepare",
                    reservation=owner,
                    deadline=deadline(),
                )
            assert caught.value is cancellation
    assert children[0].poll() is not None
    assert cancellation.__notes__ == ["private_sqlite_operation_failed"]
    with admission.reserve(transient=4, retained=4, deadline=deadline()):
        pass


@pytest.mark.parametrize("completed", [False, True], ids=["pending", "completed"])
def test_retained_recheck_lifts_initial_deadline_only_after_handoff_completes(
    tmp_path, monkeypatch, completed
):
    process = api()
    codec = importlib.import_module("tldw_chatbook.DB.private_sqlite_protocol")
    monkeypatch.setitem(process._LEASE_KINDS, "pin_source", "retained")
    admission = process.HelperAdmission()
    operation = deadline()
    owner = admission.reserve(transient=1, retained=1, deadline=operation)
    path = tmp_path / "source"
    path.touch(mode=0o600)
    lease = process.HelperLease.start(
        codec.PrepareRequest(str(path), False, False, True),
        operation="pin_source",
        reservation=owner,
        deadline=operation,
    )
    try:
        owner.handoff_retained(lease)
        if completed:
            owner.__exit__(None, None, None)
        real_clock = time.monotonic
        offset = operation.expires_at + 1 - real_clock()
        with monkeypatch.context() as patch:
            patch.setattr(process.time, "monotonic", lambda: real_clock() + offset)
            if completed:
                assert (
                    lease.request(
                        "recheck_source", deadline=process.OperationDeadline(None)
                    )["status"]
                    == "ok"
                )
            else:
                with pytest.raises(process.HelperTimeoutError):
                    lease.request(
                        "recheck_source", deadline=process.OperationDeadline(None)
                    )
    finally:
        lease.close()
        owner.__exit__(None, None, None)
    assert lease.cleanup_state == "reaped"
    with admission.reserve(transient=4, retained=4, deadline=deadline()):
        pass


@pytest.mark.parametrize("seconds,success", [(8.0, True), (0.25, False)])
def test_actual_tts_initializer_uses_thirty_second_phase_but_earlier_budget_wins(
    tmp_path, monkeypatch, seconds, success
):
    import json

    from tldw_chatbook.TTS.profile_schema import open_profile_store

    process = api()
    codec = importlib.import_module("tldw_chatbook.DB.private_sqlite_protocol")
    path = tmp_path / "profiles.sqlite3"
    open_profile_store(path).close()
    report = tmp_path / "imports.json"
    real_popen = subprocess.Popen
    children = []

    def launch(args, **kwargs):
        # A test-only profile hook delays the actual fixed initializer and
        # records its real import graph. No delay/control hook enters production.
        script = f"""
import atexit,json,runpy,sys,time
def record():
    with open({str(report)!r},'w') as output:
        json.dump(sorted(sys.modules), output)
atexit.register(record)
def trace(frame,event,arg):
    if event == 'call' and frame.f_code.co_name == 'initialize' and frame.f_globals.get('__name__') == 'tldw_chatbook.TTS.profile_sqlite_proof':
        sys.setprofile(None)
        time.sleep(5.3)
sys.setprofile(trace)
sys.argv = [{args[-1]!r}]
runpy.run_path(sys.argv[0],run_name='__main__')
"""
        child = real_popen([args[0], "-I", "-S", "-c", script], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(process.subprocess, "Popen", launch)
    admission = process.HelperAdmission()
    budget = deadline(seconds)
    started = time.monotonic()
    with admission.reserve(transient=1, retained=1, deadline=budget) as owner:
        if success:
            lease = process.HelperLease.start(
                codec.PrepareRequest(str(path), False, False, False),
                operation="tts_exact_current",
                reservation=owner,
                deadline=budget,
            )
            assert lease.initial_response["status"] == "ok"
            assert time.monotonic() - started >= 5.3
            owner.handoff_retained(lease)
        else:
            with pytest.raises(process.HelperTimeoutError):
                process.HelperLease.start(
                    codec.PrepareRequest(str(path), False, False, False),
                    operation="tts_exact_current",
                    reservation=owner,
                    deadline=budget,
                )
            assert time.monotonic() - started < 3.5
    if success:
        assert lease.request("tts_recheck", deadline=deadline())["status"] == "ok"
        lease.close()
        imports = set(json.loads(report.read_text()))
        assert "tldw_chatbook.TTS.profile_validation" in imports
        assert "tldw_chatbook.DB.sql_identifier_core" in imports
        assert not imports.intersection(
            {
                "loguru",
                "tldw_chatbook.config",
                "tldw_chatbook.TTS.profile_schema",
                "tldw_chatbook.TTS.profile_repository",
                "tldw_chatbook.DB.private_sqlite",
                "tldw_chatbook.DB.private_sqlite_process",
            }
        )
        allowed_tts = {
            "tldw_chatbook.TTS",
            "tldw_chatbook.TTS.migrations",
            "tldw_chatbook.TTS.migrations.v0_to_v1",
            "tldw_chatbook.TTS.migrations.v2_to_v3",
            "tldw_chatbook.TTS.migrations.v3_to_v4",
            "tldw_chatbook.TTS.profile_validation",
            "tldw_chatbook.TTS.profile_sqlite_proof",
            "tldw_chatbook.TTS.profile_types",
            "tldw_chatbook.TTS.profile_errors",
            "tldw_chatbook.TTS.profile_reference_types",
            "tldw_chatbook.TTS.profile_migration_journal",
        }
        assert {
            name for name in imports if name.startswith("tldw_chatbook.TTS")
        } == allowed_tts
    assert children and all(child.poll() is not None for child in children)
    with admission.reserve(transient=4, retained=4, deadline=deadline()):
        pass
