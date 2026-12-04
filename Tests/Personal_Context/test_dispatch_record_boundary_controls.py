"""Real empty selection and expiry after identity-worker settlement."""

from __future__ import annotations

import asyncio
import threading
from datetime import datetime

import pytest

from Tests.Agents.test_personal_context_dispatch_records import expiring_snapshot
from Tests.Agents.test_personal_context_purge_dispatch import agent, config, reply, run
from Tests.Agents.test_personal_context_purge_dispatch import canonical as _canonical
from Tests.Agents.test_personal_context_purge_dispatch import (
    installation as _installation,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    private_settings as _private_settings,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    record_factory as _record_factory,
)
from Tests.fixtures.agent_dispatch_resources import owned_agent_databases  # noqa: F401
from tldw_chatbook.Agents.agent_models import RUN_DONE
from tldw_chatbook.Personal_Context import repository as repository_module
from tldw_chatbook.Personal_Context.context_service import (
    ProfileContextRequest,
    ProfileContextService,
)
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError

canonical = _canonical
installation = _installation
private_settings = _private_settings
record_factory = _record_factory
pytestmark = pytest.mark.bootstrap_profile


def test_real_zero_budget_snapshot_with_empty_authority_permits_agent_send(
    tmp_path, canonical
):
    repository, service, _registry, _protector, _record = canonical
    service.set_runtime_enabled(True)
    captured = ProfileContextService(service).build_snapshot(
        ProfileContextRequest(current_user_text="question", available_input_tokens=0)
    )
    assert captured.serialized_block == ""
    assert captured.dispatch_reference.records == ()
    calls = []
    outcome = run(
        agent(tmp_path, lambda **_kwargs: calls.append(True) or reply(), repository),
        config(captured),
    )
    assert calls == [True], outcome
    assert outcome.status == RUN_DONE


@pytest.mark.asyncio
async def test_expiry_during_delayed_continuation_after_worker_settles_refuses_body(
    canonical, monkeypatch
):
    repository = canonical[0]
    captured, now, expires = expiring_snapshot(canonical)
    tick = {"now": now}
    release = threading.Event()
    verified, resumed, calls, verification_futures = [], [], [], set()
    saved_identity = repository._assert_dispatch_identity
    loop = asyncio.get_running_loop()
    saved_executor = loop.run_in_executor
    saved_shield = asyncio.shield

    class DispatchTime(datetime):
        @classmethod
        def now(cls, tz=None):
            value = tick["now"]
            return value if tz is None else value.astimezone(tz)

    def identity_before_expiry(reference):
        saved_identity(reference)
        assert tick["now"] < expires
        verified.append(True)
        release.wait()

    def executor(executor, function, *args):
        future = saved_executor(executor, function, *args)
        if args and args[0] is identity_before_expiry:
            verification_futures.add(future)
        return future

    async def delayed_shield(future):
        if future not in verification_futures:
            return await saved_shield(future)
        release.set()
        result = await saved_shield(future)
        assert future.done() and verified == [True]
        assert tick["now"] < expires
        # The real worker has returned before the event-loop continuation expires.
        tick["now"] = expires
        await asyncio.sleep(0)
        resumed.append(True)
        return result

    monkeypatch.setattr(repository_module, "datetime", DispatchTime)
    monkeypatch.setattr(repository, "_assert_dispatch_identity", identity_before_expiry)
    monkeypatch.setattr(loop, "run_in_executor", executor)
    monkeypatch.setattr(asyncio, "shield", delayed_shield)
    try:
        with pytest.raises(
            ProfileLockedError, match="canonical_dispatch_record_expired"
        ):
            async with repository.dispatch(captured.dispatch_reference):
                calls.append(True)
    finally:
        release.set()
    assert verified == [True]
    assert resumed == [True]
    assert calls == []
