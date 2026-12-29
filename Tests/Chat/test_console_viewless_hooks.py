"""Viewless hook defaults for the app-owned Console runtime (task-15860, Task 4).

The runtime now outlives the screen, so "no view attached" is a real,
supported state rather than a transient. Every slot in
``CONSOLE_VIEW_HOOK_SLOTS`` therefore needs a value that is *semantically
correct for a runtime with no UI* -- not merely a value that does not
crash. Task 0's P3 measured the failure mode this closes: with the slots
still bound to a DEAD ``ChatScreen`` nothing raised, and a silent wrong
answer is worse than a raise.

The two safety-critical ones, each pinned here by its OBSERVABLE
CONSEQUENCE (never by asserting on the callable):

* ``wake_conversation_in_view`` -- viewless means **not in view**, so a
  wake delivered with no Console attached KEEPS the ``FLEET_UNSEEN`` ◈
  mark (task-15971's whole point: the user must learn a wake happened
  off-view). The lifetime landing deliberately left this at ``None``,
  whose read site (``_conversation_in_view``) treats "unwired" as
  IN-VIEW and clears the mark. That is the red below.
* ``wake_user_priority_probe`` -- viewless means **no user claim**: there
  is no composer, so no user can be mid-thought and no wake may be
  deferred behind one.

The remaining slots are covered by consequence too: a full viewless turn
runs end to end, a terminal run state reaches nobody, skill and MCP
decision rounds armed with no view remain registered with their payloads,
and the next mount can claim them (plan Task 5 owns notification and the
active-time clock; what must hold HERE is that detach does not resolve or
LOSE a round).

Rig note: the viewless state is produced through the production
``ConsoleRuntime.detach_view`` seam. ``leave_console`` (the unmount path)
calls that same ``detach_view`` and then additionally sets
``_shutdown_requested``, which is what still refuses a real headless wake
today -- that gate is the *wake-fires-headless* slice and is deliberately
untouched here.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from Tests.Chat.test_console_fleet_wake import (
    _controller_rig,
    _drain,
    _quiet,
    _settle,
    _survivor,
    _terminal_subagent_run,
)
from Tests.Chat.test_console_runtime_lifetime import _View, _pending_call
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from Tests.Agents.test_hook_permissions import hook_file as _hook_file
import toml
from tldw_chatbook.Chat.conversation_local_marks_service import (
    ConversationLocalMarksService,
)
from Tests.Chat.console_controller_factory import bind_app, bind_runtime_app


pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.requires_cleanup]

hook_file = _hook_file


def _marked(app, conversation_id) -> bool:
    return app.conversation_local_marks_service.has_mark(
        conversation_id, ConversationLocalMarksService.FLEET_UNSEEN
    )


def _mounted_view(**overrides) -> _View:
    """A view whose hooks answer the way a MOUNTED Console's would.

    Every hook this file cares about is explicit, so a test can say which
    answer it is removing when it detaches.
    """
    hooks: dict = {
        "wake_conversation_in_view": lambda conversation_id, session_id: True,
        "wake_user_priority_probe": lambda session_id: False,
        "delivery_ui_hook": lambda session_id: None,
    }
    hooks.update(overrides)
    return _View(hooks)


def _runtime_for(rig) -> ConsoleRuntime:
    """An app-owned runtime holding the rig's already-built objects."""
    _chacha, app, _runs_db, store, _session, _gateway, _bridge, controller = rig
    runtime = ConsoleRuntime(app=app)
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    return runtime


async def _deliver_one(runs_db, app, session, gateway, controller):
    """Drive one survivor settle through to an accepted, stamped delivery.

    Same shape as ``test_console_fleet_wake_view_mark._deliver_one``: the
    production chain (``on_fleet_drained`` -> ``_attempt`` -> ``_deliver``),
    never a hand-called private.
    """
    _parent, run_id = _terminal_subagent_run(runs_db, session.id)
    app.conversation_local_marks_service.set_mark(
        session.id, ConversationLocalMarksService.FLEET_UNSEEN
    )
    wake = controller.fleet_wake
    wake.on_fleet_drained(_drain(session.id, _survivor(run_id, session_id=session.id)))
    assert await _settle(lambda: gateway.payloads), "the wake never delivered"
    assert await _settle(lambda: not wake.has_pending(session.id))
    assert runs_db.get_run(run_id).get("wake_delivered_at"), (
        "harness precondition: the delivery must commit (stamped ledger)"
    )


# ---------------------------------------------------------------------------
# Safety red 1 -- the ◈ mark survives a wake delivered with no view.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_wake_delivered_with_no_view_keeps_the_unseen_mark(tmp_path):
    """RED before Task 4: the viewless default cleared the mark.

    ``detach_view`` restored ``wake_conversation_in_view`` to ``None``, and
    ``_conversation_in_view`` reads an unwired probe as IN VIEW -- so a
    delivery nobody could possibly have watched committed as "seen" and
    the ◈ badge was cleared. The user was told nothing.

    Observable consequence, not the callable: the FLEET_UNSEEN mark must
    SURVIVE the delivery commit.
    """
    rig = _controller_rig(tmp_path)
    chacha, app, runs_db, _store, session, gateway, _bridge, controller = rig
    try:
        runtime = _runtime_for(rig)
        view = _mounted_view()
        generation = runtime.attach_view(view)
        assert runtime.detach_view(view, generation) is True, (
            "the rig never went viewless"
        )

        await _deliver_one(runs_db, app, session, gateway, controller)

        assert _marked(app, session.id), (
            "a wake delivered with NO Console attached cleared the ◈ mark: "
            "the user has no way to learn the supervisor turn ever ran"
        )
    finally:
        await runtime.dispose()
        rig[2].close()
        from Tests.conftest import _close_database_instance

        _close_database_instance(chacha)


@pytest.mark.asyncio
async def test_a_wake_delivered_to_the_attached_view_still_clears_the_mark(
    tmp_path,
):
    """The preserved side: an ATTACHED view that reports in-view still clears.

    Without this, "keep the mark" could be implemented by simply ignoring
    the probe, and the mark would go stale on every watched delivery.
    """
    rig = _controller_rig(tmp_path)
    chacha, app, runs_db, _store, session, gateway, _bridge, controller = rig
    try:
        runtime = _runtime_for(rig)
        runtime.attach_view(_mounted_view())

        await _deliver_one(runs_db, app, session, gateway, controller)

        assert not _marked(app, session.id), (
            "a wake the attached view reported as in-view must still clear"
        )
    finally:
        await runtime.dispose()
        rig[2].close()
        from Tests.conftest import _close_database_instance

        _close_database_instance(chacha)


# ---------------------------------------------------------------------------
# Safety red 2 -- no view means no user claim, so no deferral.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_wake_is_not_deferred_by_a_user_claim_once_the_view_is_gone(
    tmp_path,
):
    """Both directions of user-wins-ties across the view seam.

    While a view is attached and its probe claims the user is mid-thought,
    the wake defers (that is the shipped tie-break). The moment the view
    detaches there is no composer, so nobody can be mid-thought: the wake
    must fire on the next retry rather than defer forever behind a claim
    made by a screen that no longer exists.
    """
    rig = _controller_rig(tmp_path)
    chacha, app, runs_db, _store, session, gateway, _bridge, controller = rig
    try:
        runtime = _runtime_for(rig)
        view = _mounted_view(wake_user_priority_probe=lambda session_id: True)
        generation = runtime.attach_view(view)

        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _quiet(lambda: gateway.payloads), (
            "harness precondition: an ATTACHED view's user claim must defer "
            "the wake, or this test cannot say anything about removing it"
        )

        assert runtime.detach_view(view, generation) is True
        wake.retry_soon()

        assert await _settle(lambda: gateway.payloads), (
            "the wake stayed deferred behind a user claim made by a view "
            "that is gone -- with no composer there is no user to lose to"
        )
    finally:
        await runtime.dispose()
        rig[2].close()
        from Tests.conftest import _close_database_instance

        _close_database_instance(chacha)


# ---------------------------------------------------------------------------
# delivery_ui_hook -- inert detached, re-armed after successful reconciliation.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_delivery_started_with_no_view_re_arms_at_the_next_attach(
    tmp_path,
):
    """The 4-minute mid-delivery freeze, pinned.

    A wake that starts while nothing is attached has no repaint target --
    correct, and inert. But the user who opens Console DURING that turn
    gets a live delivery and (before this) no transcript poll: PR 3a-2
    Task 7 measured that live as a 4+ minute frozen Console. The successful
    full-reconciliation boundary must then fire the newly-bound hook.
    """
    rig = _controller_rig(tmp_path)
    chacha, app, runs_db, _store, session, gateway, _bridge, controller = rig
    try:
        gateway.stream_gate = asyncio.Event()
        runtime = _runtime_for(rig)
        stale: list[str] = []
        view_one = _mounted_view(delivery_ui_hook=stale.append)
        generation = runtime.attach_view(view_one)
        assert runtime.detach_view(view_one, generation) is True

        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _settle(lambda: gateway.payloads), "the wake never started"
        assert session.id in wake.delivering_conversation_ids(), (
            "harness precondition: the turn must still be delivering"
        )
        assert stale == [], (
            "a detached view's repaint hook was fired for a delivery it "
            "cannot possibly repaint"
        )

        armed: list[str] = []
        successor = _mounted_view(delivery_ui_hook=armed.append)
        successor_generation = runtime.attach_view(successor)
        assert runtime.finish_view_reconciliation(
            successor, successor_generation
        )

        assert armed == [session.id], (
            "opening Console during a wake delivery left the transcript "
            f"poll unarmed (the live 4-minute freeze); got {armed}"
        )
    finally:
        gateway.stream_gate.set()
        await _settle(lambda: not wake.delivering_conversation_ids())
        await runtime.dispose()
        rig[2].close()
        from Tests.conftest import _close_database_instance

        _close_database_instance(chacha)


@pytest.mark.asyncio
async def test_attaching_with_no_delivery_in_flight_arms_nothing(tmp_path):
    """The re-arm is conditional: no delivery, no spurious poll.

    A poll armed with nothing to repaint is the recurring-idle-repaint
    regression 15664 AC#2 forbids.
    """
    rig = _controller_rig(tmp_path)
    chacha, _app, _runs_db, _store, _session, _gateway, _bridge, controller = rig
    try:
        runtime = _runtime_for(rig)
        armed: list[str] = []
        assert not controller.fleet_wake.delivering_conversation_ids()
        runtime.attach_view(_mounted_view(delivery_ui_hook=armed.append))
        assert armed == []
    finally:
        await runtime.dispose()
        rig[2].close()
        from Tests.conftest import _close_database_instance

        _close_database_instance(chacha)


# ---------------------------------------------------------------------------
# The remaining slots, by consequence.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_whole_turn_runs_with_no_view_attached(tmp_path):
    """Every constructor-supplied slot's viewless default, executed.

    ``_chat_dictionary_applier``, ``_world_info_applier``,
    ``_rag_capture_provider``, ``_default_session_settings``,
    ``_library_provider_factory``, ``_global_user_display_name``,
    ``_turn_context_provider``, ``on_submission_accepted`` and
    ``prompt_history`` are all read on the send path. A viewless turn must
    run to a reply through every one of them -- in particular
    ``_global_user_display_name``, whose read site CALLS the slot with no
    ``is None`` guard, so ``None`` would be a hard failure there rather
    than an inert one.
    """
    rig = _controller_rig(tmp_path)
    chacha, _app, _runs_db, store, session, gateway, _bridge, controller = rig
    try:
        runtime = _runtime_for(rig)
        view = _mounted_view()
        generation = runtime.attach_view(view)
        assert runtime.detach_view(view, generation) is True

        result = await controller.submit_draft("hello", session_id=session.id)

        assert getattr(result, "accepted", False), (
            f"a viewless turn was refused: {result}"
        )
        assert gateway.payloads, "the viewless turn never reached the provider"
        replies = [
            message
            for message in store.messages_for_session(session.id)
            if message.role is ConsoleMessageRole.ASSISTANT
        ]
        assert replies, "the viewless turn produced no assistant reply"
    finally:
        await runtime.dispose()
        rig[2].close()
        from Tests.conftest import _close_database_instance

        _close_database_instance(chacha)


@pytest.mark.asyncio
async def test_a_viewless_turn_calls_none_of_the_departed_views_hooks(tmp_path):
    """Task 0's P3 finding, as a consequence test.

    P3 measured hook slots still bound to a DEAD ``ChatScreen`` after a
    real unmount, none of them raising. The property that closes it is not
    "the slot holds None" (that is asserting on the callable) but "a turn
    running after the view is gone calls NOTHING the view supplied".

    Run twice on the same controller so the assertion cannot be vacuous:
    turn one, attached, must fire the recorders; turn two, detached, must
    fire none of them.
    """
    rig = _controller_rig(tmp_path)
    chacha, _app, _runs_db, _store, session, _gateway, _bridge, controller = rig
    try:
        view_calls: list[str] = []
        history_calls: list[str] = []

        class _RecordingHistory:
            async def append(self, text: str) -> None:
                history_calls.append(text)

        runtime = _runtime_for(rig)
        controller.prompt_history = _RecordingHistory()
        view = _mounted_view(
            on_submission_accepted=lambda: view_calls.append(
                "on_submission_accepted"
            ),
            prompt_history=object(),
        )
        generation = runtime.attach_view(view)

        first = await controller.submit_draft("attached", session_id=session.id)
        assert getattr(first, "accepted", False), first
        assert history_calls == ["attached"]
        assert view_calls == []

        assert runtime.detach_view(view, generation) is True

        second = await controller.submit_draft("detached", session_id=session.id)
        assert getattr(second, "accepted", False), second

        assert view_calls == [], (
            "a turn running with no view attached called into the view that "
            f"is gone: {view_calls}"
        )
        assert history_calls == ["attached", "detached"]
    finally:
        await runtime.dispose()
        rig[2].close()
        from Tests.conftest import _close_database_instance

        _close_database_instance(chacha)


@pytest.mark.asyncio
async def test_the_display_name_slot_is_never_cleared_to_none(tmp_path):
    """`None` is UNSAFE for this one slot, and the pin says why.

    ``_presentation_context_for`` calls ``self._global_user_display_name()``
    unconditionally (the constructor's ``... or (lambda: "User")`` is the
    only guard, and it runs once, at construction). Cleared to ``None`` the
    call raises ``TypeError`` on every read; the broad ``except`` around it
    turns that into a per-read warning rather than a crash, which is
    exactly the kind of silently-degraded default this task exists to
    remove.
    """
    rig = _controller_rig(tmp_path)
    chacha, _app, _runs_db, _store, session, _gateway, _bridge, controller = rig
    try:
        runtime = _runtime_for(rig)
        app_owned_display_name = controller._global_user_display_name
        view = _mounted_view(_global_user_display_name=lambda: "Ada")
        generation = runtime.attach_view(view)
        assert controller._global_user_display_name is app_owned_display_name

        assert runtime.detach_view(view, generation) is True

        assert controller._global_user_display_name is app_owned_display_name
        assert controller._presentation_context_for(session.id).user_name == "User"
    finally:
        await runtime.dispose()
        rig[2].close()
        from Tests.conftest import _close_database_instance

        _close_database_instance(chacha)


@pytest.mark.asyncio
async def test_skill_confirms_armed_viewless_wait_and_remount_without_denial(
    tmp_path,
):
    """Detach cannot remove a tool or manufacture a skill denial."""
    rig = _controller_rig(tmp_path)
    chacha, app, _runs_db, _store, session, _gateway, _bridge, controller = rig
    try:
        bind_app(controller, app)
        app.call_from_thread = lambda callback, *args: callback(*args)
        runtime = _runtime_for(rig)
        old_projection_calls: list[tuple[str, object]] = []
        view = _mounted_view(
            set_pending_skill_install=lambda payload: old_projection_calls.append(
                ("install", payload)
            ),
            set_pending_skill_script=lambda payload: old_projection_calls.append(
                ("script", payload)
            ),
        )
        generation = runtime.attach_view(view)
        old_projection_calls.clear()
        assert runtime.detach_view(view, generation) is True
        assert callable(controller.set_pending_skill_install)
        assert callable(controller.set_pending_skill_script), (
            "detaching removed the gate used to advertise run_skill_script"
        )
        controller.skill_install_confirm_timeout_seconds = lambda: 0.0
        controller.skill_script_confirm_timeout_seconds = lambda: 0.0

        verdicts: dict[str, object] = {}

        def _ask_install() -> None:
            verdicts["install"] = controller.request_skill_install_confirm(
                "https://example.invalid/skill.zip", session_id=session.id
            )

        def _ask_script() -> None:
            verdicts["script"] = controller.request_skill_script_confirm(
                {"skill": "demo", "mechanism": "shell", "args": []},
                session_id=session.id,
            )

        install_worker = threading.Thread(target=_ask_install, daemon=True)
        script_worker = threading.Thread(target=_ask_script, daemon=True)
        install_worker.start()
        assert await _settle(lambda: bool(controller._pending_skill_install_rounds))
        script_worker.start()
        assert await _settle(lambda: bool(controller._pending_skill_script_rounds))
        assert install_worker.is_alive() and script_worker.is_alive(), (
            "viewless registration manufactured an immediate skill denial"
        )
        assert verdicts == {}
        assert old_projection_calls == []

        mounted: dict[str, dict] = {}
        successor = _mounted_view(
            set_pending_skill_install=lambda payload: (
                mounted.__setitem__("install", payload) or True
            ),
            set_pending_skill_script=lambda payload: (
                mounted.__setitem__("script", payload) or True
            ),
        )
        successor_generation = runtime.attach_view(successor)
        assert runtime.finish_view_reconciliation(
            successor, successor_generation
        )
        assert mounted["install"]["request_id"] in (
            controller._pending_skill_install_rounds
        )
        assert mounted["script"] is None, "two mixed decision cards mounted"

        controller.resolve_pending_skill_install(
            True, request_id=mounted["install"]["request_id"]
        )
        install_worker.join(timeout=5)
        assert await _settle(
            lambda: mounted.get("script") is not None
        ), "the script round was not promoted after the install head"
        assert mounted["script"]["request_id"] in (
            controller._pending_skill_script_rounds
        )
        controller.resolve_pending_skill_script(
            True, False, request_id=mounted["script"]["request_id"]
        )
        script_worker.join(timeout=5)

        assert not install_worker.is_alive()
        assert not script_worker.is_alive()
        assert verdicts == {
            "install": True,
            "script": {"allow": True, "remember": False},
        }
    finally:
        await runtime.dispose()
        rig[2].close()
        from Tests.conftest import _close_database_instance

        _close_database_instance(chacha)


@pytest.mark.asyncio
async def test_an_approval_round_armed_with_no_view_is_not_lost(tmp_path):
    """The approval slots must not SWALLOW a card.

    ``set_pending_approval``/``park_pending_approval`` are UI bridges and
    their viewless value is inert -- but the round itself is registered
    and its payload retained unconditionally, before either hook is
    consulted. So a round armed headless is still there to be claimed at
    the next mount. (Plan Task 5 owns the surfacing policy and the clock;
    what must hold here is only that nothing is lost.)
    """
    rig = _controller_rig(tmp_path)
    chacha, app, _runs_db, _store, session, _gateway, _bridge, controller = rig
    try:
        bind_app(controller, app)
        app.call_from_thread = lambda callback, *args: callback(*args)
        runtime = _runtime_for(rig)
        view = _mounted_view(
            set_pending_approval=lambda payload: None,
            park_pending_approval=lambda session_id: None,
        )
        generation = runtime.attach_view(view)
        assert runtime.detach_view(view, generation) is True
        controller.mcp_approval_timeout_seconds = lambda: 60.0

        decisions: dict[str, str] = {}
        armed = threading.Event()

        def _run_round() -> None:
            armed.set()
            decisions.update(
                controller.request_mcp_approvals(
                    [_pending_call()], session_id=session.id
                )
            )

        worker = threading.Thread(target=_run_round, daemon=True)
        worker.start()
        assert armed.wait(timeout=2), "the round never armed"
        await asyncio.sleep(0.3)

        assert controller.has_pending_approval_round(session.id), (
            "a round armed with no view is unregistered -- the next mount "
            "has nothing to claim and the card is silently swallowed"
        )
        # PR0 (task-15661): keyed by ROUND now -- this session's retained
        # payload is its FIFO head, not a `.get(session_id)`.
        parked = controller._head_round_payload(
            controller._parked_approval_payloads, session.id
        )
        assert parked is not None and parked.get("calls"), (
            "the round's payload was not retained, so a mount could not "
            "re-derive the card even knowing the round exists"
        )

        round_id = next(iter(controller._pending_approval_rounds))
        await asyncio.wait_for(runtime.leave_console(), timeout=5)
        assert worker.is_alive()
        controller.resolve_pending_approval(
            {"write_file": "deny"}, round_id=round_id
        )
        worker.join(timeout=10)
        assert decisions == {"write_file": "deny"}, decisions
    finally:
        await runtime.dispose()
        rig[2].close()
        from Tests.conftest import _close_database_instance

        _close_database_instance(chacha)


@pytest.mark.asyncio
async def test_a_runtime_that_never_had_a_view_answers_viewless(tmp_path):
    """A runtime can be viewless from BIRTH, not only after a detach.

    ``ensure_chat_controller`` builds from parameters a caller supplies;
    nothing about that caller makes it an attached view. A controller
    built with no view claimed must answer the same way a detached one
    does, or the wake-at-launch case (Console never opened) inherits the
    exact silent wrong answer this task removes.
    """
    rig = _controller_rig(tmp_path)
    chacha, app, _runs_db, store, session, gateway, bridge, _controller = rig
    try:
        runtime = ConsoleRuntime(app=app)
        runtime.set_chat_store(store)
        assert runtime.view is None
        controller = runtime.ensure_chat_controller(
            store=store,
            provider_gateway=gateway,
            agent_bridge=bridge,
            agent_runtime_enabled=False,
            global_user_display_name=lambda: "Ada",
        )
        from Tests.Chat.console_controller_factory import bind_app

        bind_app(controller, runtime._app)
        assert (
            controller.fleet_wake._conversation_in_view(session.id, session.id) is False
        ), (
            "a runtime built with no view reported the conversation as "
            "watched -- the ◈ mark would be cleared for a delivery nobody "
            "could have seen"
        )
    finally:
        await runtime.dispose()
        rig[2].close()
        from Tests.conftest import _close_database_instance

        _close_database_instance(chacha)


@pytest.mark.asyncio
async def test_every_slot_names_a_real_attribute_on_the_target_it_declares():
    """A total sweep over the enumerated list, on real objects.

    Two things a per-slot consequence test cannot catch, because both
    fail SILENTLY: a slot whose ``name`` does not exist on its target (a
    rename on the controller leaves the list writing a brand-new,
    never-read attribute) and a slot whose ``target`` kind is wrong
    (``detach_view`` then clears the wrong object entirely and the real
    one keeps a dead screen's callable). ``setattr`` succeeds in both
    cases, so only a pre-attach ``hasattr`` on freshly built objects says
    so. Also asserts every default actually lands, and that each carries
    the ``why`` Task 4 requires.
    """
    from tldw_chatbook.Chat.console_runtime import CONSOLE_VIEW_HOOK_SLOTS

    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=None)
    runtime = ConsoleRuntime(app=None)
    targets = {
        "archive_recovery": runtime.ensure_archive_recovery(),
        "controller": controller,
        "store": store,
        "wake": controller.fleet_wake,
    }
    for slot in CONSOLE_VIEW_HOOK_SLOTS:
        target = targets[slot.target]
        assert hasattr(target, slot.name), (
            f"slot {slot.name!r} does not exist on the {slot.target} it "
            "declares -- detach writes an attribute nothing reads"
        )
        assert slot.why, f"slot {slot.name!r} has no viewless justification"

    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    view = _View({})
    generation = runtime.attach_view(view)

    assert runtime.detach_view(view, generation) is True

    for slot in CONSOLE_VIEW_HOOK_SLOTS:
        assert getattr(targets[slot.target], slot.name) == slot.viewless_default, (
            slot.name
        )


# ---------------------------------------------------------------------------
# Run-hooks engine ownership (spec 2026-09-11, Task 4): one app-owned
# engine, reachable headless -- nothing below needs a view attached.
# ---------------------------------------------------------------------------


class _HooksApp:
    """The whole app surface `ensure_run_hooks` reads: the config mapping.

    `TldwCli.app_config` is a plain attribute the app REASSIGNS on a
    settings reload (it does not mutate the old dict), so a settable
    attribute is the faithful double: the engine's config provider must
    see the new mapping, never a dict captured at build time.
    """

    def __init__(self, hooks_section: dict | None) -> None:
        self.app_config: dict = {}
        if hooks_section is not None:
            self.app_config["hooks"] = hooks_section


def _pre_tool_use_hook() -> dict:
    import sys

    return {"event": "PreToolUse", "command": [sys.executable, "-c", "pass"]}


def test_hook_custody_attaches_when_runtime_is_published(hook_file):
    app = _HooksApp(None)
    runtime = ConsoleRuntime(app)
    engine = runtime.ensure_run_hooks()
    try:
        assert runtime._legacy_hooks_source is None
        app.console_runtime = runtime
        assert runtime.ensure_run_hooks() is engine
        source = runtime._legacy_hooks_source
        assert source.runtime is runtime and source.engine is engine
        assert source.permissions is runtime.ensure_hook_permissions()
        assert engine._native_source is source
    finally:
        engine.close()


def test_same_engine_detects_saved_hooks_added_mid_session(hook_file):
    hook_file.write_text(toml.dumps({"hooks": {"hook": []}}))
    runtime = ConsoleRuntime(app=_HooksApp(None))
    assert runtime.run_hooks_engine is None
    engine = runtime.ensure_run_hooks()
    assert not engine.fire("UserPromptSubmit", session_id="s").blocked
    hook_file.write_text(toml.dumps({"hooks": {"hook": [_pre_tool_use_hook()]}}))
    assert runtime.ensure_run_hooks() is engine
    assert engine.fire("UserPromptSubmit", session_id="s").blocked
    owner = runtime.ensure_hook_permissions()
    pending = owner.snapshot()
    owner.approve(pending, [pending.rows[0].entry.key])
    assert not engine.fire("UserPromptSubmit", session_id="s").blocked
    engine.close()


@pytest.mark.asyncio
async def test_ensure_run_hooks_builds_nothing_after_dispose():
    """The dispose path is unchanged by R17: quit latches, builds nothing.

    Even a configured app double must get `None` (never a fresh engine,
    never the sentinel) once the runtime is disposed -- the same
    build-nothing contract every other ensure_* here keeps at app exit.
    """
    runtime = ConsoleRuntime(
        app=_HooksApp({"enabled": True, "hook": [_pre_tool_use_hook()]})
    )
    await runtime.dispose()
    assert runtime.ensure_run_hooks() is None
    assert runtime.ensure_run_hooks() is None


def test_ensure_run_hooks_builds_one_engine_when_hooks_are_configured():
    """A parsable hook configured -> exactly ONE engine, forever.

    Idempotence is identity: the second call returns the first engine
    even after the config that justified building it is gone (one engine
    per app lifetime, spec section 4) -- config changes travel through
    the engine's live config provider (next test), never a rebuild.
    """
    from tldw_chatbook.Agents.run_hooks import RunHooksEngine

    app = _HooksApp({"enabled": True, "hook": [_pre_tool_use_hook()]})
    runtime = ConsoleRuntime(app=app)
    assert runtime.run_hooks_engine is None, "the peek must not build an engine"

    engine = runtime.ensure_run_hooks()
    assert isinstance(engine, RunHooksEngine)
    assert runtime.ensure_run_hooks() is engine
    assert runtime.run_hooks_engine is engine

    app.app_config = {}  # a settings reload that drops [hooks]
    assert runtime.ensure_run_hooks() is engine, (
        "the engine was rebuilt after a config change -- one engine per "
        "app lifetime means the existing instance must keep coming back"
    )


def test_the_engine_reads_saved_config_not_the_app_cache(hook_file):
    import sys
    from tldw_chatbook.Agents.agent_models import ToolCall

    hook_file.write_text(
        toml.dumps(
            {
                "hooks": {
                    "hook": [
                        {
                            "event": "PreToolUse",
                            "command": [sys.executable, "-c", "raise SystemExit(2)"],
                        }
                    ]
                }
            }
        )
    )
    app = _HooksApp(None)
    runtime = ConsoleRuntime(app=app)
    engine = runtime.ensure_run_hooks()
    owner = runtime.ensure_hook_permissions()
    pending = owner.snapshot()
    owner.approve(pending, [pending.rows[0].entry.key])
    wrapped = engine.wrap_review(lambda calls, run_id: {}, session_id="s")
    call = ToolCall("calculator", {}, "c1")
    try:
        assert wrapped([call], "run")["c1"].startswith("hook: ")
        app.app_config = {}
        assert wrapped([call], "run")["c1"].startswith("hook: ")
        hook_file.write_text(toml.dumps({"hooks": {"hook": []}}))
        assert wrapped([call], "run") == {}
    finally:
        engine.close()


def test_concurrent_first_hook_access_shares_one_engine(monkeypatch):
    """Worker and event-loop startup must not publish two executor owners."""
    from concurrent.futures import ThreadPoolExecutor
    from tldw_chatbook.Agents import run_hooks

    real_engine = run_hooks.RunHooksEngine
    entered = threading.Event()
    release = threading.Event()
    engines = []

    def slow_constructor(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        engine = real_engine(*args, **kwargs)
        engines.append(engine)
        return engine

    monkeypatch.setattr(run_hooks, "RunHooksEngine", slow_constructor)
    runtime = ConsoleRuntime(app=_HooksApp({"hook": [_pre_tool_use_hook()]}))
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(runtime.ensure_run_hooks)
        assert entered.wait(3)
        second_started = threading.Event()

        def second_access():
            second_started.set()
            return runtime.ensure_run_hooks()

        second = pool.submit(second_access)
        assert second_started.wait(3)
        release.set()
        assert first.result() is second.result()


@pytest.mark.asyncio
async def test_dispose_closes_previously_built_hooks(hook_file):
    """An existing engine must stop accepting commands when its app exits."""
    runtime = ConsoleRuntime(app=_HooksApp({"hook": [_pre_tool_use_hook()]}))
    engine = runtime.ensure_run_hooks()
    assert engine is not None
    owner = runtime.ensure_hook_permissions()
    pending = owner.snapshot()
    owner.approve(pending, [pending.rows[0].entry.key])
    assert not (await engine.fire_async("PostToolUse", session_id="s")).blocked
    await runtime.dispose()
    assert runtime.ensure_run_hooks() is None
    # Existing per-run closures can retain the engine after runtime disposal.
    assert (await engine.fire_async("PreToolUse", session_id="s")).blocked


# ---------------------------------------------------------------------------
# TASK-38751 -- a send refused because the chat changed mid hook check.
# ---------------------------------------------------------------------------


async def _hook_admission_copy(accessor_effect):
    """Run the stock admission read for one bound session.

    ``accessor_effect(store, session)`` runs inside the permission read --
    the window in which the user can switch or close the chat.
    """
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_hook_preparation import (
        bind_hook_preparation_session,
    )

    store = ConsoleChatStore()
    session = store.create_session(session_id="hook-owner", ephemeral=True)
    ready = SimpleNamespace(snapshot=lambda: SimpleNamespace(blocked_reason=None))

    def accessor():
        accessor_effect(store, session)
        return ready

    controller = ConsoleChatController(
        store=store, provider_gateway=None, hook_permissions_accessor=accessor
    )
    with bind_hook_preparation_session(controller, session.id):
        return await controller.hook_admission_reason()


@pytest.mark.asyncio
async def test_a_chat_closed_during_the_hook_check_says_send_again():
    """The owner moved; nothing is wrong with the hooks, so no hooks advice."""

    def close_chat(store, session):
        store.close_session(session.id)
        assert all(row.id != session.id for row in store.sessions())

    reason = await _hook_admission_copy(close_chat)

    assert reason == "Chat changed during the hook check; send again."
    assert "review" not in reason and "disable" not in reason


@pytest.mark.asyncio
async def test_a_failed_hooks_read_still_says_review_or_disable_hooks():
    def fail(_store, _session):
        raise OSError("hooks file unreadable")

    reason = await _hook_admission_copy(fail)

    assert reason == "Hooks unavailable; review or disable hooks before sending."


@pytest.mark.asyncio
@pytest.mark.parametrize("closer", ["store", "fence"])
async def test_a_chat_closed_during_v2_hook_preparation_says_send_again(
    hook_file, monkeypatch, closer
):
    """The v2 preparation read is voided the same way, not "failed".

    ``fence`` is the first step of the app's own close
    (``ConsoleRuntime._close_session_after_voice_drain`` adds the session to
    ``_admission_fenced_sessions``). The full close then cancels the
    submission, so only a fence that lands without that cancel reaches the
    copy; ``require_hook_preparation_source`` checks the fence first.
    """
    from Tests.Chat.test_console_hook_preparation_demand import _save_hooks
    from tldw_chatbook.Agents.hook_permissions import HookPermissions
    from tldw_chatbook.Chat.console_automatic_submission import (
        prepare_submission_hooks,
    )
    from tldw_chatbook.Chat.console_chat_models import ConsoleSubmissionOrigin

    _save_hooks(hook_file, {})
    store = ConsoleChatStore()
    session = store.create_session(session_id="hook-v2-owner", ephemeral=True)
    runtime = ConsoleRuntime(app=None)
    owner = runtime.ensure_hook_permissions()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=None,
        hook_permissions_accessor=runtime.ensure_hook_permissions,
    )
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    entered, release = threading.Event(), threading.Event()
    original = HookPermissions.v2_configuration

    def paused_read(self):
        entered.set()
        assert release.wait(5), "the test never released the read"
        return original(self)

    monkeypatch.setattr(HookPermissions, "v2_configuration", paused_read)
    try:
        task = asyncio.ensure_future(
            prepare_submission_hooks(
                controller, session, None, ConsoleSubmissionOrigin.MANUAL
            )
        )
        for _ in range(250):
            if entered.is_set():
                break
            await asyncio.sleep(0.02)
        assert entered.is_set(), "v2 preparation never read the configuration"
        if closer == "store":
            store.close_session(session.id)  # the chat closes mid-read
            assert all(row.id != session.id for row in store.sessions())
        else:
            runtime._admission_fenced_sessions.add(session.id)
        release.set()
        result = await asyncio.wait_for(task, 5)
    finally:
        runtime._admission_fenced_sessions.discard(session.id)
        release.set()
        await runtime.dispose()
        owner.close()

    assert result is not None and not result.accepted
    assert result.visible_copy == "Chat changed during the hook check; send again."
