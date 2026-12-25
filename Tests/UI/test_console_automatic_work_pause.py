"""Saved automatic-work pauses stay visible and use existing manual actions.

The app-building tests are ``private_profile_test`` cases (TASK-43600): ``_app``
persists a ready provider and writes into ``app.app_config``, so each needs a
profile of its own. Run on their own under the per-test redirect they were
refused with ``RecoveryRequired: raw_source_selection_changed``.
"""

from __future__ import annotations

import asyncio
import threading

import pytest
from textual.widgets import DataTable

from Tests.Chat.test_console_fleet_wake import (
    _drain,
    _RecordingWakeGateway,
    _survivor,
    _terminal_subagent_run,
    admit_model_call,
)
from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from Tests.UI.consolidated_css import BUNDLED_STYLESHEET
from Tests.UI.test_console_fleet_panel import _scroll_into_view
from Tests.UI.test_console_fleet_wake_ui_freshness import _settle
from Tests.UI.test_console_fleet_wake_wiring import _attach_real_dbs
from Tests.UI.test_console_inspector_section import _rows, _SectionHarness
from Tests.UI.test_console_native_chat_flow import _select_llamacpp_console
from Tests.UI.test_console_session_tab_strip import _rendered_text
from Tests.UI.test_destination_shells import _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole, ConsoleRunMarker
from tldw_chatbook.Chat.console_fleet_attention import clear_fleet_unseen_completion
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
)
from tldw_chatbook.Chat.message_metadata import (
    MESSAGE_ORIGIN_QUEUED_DELEGATION,
    MessageMetadata,
)
from tldw_chatbook.Widgets.Console.console_agent_history_modal import (
    ConsoleAgentHistoryModal,
)
from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_inspector_section import (
    ConsoleInspectorSection,
    ConsoleInspectorSectionState,
)


class _ConcurrentGateway(_RecordingWakeGateway):
    def __init__(self):
        super().__init__(reply="Manual continuation completed")
        self.thread_gate = None

    async def stream_chat(self, resolution, messages, **kwargs):
        self.payloads.append([dict(message) for message in messages])
        admit_model_call()
        while self.thread_gate is not None and not self.thread_gate.is_set():
            await asyncio.sleep(0.01)
        yield self.reply


def _painted_notice(host, console):
    notice = console.query_one("#console-inspector-section-agent-fleet-notice")
    region = notice.region
    # The App in the ancestor walk has no region: name it, never raise on it.
    assert region.width > 0 and region.height > 0, [
        (type(n).__name__, n.id, getattr(n, "region", None), str(n.styles.display))
        for n in [notice, *notice.ancestors]
        if n is not host
    ]
    strips = host.screen._compositor.render_strips()
    return " ".join(
        strip.crop(region.x, region.right).text.strip()
        for strip in strips[max(0, region.y) : region.bottom]
    )


class _PauseHarness(ConsoleHarness):
    CSS_PATH = BUNDLED_STYLESHEET


def _app(tmp_path):
    app = _build_test_app()
    from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
    _configure_native_ready_console(app)
    app.app_config.setdefault("console", {})["agent_runtime"] = False
    _attach_real_dbs(app, tmp_path)
    return app


async def _rig(host, pilot):
    console = host.screen_stack[-1]
    await _wait_for_selector(console, pilot, "#console-native-composer")
    controller = console._ensure_console_chat_controller()
    bridge = console._ensure_console_agent_bridge()
    assert bridge is not None
    await _select_llamacpp_console(console)
    gateway = _ConcurrentGateway()
    console._console_provider_gateway = gateway
    controller.provider_gateway = gateway
    bridge._gateway = gateway
    store = console._ensure_console_chat_store()
    session = store.ensure_session()
    store.set_session_project_instruction_state(
        session.id, ProjectInstructionControlState.legacy_disabled()
    )
    store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="Research topic", persist=True
    )
    assert session.persisted_conversation_id
    await _settle(pilot, lambda: controller.fleet_wake._recovery_ready)
    return console, controller, bridge, gateway, store, session


async def _saved_pause(bridge, controller, session, reason):
    cid = session.persisted_conversation_id
    db = bridge.runs_db
    parent, child = _terminal_subagent_run(
        db, cid, result="Saved research result", work_chain_id=None
    )
    chain = None
    if reason != "legacy_lineage":
        chain = db.automatic_work.create_chain(cid, root_submission_id="original-work")
        db.automatic_work.attach_run(parent, chain)
        db.automatic_work.attach_run(child, chain)
        db.automatic_work.pause(
            chain,
            reason,
            review_required=reason
            not in {"generation_budget", "autowake_disabled", "compaction_ask"},
        )
    await controller.fleet_wake.recover()
    assert controller.fleet_wake.pause_reason(cid) == reason
    assert controller.fleet_wake.has_pending(cid)
    return cid, chain, child


@pytest.mark.parametrize(
    ("reason", "explanation", "next_step"),
    [
        ("generation_budget", "turn limit", "Send a message to continue"),
        ("autowake_disabled", "auto off", "Send a message to continue"),
        # TASK-48481: these cut off a wake that had begun, so its result is held
        # and no message would free it.
        ("model_call_budget", "call limit", "Open View all runs to send or dismiss"),
        (
            "output_tokens_budget",
            "reply limit",
            "Open View all runs to send or dismiss",
        ),
        # TASK-33621.80: a wake paused at the Ask compaction trigger.
        ("compaction_ask", "context limit", "Run /compact to continue"),
        (
            "interrupted_work",
            "work may have run",
            "Open View all runs to send or dismiss",
        ),
        ("legacy_lineage", "earlier work", "Review View all runs"),
        ("history_unavailable", "history error", "Retry View all runs"),
    ],
)
@private_profile_test
async def test_pause_copy_is_painted_with_no_live_children_and_survives_view_clear(
    tmp_path, reason, explanation, next_step, request
):
    app = _app(tmp_path)
    host = _PauseHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console, controller, bridge, gateway, _store, session = await _rig(host, pilot)
        cid, _chain, child = await _saved_pause(bridge, controller, session, reason)
        assert bridge.fleet_snapshot(cid) == []
        console._set_console_rail_preference(
            right_open=True, section_updates={"agent": True}, notify_on_failure=False
        )
        console._sync_console_agent_section()
        await pilot.pause()
        section = console.query_one(
            "#console-agent-section-subagents", ConsoleInspectorSection
        )
        if reason != "history_unavailable":  # that one has no rows to open
            # A populated fleet auto-opens once, after its rows land; close
            # it after that, or the auto-open undoes this close (TASK-39044).
            assert await _settle(
                pilot, lambda: console._console_fleet_section_auto_opened
            ), "the populated fleet section never auto-opened"
        section.set_open(False)
        # Closing recomposes the section; its toggle is back once that lands.
        assert await _settle(
            pilot,
            lambda: bool(console.query("#console-inspector-section-agent-fleet-toggle")),
        ), "the closed fleet section never recomposed its toggle"
        await _scroll_into_view(
            pilot, console, "#console-inspector-section-agent-fleet-toggle"
        )
        await pilot.click("#console-inspector-section-agent-fleet-toggle")
        notice = console.query_one("#console-inspector-section-agent-fleet-notice")
        assert await _settle(pilot, lambda: notice.region.area > 0), (
            "the pause notice was never laid out after the expanding click"
        )

        painted = _painted_notice(host, console)
        assert "Paused:" in painted, (
            console._agent._console_agent_fleet_section_state(),
            painted,
        )
        assert explanation in painted
        assert "Results saved" in painted
        assert next_step in painted
        assert gateway.payloads == []
        assert bridge.runs_db.get_run(child)["wake_delivered_at"] is None

        await console._sync_console_native_session_tabs()
        assert cid not in console._fleet._console_fleet_unseen_ids()
        marker = console._fleet._console_run_marker_with_unseen(
            session, console._fleet._console_fleet_unseen_ids()
        )
        assert marker is ConsoleRunMarker.NONE
        assert controller.fleet_wake.pause_reason(cid) == reason
        assert controller.fleet_wake.has_pending(cid)
        assert bridge.runs_db.get_run(child)["result"] == "Saved research result"
        assert bridge.runs_db.get_run(child)["wake_delivered_at"] is None
        assert _painted_notice(host, console) == painted


@private_profile_test
async def test_run_history_and_manual_send_leave_old_paused_chain_unchanged(
    tmp_path, request
):
    app = _app(tmp_path)
    host = _PauseHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console, controller, bridge, gateway, store, session = await _rig(host, pilot)
        cid, chain, child = await _saved_pause(
            bridge, controller, session, "generation_budget"
        )
        before = bridge.runs_db.automatic_work.snapshot(chain)
        console._set_console_rail_preference(
            right_open=True, section_updates={"agent": True}, notify_on_failure=False
        )
        console._sync_console_agent_section()
        await pilot.pause()
        await _scroll_into_view(
            pilot, console, "#console-inspector-section-agent-fleet-view-all"
        )
        await pilot.click("#console-inspector-section-agent-fleet-view-all")
        assert await _settle(
            pilot, lambda: isinstance(host.screen, ConsoleAgentHistoryModal)
        )
        assert await _settle(
            pilot, lambda: host.screen.query_one(DataTable).row_count == 1
        )
        await pilot.press("enter")
        assert await _settle(pilot, lambda: host.screen is console)
        assert console._agent._console_agent_drilldown_run_id == child
        assert bridge.runs_db.get_run(child)["result"] == "Saved research result"
        assert bridge.runs_db.automatic_work.snapshot(chain) == before

        await console._sync_native_console_chat_ui()
        await pilot.pause()
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("Continue using the saved research result")
        composer.focus()
        await pilot.press("enter")
        assert await _settle(pilot, lambda: bool(gateway.payloads)), (
            type(host.screen).__name__,
            controller.run_state_for(session.id),
            composer.draft_text(),
            str(console._console_send_blocked_reason()),
            str(host.focused),
            [(m.role, m.content) for m in store.messages_for_session(session.id)],
        )
        assert await _settle(pilot, lambda: controller.in_flight_run_count() == 0)
        assert any(
            message.content == "Manual continuation completed"
            for message in store.messages_for_session(session.id)
        )
        assert len(gateway.payloads) == 1
        assert bridge.runs_db.automatic_work.snapshot(chain) == before
        assert bridge.runs_db.get_run(child)["wake_delivered_at"] is None
        assert controller.fleet_wake.has_pending(cid)
        with bridge.runs_db.connection() as conn:
            chains = [
                dict(row)
                for row in conn.execute(
                    "SELECT id, status FROM automatic_work_chains WHERE conversation_id = ?",
                    (cid,),
                )
            ]
        assert len(chains) == 2
        assert next(row for row in chains if row["id"] != chain)["status"] == "active"


@pytest.mark.parametrize("button", ["send", "dismiss"])
@private_profile_test
async def test_a_held_result_is_sent_or_dismissed_from_the_run_list(
    tmp_path, button, request
):
    """TASK-48481: the notice names a way on, and pressing it ends the notice."""
    app = _app(tmp_path)
    host = _PauseHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console, controller, bridge, gateway, store, session = await _rig(host, pilot)
        cid, _chain, child = await _saved_pause(
            bridge, controller, session, "reply_not_started"
        )
        console._set_console_rail_preference(
            right_open=True, section_updates={"agent": True}, notify_on_failure=False
        )
        console._sync_console_agent_section()
        await pilot.pause()
        await _scroll_into_view(
            pilot, console, "#console-inspector-section-agent-fleet-view-all"
        )
        await pilot.click("#console-inspector-section-agent-fleet-view-all")
        assert await _settle(
            pilot, lambda: isinstance(host.screen, ConsoleAgentHistoryModal)
        )
        modal = host.screen
        assert await _settle(
            pilot, lambda: modal.query_one(f"#agent-history-{button}").region.area > 0
        )
        assert "done · held" in str(modal.query_one(DataTable).get_row(child)[0])
        assert gateway.payloads == []

        assert await pilot.click(f"#agent-history-{button}")
        assert await _settle(
            pilot,
            lambda: controller.fleet_wake.pause_reason(cid) is None,
            seconds=60,  # a whole turn, on a loaded machine
        ), (
            controller.fleet_wake.pause_reason(cid),
            len(gateway.payloads),
            [(m.role, m.content) for m in store.messages_for_session(session.id)],
        )
        assert bridge.runs_db.get_run(child)["wake_delivered_at"] is not None
        if button == "send":
            assert await _settle(pilot, lambda: host.screen is console)
            assert await _settle(pilot, lambda: controller.in_flight_run_count() == 0)
            assert len(gateway.payloads) == 1
        else:
            assert host.screen is modal
            assert await _settle(
                pilot, lambda: not modal.query_one("#agent-history-held").display
            )
            assert gateway.payloads == []
        state = console._agent._console_agent_fleet_section_state()
        assert not state.notice


@private_profile_test
async def test_mount_seed_discovers_saved_results_without_badges(tmp_path, request):
    app = _app(tmp_path)
    host = _PauseHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console, controller, bridge, _gateway, _store, session = await _rig(host, pilot)
        cid = session.persisted_conversation_id
        _terminal_subagent_run(bridge.runs_db, cid, work_chain_id=None)
        clear_fleet_unseen_completion(app, cid)
        assert not controller.fleet_wake.has_pending(cid)
        console._fleet._claim_console_fleet_wake_marks()
        assert await _settle(pilot, lambda: controller.fleet_wake.has_pending(cid))
        # The seed starts a wake delivery that reads AgentRuns on a worker
        # thread. Disposal cancels a delivery still reading, the read's thread
        # outlives the task, and AgentRuns retirement is refused (TASK-44744).
        # A chainless result pauses as legacy_lineage, and then no further
        # delivery starts.
        wake = controller.fleet_wake
        assert await _settle(
            pilot,
            lambda: (
                wake.pause_reason(cid) == "legacy_lineage"
                and cid not in wake.delivering_conversation_ids()
            ),
        ), (wake.pause_reason(cid), wake.delivering_conversation_ids())


@private_profile_test
async def test_both_concurrent_wake_sessions_are_recognized_as_active(
    tmp_path, request
):
    app = _app(tmp_path)
    host = _PauseHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console, controller, bridge, gateway, store, first = await _rig(host, pilot)
        second = store.create_session(title="Other work", settings=first.settings)
        store.set_session_project_instruction_state(
            second.id, ProjectInstructionControlState.legacy_disabled()
        )
        store.append_message(
            second.id, role=ConsoleMessageRole.USER, content="Other topic", persist=True
        )
        gate = threading.Event()
        gateway.thread_gate = gate
        try:
            for session in (first, second):
                cid = session.persisted_conversation_id or session.id
                chain = bridge.runs_db.automatic_work.create_chain(
                    cid, root_submission_id=session.id
                )
                _parent, child = _terminal_subagent_run(
                    bridge.runs_db, cid, work_chain_id=chain
                )
                controller.fleet_wake.on_fleet_drained(
                    _drain(cid, _survivor(child, session_id=session.id))
                )
            assert await _settle(
                pilot, lambda: len(controller.fleet_wake.delivering_session_ids()) == 2
            ), (
                gateway.payloads,
                controller.fleet_wake._paused,
                controller.fleet_wake.pending_conversation_ids(),
            )
            assert console._fleet._console_wake_turn_active(first.id)
            assert console._fleet._console_wake_turn_active(second.id)
        finally:
            gate.set()
            await _settle(
                pilot, lambda: not controller.fleet_wake.delivering_session_ids()
            )


@private_profile_test
async def test_legacy_completion_intake_repaints_the_pause_without_recovery(
    tmp_path, request
):
    app = _app(tmp_path)
    host = _PauseHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console, controller, bridge, gateway, _store, session = await _rig(host, pilot)
        cid = session.persisted_conversation_id
        console._set_console_rail_preference(
            right_open=True, section_updates={"agent": True}, notify_on_failure=False
        )
        console._sync_console_agent_section()
        _parent, child = _terminal_subagent_run(bridge.runs_db, cid, work_chain_id=None)
        controller.fleet_wake.on_fleet_drained(
            _drain(cid, _survivor(child, session_id=session.id))
        )
        assert await _settle(
            pilot,
            lambda: bool(
                console.query("#console-inspector-section-agent-fleet-notice")
            ),
        )
        assert await _settle(
            pilot, lambda: not controller.fleet_wake.delivering_session_ids()
        )
        section = console.query_one(
            "#console-agent-section-subagents", ConsoleInspectorSection
        )
        section.set_open(False)
        await pilot.pause()
        await _scroll_into_view(
            pilot, console, "#console-inspector-section-agent-fleet-toggle"
        )
        assert await pilot.click("#console-inspector-section-agent-fleet-toggle")
        await pilot.pause()
        assert section.open
        painted = _painted_notice(host, console)
        assert "Paused: earlier work" in painted
        assert "Results saved" in painted
        assert "Review View all runs" in painted
        assert controller.fleet_wake.pause_reason(cid) == "legacy_lineage"
        assert controller.fleet_wake.has_pending(cid)
        assert gateway.payloads == []
        assert bridge.runs_db.get_run(child)["wake_delivered_at"] is None


async def test_wrapped_notice_updates_in_place_and_clears_with_the_section_state():
    rows = _rows(2)
    section = ConsoleInspectorSection(
        title="Agents",
        section_id="agents",
        rows=rows,
        summary="Paused",
        notice="Paused: turn limit. Results saved. Send a message to continue.",
        max_visible_rows=1,
    )
    host = _SectionHarness(section)
    async with host.run_test(size=(35, 16)) as pilot:
        await pilot.pause()
        notice = section.query_one("#console-inspector-section-agents-notice")
        first_row = section.query_one("#console-inspector-section-agents-row-0")
        assert "Results saved." in _rendered_text(host)
        assert len(section.rows) == 2
        assert not section.query("#console-inspector-section-agents-row-1")
        count = section.recompose_count
        section.sync_state(
            ConsoleInspectorSectionState(
                rows=rows,
                summary="Paused",
                notice="Paused: usage unclear. Results saved. Review View all runs.",
            )
        )
        await pilot.pause()
        assert section.query_one("#console-inspector-section-agents-notice") is notice
        assert section.query_one("#console-inspector-section-agents-row-0") is first_row
        assert section.recompose_count == count
        assert "usage unclear" in _rendered_text(host)
        section.sync_state(ConsoleInspectorSectionState(rows=rows, summary="2 done"))
        await pilot.pause()
        assert not section.query("#console-inspector-section-agents-notice")
        assert "Results saved." not in _rendered_text(host)
        assert section.rows == rows


@private_profile_test
async def test_unreadable_history_does_not_claim_unverified_results_are_saved(
    tmp_path, request
):
    app = _app(tmp_path)
    host = _PauseHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console, controller, bridge, gateway, _store, session = await _rig(host, pilot)
        cid = session.persisted_conversation_id
        assert not controller.fleet_wake.has_pending(cid)
        with bridge.runs_db.connection() as conn:
            conn.execute(
                "ALTER TABLE automatic_wake_attempts RENAME TO unavailable_attempts"
            )
        try:
            await controller.fleet_wake.recover()
            assert controller.fleet_wake.pause_reason(cid) == "history_unavailable"
            console._set_console_rail_preference(
                right_open=True,
                section_updates={"agent": True},
                notify_on_failure=False,
            )
            console._sync_console_agent_section()
            await pilot.pause()
            section = console.query_one(
                "#console-agent-section-subagents", ConsoleInspectorSection
            )
            section.set_open(False)
            await pilot.pause()
            await _scroll_into_view(
                pilot, console, "#console-inspector-section-agent-fleet-toggle"
            )
            assert await pilot.click("#console-inspector-section-agent-fleet-toggle")
            await pilot.pause()
            painted = _painted_notice(host, console)
            assert "Paused: history error" in painted
            assert "Retry View all runs" in painted
            assert "Results saved" not in painted
            assert not controller.fleet_wake.has_pending(cid)
            assert gateway.payloads == []
        finally:
            with bridge.runs_db.connection() as conn:
                conn.execute(
                    "ALTER TABLE unavailable_attempts RENAME TO automatic_wake_attempts"
                )


@private_profile_test
async def test_reviewed_unconfirmed_work_is_not_announced_again(tmp_path, request):
    """Opening the history its notice points to is what deals with it."""
    app = _app(tmp_path)
    host = _PauseHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console, controller, bridge, gateway, store, session = await _rig(host, pilot)
        cid, wake, db = session.persisted_conversation_id, controller.fleet_wake, bridge.runs_db
        row = store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="Review it", persist=True,
            metadata=MessageMetadata(
                origin=MESSAGE_ORIGIN_QUEUED_DELEGATION, delegated_run_id="cut-off"
            ),
        )
        receipt, _ = db.accept_queued_child(
            entry_id="entry", run_id="cut-off", conversation_id=cid,
            runtime_owner_id=wake.runtime_owner_id, definition_id="definition",
            definition_fingerprint="fingerprint",
            owner_message_id=row.persisted_message_id, source_parent_message_id=None,
            run_fields={"task": "Review it"},
        )
        with db.transaction() as conn:
            conn.execute(
                "UPDATE agent_runs SET queued_runtime_owner_id='an earlier app run' "
                "WHERE id='cut-off'"
            )
        db.set_status("cut-off", "error", "Interrupted by app restart")
        for _ in range(2):  # until it is dealt with, every start says so
            wake._paused.clear()
            await wake.recover()
            assert wake.pause_reason(cid) == "interrupted_work"

        console._set_console_rail_preference(
            right_open=True, section_updates={"agent": True}, notify_on_failure=False
        )
        console._sync_console_agent_section()
        await pilot.pause()
        await _scroll_into_view(
            pilot, console, "#console-inspector-section-agent-fleet-view-all"
        )
        read, failed = bridge.subagent_history_page, []

        def unreadable(*_args, **_kwargs):
            failed.append(True)
            raise OSError("run history is unreadable")

        bridge.subagent_history_page = unreadable  # a list never shown reviews nothing
        await pilot.click("#console-inspector-section-agent-fleet-view-all")
        assert await _settle(pilot, lambda: failed)
        await pilot.press("escape")
        assert await _settle(pilot, lambda: host.screen is console)
        await pilot.pause(0.5)
        assert wake.pause_reason(cid) == "interrupted_work"
        assert db.unconfirmed_queued_work(wake.runtime_owner_id)

        # Nor does a list without this run: an older page, or an earlier look.
        bridge.subagent_history_page = lambda *_args, **_kwargs: failed.append(1) or []
        failed.clear()
        await pilot.click("#console-inspector-section-agent-fleet-view-all")
        assert await _settle(pilot, lambda: failed)
        await pilot.pause(0.2)
        await pilot.press("escape")
        assert await _settle(pilot, lambda: host.screen is console)
        await pilot.pause(0.5)
        assert wake.pause_reason(cid) == "interrupted_work"

        bridge.subagent_history_page = read
        await pilot.click("#console-inspector-section-agent-fleet-view-all")
        assert await _settle(
            pilot, lambda: isinstance(host.screen, ConsoleAgentHistoryModal)
        )
        assert await _settle(
            pilot, lambda: host.screen.query_one(DataTable).row_count == 1
        )
        await pilot.press("escape")
        assert await _settle(pilot, lambda: host.screen is console)

        assert await _settle(pilot, lambda: wake.pause_reason(cid) is None)
        await wake.recover()  # the next start
        assert wake.pause_reason(cid) is None
        assert console._agent._console_agent_fleet_section_state().summary != "Paused"
        # Its record is kept as it was, and it still starts nothing.
        assert db.get_run("cut-off")["result"] == "Interrupted by app restart"
        assert db.automatic_work.snapshot(receipt.work_chain_id).status == (
            "review_required"
        )
        assert gateway.payloads == []
