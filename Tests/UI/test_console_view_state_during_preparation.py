"""TASK-49160: a config write that lands while a Send is being prepared."""

import asyncio
import threading

import pytest

from Tests.UI.test_console_hook_review_send_freeze import _until
from Tests.UI.test_console_received_intent_feedback import (
    _assert_pressed_reply,
    _install_received_wire_reply,
    _received_console_case,
    _send,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


def _change(change):
    """Make one change of the config; it runs on a worker thread, as a save does."""
    from tldw_chatbook import config

    if change == "tool-gate":
        return config.save_setting_to_cli_config("tools", "calculator_enabled", False)
    if change == "rail":
        return config.save_setting_to_cli_config(
            "console.rail_state", "inspector_open", True
        )
    # Under the save's own locks, so no read takes the edit up before the rail save.
    with config._settings_rebuild_lock(), config._config_file_lock():
        path = config._get_effective_config_path()
        path.write_text(path.read_text() + "\n[outside_edit]\nseen = true\n")
        return config.save_setting_to_cli_config(
            "console.rail_state", "inspector_open", True
        )


async def _settle_and_check(case, *, answered):
    def settled():
        return (
            not case.console._hooks._busy
            and case.console._console_pending_send is None
            and not case.runtime.has_custodied_turns(case.session.id)
        )

    assert await _until(settled, 60), "the Send never settled"
    if answered:
        _assert_pressed_reply(case)
    else:
        assert case.provider_calls == []
        assert case.composer.draft_text() == case.draft


async def _toggle_rail(case):
    """Open or close the Inspect rail as its shortcut does; wait for the save."""
    from tldw_chatbook import config

    before = config.current_config_identity()
    await case.console.action_toggle_console_inspector_rail()
    assert await _until(lambda: config.current_config_identity() != before, 7)


@pytest.mark.parametrize(
    ("route", "change"),
    [
        ("received", "rail"),
        ("received", "tool-gate"),
        ("received", "outside-edit"),
        ("ordinary", "rail"),
        ("ordinary", "tool-gate"),
    ],
)
async def test_a_config_change_while_a_send_is_prepared(monkeypatch, route, change):
    """An opened rail is no source of the Send; every other change still is."""
    from tldw_chatbook.UI.Console_Modules import wiring

    async with _received_console_case(
        monkeypatch, f"{route}-{change}", durable=True
    ) as case:
        _install_received_wire_reply(monkeypatch, case)
        if route == "ordinary":
            monkeypatch.setattr(
                wiring, "receive_console_visible_intent", lambda *_a, **_k: None
            )
        received = lambda: any(  # noqa: E731
            row.received_intent is not None for row in case.runtime._turn_custody.values()
        )
        _send(case, "enter")
        assert await _until(case.probe.entered.is_set, 30), "preparation never read"
        assert received() is (route == "received")
        if change == "rail":
            await _toggle_rail(case)
        else:
            assert await asyncio.wait_for(asyncio.to_thread(_change, change), 7)
        assert not case.probe.release_timed_out
        case.probe.release.set()
        await _settle_and_check(case, answered=change == "rail")


@pytest.mark.parametrize("change", ["rail", "tool-gate"])
async def test_a_save_that_lands_while_a_send_is_received(monkeypatch, change):
    """The press itself is read on the UI loop; a save can end on its worker then."""
    from tldw_chatbook.UI.Console_Modules import wiring

    async with _received_console_case(
        monkeypatch, f"press-{change}", durable=True
    ) as case:
        _install_received_wire_reply(monkeypatch, case)
        case.probe.release.set()
        receive = wiring.receive_console_visible_intent
        saves = []

        def saving_inside(*args, **kwargs):
            original = case.runtime.snapshot_console_staged_evidence

            def saving_first(*inner, **options):
                if not saves:
                    saves.append(None)
                    save = threading.Thread(
                        target=lambda: saves.append(_change(change))
                    )
                    save.start()
                    save.join(30)
                return original(*inner, **options)

            # The Send has read its settings; it reads the evidence next.
            with monkeypatch.context() as receiving:
                receiving.setattr(
                    case.runtime, "snapshot_console_staged_evidence", saving_first
                )
                return receive(*args, **kwargs)

        monkeypatch.setattr(wiring, "receive_console_visible_intent", saving_inside)
        _send(case, "enter")
        assert await _until(lambda: len(saves) == 2, 30), "nothing was saved"
        assert saves == [None, True]
        await _settle_and_check(case, answered=change == "rail")
