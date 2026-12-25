"""A setting saved while a workflow phase reads its configuration (TASK-49160)."""

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run

pytestmark = pytest.mark.bootstrap_profile

_SCRIPT = r"""
import asyncio, os, sys
from pathlib import Path
from Tests import network_guard, real_profile_guard
from Tests.windows_private_fixture_runner import user_fixture_default_owner
network_guard.install(); real_profile_guard.install()
os.environ.update(TLDW_AGENTS_WORKFLOW_RUNS_ENABLED="true", TLDW_AGENTS_AUTOWAKE_ENABLED="false", OPENAI_API_KEY="private-workflow-test")
from Tests.Chat import test_workflow_view_state_during_preparation as journeys
with user_fixture_default_owner():
    asyncio.run(journeys.saved_during_phase(Path(os.environ["XDG_DATA_HOME"]).parent, *sys.argv[1:3]))
print("retired and reopened")
"""


@pytest.mark.parametrize(
    ("purpose", "saved"),
    [
        ("planning", "rail"),
        ("planning", "tool-gate"),
        ("planning", "read-edit"),
        ("execution", "rail"),
        ("execution", "tool-gate"),
        ("execution", "outside-edit"),
    ],
)
def test_a_setting_saved_while_a_phase_is_prepared(tmp_path, purpose, saved):
    """View state is no source of the phase; any other change still is.

    ``outside-edit`` is brought in by a rail save. ``read-edit`` is taken up by
    a plain read, which raises no generation: the skill trust that the first
    phase is still building must notice it.
    """
    _run(tmp_path, purpose, saved, script=_SCRIPT, timeout=180)


async def saved_during_phase(tmp_path, purpose, saved):
    import asyncio
    import functools
    import threading

    from Tests.Chat.workflow_rig import WorkflowProvider, build_workflow_rig
    from tldw_chatbook import config
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Chat import console_configuration_preparation as preparation

    def change():
        if saved == "tool-gate":
            return config.save_setting_to_cli_config(
                "tools", "calculator_enabled", False
            )
        if saved != "rail":
            path = config._get_effective_config_path()
            path.write_text(path.read_text() + "\n[outside_edit]\nseen = true\n")
        if saved != "read-edit":
            rail = "console_rail_state:test"
            return config.save_setting_to_cli_config(
                "console.rail_state", rail, {"right_open": True}
            )
        return "outside_edit" in config.load_settings()["COMPREHENSIVE_CONFIG_RAW"]

    original = preparation.resolve_turn_tool_policy_profile_id
    saves = []

    @functools.wraps(original)
    def saving_first(*args, **kwargs):
        # The phase's own configuration read is running here, on its worker.
        if not saves:
            saves.append(None)
            save = threading.Thread(target=lambda: saves.append(change()))
            save.start()
            save.join(30)
        return original(*args, **kwargs)

    rig = await build_workflow_rig(tmp_path, None, WorkflowProvider())

    async def start():
        rig.workflow = await rig.coordinator.start(
            rig.workflow.request, launch_id=rig.workflow.launch_id
        )
        return await rig.wait_for_status("awaiting_phase_review", timeout=60)

    async def execute():
        decision = await rig.service.call(
            rig.service.prepare_decision, rig.workflow.id, phase_id="phase-1"
        )
        await rig.coordinator.approve(decision, command_id="approved-once")
        run = rig.coordinator._runs[rig.workflow.id]
        await asyncio.wait_for(asyncio.shield(run.driver), 90)

    try:
        if purpose == "execution":
            await start()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                preparation, "resolve_turn_tool_policy_profile_id", saving_first
            )
            if purpose == "execution":
                await execute()
            elif saved == "rail":
                await start()
            else:
                with pytest.raises(RecoveryRequired, match="owner_changed"):
                    await start()
        assert saves == [None, True], "the setting was not saved during preparation"
        calls = [key for key, _ in rig.provider.calls]
        expected = ["planning"] if purpose == "execution" else []
        if saved == "rail":
            expected.append({"execution": "task-1"}.get(purpose, "planning"))
        assert calls == expected
        if purpose == "execution":
            status = (await rig.coordinator.get(rig.workflow.id)).status
            assert status == ("awaiting_result_review" if saved == "rail" else "paused")
    finally:
        await rig.close()
