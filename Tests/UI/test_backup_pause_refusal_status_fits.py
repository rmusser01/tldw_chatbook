"""TASK-43700: a pause refusal's issue line stays visible at 80x24.

The Backup screen's status box is capped at five lines (``max-height: 5``),
with 76 columns for text. It shows the state, then the detail the app named
when it refused to pause, then the issue copy and its code. The code is the
last line, so finding it in the exported screenshot means nothing is clipped.
TASK-48505 adds the refusals that a pending recovery names in the same box.
"""

import pytest

from tldw_chatbook.Backup_Recovery.runtime_maintenance import unsaved_work_detail
from tldw_chatbook.Backup_Recovery.unsaved_editors import UnsavedEditor
from tldw_chatbook.Chat.console_voice_process import HANDS_FREE_SPEECH_MODEL_STRANDED

_DRAFT = (
    UnsavedEditor("Console drafts and attachments", "needs_user_save_discard"),
    UnsavedEditor("Console composer", "needs-user-save-discard"),
)
_CASES = {
    # What a plain Console draft names (the end-to-end draft case).
    "draft": ("needs_user_save_discard", unsaved_work_detail(_DRAFT)),
    # The same draft while another owner could not be checked.
    "draft_and_unchecked": (
        "needs_user_save_discard",
        unsaved_work_detail(
            _DRAFT + (UnsavedEditor("Editor", "unknown-editor-state"),)
        ),
    ),
    "stranded_hands_free": ("speech_model_in_use", HANDS_FREE_SPEECH_MODEL_STRANDED),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", sorted(_CASES))
async def test_the_refusal_code_is_visible_at_80_by_24(tmp_path, case):
    from textual.widgets import Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery import pause_refusals
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    code, detail = _CASES[case]
    service = RecoveryService(tmp_path / "control")

    def refused(_operation, _cancel):
        raise pause_refusals.refused_pause(code, detail)

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service, config_paths=()))

    app = Harness()
    try:
        state = service.wait(service._start("backup", refused), timeout=10)
        assert state["state"] == "failed" and tuple(state["issues"]) == (code,)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.click("#backup-open-create")
            screen = app.screen
            status = screen.query_one("#backup-status", Static)
            for _ in range(50):
                if f"({code})" in str(status.content):
                    break
                await pilot.pause(0.05)
            text = str(status.content)
            assert detail in text and f"({code})" in text, text
            await pilot.pause()
            assert f"({code})" in app.export_screenshot(), (text, status.region)
    finally:
        service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["rollback", "publication"])
async def test_a_stray_log_refusal_is_visible_at_80_by_24(tmp_path, prefix):
    from textual.widgets import Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    code = f"{prefix}_sqlite_sidecar_present"
    service = RecoveryService(tmp_path / "control")

    def refused(operation, _cancel):
        service._update(
            operation,
            phase="recovery_required",
            result={"journal_operation_id": "a" * 32},
        )
        raise ValueError(code)

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service, config_paths=()))

    app = Harness()
    try:
        state = service.wait(service._start("recover", refused), timeout=10)
        assert state["issues"] == (code,)
        async with app.run_test(size=(80, 24)) as pilot:
            status = app.screen.query_one("#backup-status", Static)
            for _ in range(100):
                if f"({code})" in str(status.content):
                    break
                await pilot.pause(0.05)
            assert "Leave it in place." in str(status.content)
            await pilot.pause()
            assert f"({code})" in app.export_screenshot(), status.region
    finally:
        service.close()
