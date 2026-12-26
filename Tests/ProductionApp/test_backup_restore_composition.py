"""Canonical F9 composition uses actual services in a fresh selected process."""

import sys

import pytest

from Tests.Backup_Recovery.native_package import (
    native_package as native_package,  # noqa: PLC0414 - installed product fixture
)
from Tests.Backup_Recovery.test_home_citation_retirement import _run


@pytest.fixture(autouse=True)
def _disable_model_catalog_refresh():
    """The child installs its network guard before importing the actual app."""


_ENTRY = r"""
import asyncio, os, sys
from pathlib import Path
from Tests.network_guard import install, blocked_attempts
install()
for name in ('sounddevice', 'pyaudio'): sys.modules[name] = None
import keyring
from keyring.backends.null import Keyring
keyring.set_keyring(Keyring())
import tldw_chatbook
installed = os.environ.get('TLDW_TEST_INSTALLED_PACKAGE')
if installed:
    assert Path(tldw_chatbook.__file__).resolve() == Path(installed) / 'tldw_chatbook' / '__init__.py'
selector = Path(os.environ['TLDW_CONFIG_PATH'])
selector.write_text('[general]\nusers_name="default_user"\ndefault_tab="settings"\n[first_run]\nsetup_completed=true\n[splash_screen]\nenabled=false\n')
selector.chmod(0o600)
from tldw_chatbook.app import TldwCli, SettingsProvider
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen
from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService, default_control_root
# F9 opens Kanban since 04233174e6; open Settings by its own shortcut (TASK-41305).
from tldw_chatbook.UI.Navigation.shell_destinations import SHELL_DESTINATION_SHORTCUTS
async def main():
    app = TldwCli()
    app.app_config['_first_run'] = False
    app.app_config.setdefault('first_run', {})['setup_completed'] = True
    assert getattr(app, '_recovery_service', None) is None
    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.press(SHELL_DESTINATION_SHORTCUTS['settings'])
        for _ in range(100):
            if isinstance(app.screen, SettingsScreen): break
            await pilot.pause(.05)
        assert isinstance(app.screen, SettingsScreen), type(app.screen)
        button = app.screen.query_one('#settings-backup-restore')
        button.scroll_visible(immediate=True)
        await pilot.pause()
        assert await pilot.click('#settings-backup-restore'), (button.region, button.visible)
        await pilot.pause()
        assert isinstance(app.screen, BackupRestoreScreen), type(app.screen)
        service = app.recovery_service
        assert isinstance(service, RecoveryService)
        assert app.screen.service is service
        assert app.screen.config_paths == (selector,)
        assert app.screen.include_known_profiles
        assert service.control_root == default_control_root()
        await pilot.press('escape')
        assert isinstance(app.screen, SettingsScreen)
        provider = SettingsProvider(app.screen)
        assert any('Backup & Restore' in str(hit.text) for hit in [item async for item in provider.discover()])
        provider.handle_setting('backup_restore')
        await pilot.pause()
        assert app.screen.service is service
    assert service._closed
    assert not blocked_attempts(), blocked_attempts()
    print('retired and reopened')
asyncio.run(main())
"""


def test_canonical_f9_entry_reuses_app_service_and_shutdown_closes_it(tmp_path):
    _run(tmp_path, "entry", "normal", script=_ENTRY, timeout=120)


_BACKUP = (
    _ENTRY.split("async def main():", 1)[0]
    + r"""
from textual.widgets import Input, Button, Static
from tldw_chatbook.Backup_Recovery import archive_reader, storage_admission
from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits
from threading import Event
async def main():
    app = TldwCli()
    app.app_config['_first_run'] = False
    app.app_config.setdefault('first_run', {})['setup_completed'] = True
    destination = Path.home() / 'mounted.tldw-backup.zip'
    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.press(SHELL_DESTINATION_SHORTCUTS['settings'])
        await pilot.pause()
        assert await pilot.click('#settings-backup-restore')
        await pilot.pause()
        await pilot.click('#backup-open-create')
        screen = app.screen
        screen.query_one('#backup-destination', Input).value = str(destination)
        await pilot.pause()
        await pilot.click('#backup-review')
        try:
            async with asyncio.timeout(90 if sys.platform=='win32' else 30):
                while screen.query_one('#backup-create', Button).disabled:
                    await asyncio.sleep(.05)
                    message = str(screen.query_one('#backup-message', Static).render())
                    assert 'failed' not in message.lower(), message
        except TimeoutError:
            print('BACKUP_REVIEW_TIMEOUT', {
                'message': str(screen.query_one('#backup-message', Static).render()),
                'coverage': str(screen.query_one('#backup-coverage', Static).render()),
            }, flush=True)
            raise
        assert 'Complete coverage' in str(screen.query_one('#backup-coverage', Static).render())
        print('checkpoint: review complete', flush=True)
        await pilot.click('#backup-create')
        service = app.recovery_service
        async with asyncio.timeout(225 if sys.platform=='win32' else 75):
            while service.current() is None:
                await asyncio.sleep(.05)
            operation = service.current()['operation_id']
            print('checkpoint: accepted', dict(service.current()), flush=True)
            await pilot.press('escape')
            assert isinstance(app.screen, SettingsScreen)
            while service.status(operation)['state'] == 'running':
                await asyncio.sleep(.05)
        result = service.status(operation)
        print('checkpoint: terminal', dict(result), flush=True)
        assert result['state'] == 'succeeded', dict(result)
        assert result['result']['archive_verified'] and result['result']['path'] == str(destination)
        assert storage_admission._pause is None
        app.chachanotes_db.add_note('After mounted backup', 'Ordinary native writer resumed.')
        await pilot.click('#settings-backup-restore')
        await pilot.pause()
        assert str(destination) in str(app.screen.query_one('#backup-status', Static).render())
        verified = await asyncio.to_thread(archive_reader.acquire, destination, password=None,
            work_root=Path.home() / 'mounted-readback', limits=ArchiveLimits(), cancel=Event())
        assert archive_reader.verify_sealed(verified).consistency == 'coherent'
    assert not blocked_attempts(), blocked_attempts()
    print('retired and reopened')
asyncio.run(main())
"""
)


@pytest.fixture
def retained_child_output(tmp_path, monkeypatch):
    """Keep the primary native error even if production shutdown also fails."""
    import subprocess

    run = subprocess.run

    def retained_output(*args, **kwargs):
        try:
            result = run(*args, **kwargs)
        except subprocess.TimeoutExpired as error:
            partial = [error.stdout or b"", error.stderr or b""]
            (tmp_path / "child-output.log").write_text(
                "\n".join(
                    item.decode("utf-8", errors="replace")
                    if isinstance(item, bytes)
                    else item
                    for item in partial
                ),
                encoding="utf-8",
            )
            raise
        (tmp_path / "child-output.log").write_text(result.stdout + "\n" + result.stderr)
        return result

    monkeypatch.setattr(subprocess, "run", retained_output)


def test_actual_mounted_backup_publishes_verified_archive_after_navigation(
    tmp_path, retained_child_output, native_package
):
    _run(
        tmp_path,
        "backup",
        "normal",
        script=_BACKUP,
        timeout=480 if sys.platform == "win32" else 120,
        installed_package=native_package,
    )


_ISOLATED = (
    _ENTRY.split("async def main():", 1)[0]
    + r"""
from textual.widgets import Input, Button, Static
from Tests.Backup_Recovery.test_restore_plan import sealed
from tldw_chatbook.Backup_Recovery.profile_catalog import ProfileCatalog
def config_manifest(doc):
    doc['owners'][0]['owner_id'] = 'config'
    doc['files'][0].update(owner_id='config', logical_id='profile:profile:config', relative_path='config.toml')
    doc['dependency_groups'][0]['members'] = ['profile:profile:config']
    # A real config file sits under a synthetic root; a plain root would map onto the config path itself.
    doc['directories'][0]['synthetic'] = True
archive = sealed(Path.home(), mutate=config_manifest, data=b'[general]\nusers_name="original"\n')
parent = Path.home() / 'chosen-destinations'
parent.mkdir(mode=0o700)
async def main():
    app = TldwCli()
    app.app_config['_first_run'] = False
    app.app_config.setdefault('first_run', {})['setup_completed'] = True
    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.press(SHELL_DESTINATION_SHORTCUTS['settings'])
        await pilot.pause()
        await pilot.click('#settings-backup-restore')
        await pilot.pause()
        await pilot.click('#backup-open-inspect')
        screen = app.screen
        screen.query_one('#backup-source', Input).value = str(archive.path)
        await pilot.click('#backup-inspect')
        async with asyncio.timeout(15):
            while not screen.query_one('#backup-restore-form').display:
                await asyncio.sleep(.03)
        for index, slot in enumerate(screen._inspection_summary['destination_slots']):
            # Each slot is a profile base; config/ and data/ are made beneath it.
            assert slot['kind'] == 'profile_base', slot
            screen.query_one(f'#backup-root-{index}', Input).value = str(parent / 'profile')
        screen.query_one('#backup-profile-name-0', Input).value = 'Recovered UI profile'
        review = screen.query_one('#backup-review-restore', Button)
        review.focus()
        await pilot.pause()
        await pilot.press('enter')
        async with asyncio.timeout(20):
            while screen.query_one('#backup-start-restore', Button).disabled:
                await asyncio.sleep(.03)
                text = str(screen.query_one('#backup-restore-preview', Static).render())
                assert 'refused' not in text, text
        assert 'Restore:' in str(screen.query_one('#backup-restore-preview', Static).render())
        print('checkpoint: isolated plan reviewed', flush=True)
        screen.query_one('#backup-start-restore', Button).focus()
        await pilot.press('enter')
        service = app.recovery_service
        async with asyncio.timeout(35):
            # Start runs start_restore on a worker thread; until it does,
            # current() is still the inspection. Read status() only at the end:
            # it reads the pending records, and the restore may be writing one.
            while (current := service.current())['kind'] != 'restore' or current['state'] == 'running':
                await asyncio.sleep(.03)
                text = str(screen.query_one('#backup-message', Static).render())
                assert 'could not start' not in text, text
        state = service.status(current['operation_id'])
        print('checkpoint: isolated terminal', dict(state), flush=True)
        assert state['state'] == 'succeeded' and state['result']['restoration_validated'], dict(state)
        await pilot.pause()
        async with asyncio.timeout(5):
            while 'Restoration validated' not in str(screen.query_one('#backup-status', Static).render()):
                await asyncio.sleep(.03)
        assert 'Restoration validated' in str(screen.query_one('#backup-status', Static).render())
        config_path, data_path = ProfileCatalog(service.control_root).resolve(state['result']['profile_id'])
        assert config_path == parent / 'profile' / 'config' / 'config.toml', str(config_path)
        assert data_path == parent / 'profile' / 'data', str(data_path)
        import tomllib
        assert tomllib.loads(config_path.read_text())['general']['users_name'] == 'Recovered UI profile'
        assert not state['result'].get('opened', False)
    assert not blocked_attempts(), blocked_attempts()
    print('retired and reopened')
asyncio.run(main())
"""
)


def test_mounted_isolated_restore_uses_reviewed_local_destination_slots(
    tmp_path, retained_child_output
):
    _run(tmp_path, "isolated", "normal", script=_ISOLATED, timeout=120)
