"""A Replace started from the running app reaches the user's keyring (TASK-48430).

The first process stands for the running app. It makes an encrypted backup and calls
the real ``recovery_restart.restart``; only the code that the restarted interpreter
runs is replaced, by a driver that uses the recovery service directly. No credential
store is patched: both processes find their keyring through the environment, which
names a stand-in. The OS keyring is never named and never reached.
"""

import os
from pathlib import Path

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run

# By name only: importing the class would register it with keyring in this process.
STANDIN = "Tests.Backup_Recovery.secretservice_standin.Keyring"
_NULL = "keyring.backends.null.Keyring"

_COMMON = r'''
import json, os, sqlite3, subprocess, sys, tomllib
from contextlib import closing
from pathlib import Path
from Tests import network_guard
network_guard.install()
import keyring
from Tests.Backup_Recovery.secretservice_standin import entries
# Whatever the code under test does, this process must never use the OS keyring.
backend = type(keyring.get_keyring())
assert backend.__module__ in (
    'Tests.Backup_Recovery.secretservice_standin', 'keyring.backends.null'), backend
from tldw_chatbook.Backup_Recovery.profile_paths import user_data_dir
from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

SCENARIO = SCENARIO_VALUE
GROUPS = {'personal_context': ('personal_context',),
          'calendar': ('workspaces',)}.get(SCENARIO, ('tools',))
PASSWORD, ROLLBACK = b'backup-test-password', b'rollback-test-password'
SERVER = 'https://peer.invalid'
CONTROL = Path.home() / 'recovery-control'

def data_file(selector, name):
    return user_data_dir(tomllib.loads(selector.read_text())) / name

def reviewed(service, start, acknowledged=(), seen=None):
    """Run one operation; a review of its omissions is acknowledged, then retried."""
    result = service.wait(start(acknowledged))
    new = set(result['review_issues']) - set(acknowledged)
    if seen is not None:
        seen.update(new)
    if result['state'] != 'succeeded' and new:
        pending = result['result'].get('journal_operation_id')
        if pending:
            aborted = service.wait(service.start_recovery(pending, action='abort'))
            assert aborted['result']['aborted'], dict(aborted)
        return reviewed(service, start, tuple(sorted(set(acknowledged) | new)), seen)
    assert result['state'] == 'succeeded', dict(result)
    return result
'''

_APP = (
    _COMMON
    + r'''
from Tests.Architecture.test_backup_owner_inventory import _device_only_record
from tldw_chatbook.Backup_Recovery import bootstrap, recovery_restart
from tldw_chatbook.Backup_Recovery.control_records import admission_authority
from tldw_chatbook.MCP.server_target_store import ConfiguredServerTargetStore
from tldw_chatbook.MCP.unified_control_models import ConfiguredServerTarget
from tldw_chatbook.Personal_Context.key_protector import KeyringProfileKeyProtector
from tldw_chatbook.Personal_Context.repository import PersonalContextRepository
from tldw_chatbook.Personal_Context.service import PersonalContextService
from tldw_chatbook.runtime_policy.server_credentials import (
    ServerCredentialScope, build_default_server_credential_store)

selector = Path(os.environ['TLDW_CONFIG_PATH'])
data = Path(os.environ['XDG_DATA_HOME']) / 'fixture'
data.mkdir(mode=0o700)
selector.write_text('[general]\nusers_name="default_user"\n[paths]\ndata_dir='
                    + json.dumps(str(data)) + '\n')
selector.chmod(0o600)
data_file(selector, '').mkdir(mode=0o700, parents=True, exist_ok=True)
PREPARE = """
import os
from pathlib import Path
from Tests import network_guard
network_guard.install()
from Tests.Backup_Recovery.test_capture_service import _populate_required_dependencies
from tldw_chatbook.Backup_Recovery.capture_service import preview_capture
selector = Path(os.environ['TLDW_CONFIG_PATH'])
_populate_required_dependencies(preview_capture((selector,), options={'allow_partial': True}))
"""
done = subprocess.run([sys.executable, '-c', PREPARE], capture_output=True, text=True,
                      timeout=240)
assert done.returncode == 0, done.stderr[-4000:]
admission_authority(bootstrap.default_bootstrap_root())

store = build_default_server_credential_store()
# The name the app itself uses for this profile (TLDW_CONFIG_PATH is set).
scope = ServerCredentialScope(str(selector), SERVER, 'api_key')
if SCENARIO == 'personal_context':
    repository = PersonalContextRepository(
        data_file(selector, 'tldw_chatbook_personal_context.db'),
        key_protector=KeyringProfileKeyProtector())
    PersonalContextService(repository).create_profile()
    repository.commit_record_version(
        _device_only_record(repository), expected_version_id=None)
elif SCENARIO == 'calendar':
    from tldw_chatbook.Calendar_Interop.caldav_credentials import CalDavCredentialStore
    from tldw_chatbook.Calendar_Interop.local_calendar_db import LocalCalendarDB
    calendar_store = CalDavCredentialStore()
    reference = calendar_store.store_credentials(
        username='alice', password='password-in-the-backup')
    database = LocalCalendarDB(data_file(selector, 'tldw_chatbook_calendar.db'))
    account = database.create_external_account(
        provider='caldav', display_name='Work', server_url='https://cal.invalid/dav/',
        username='alice', secret_ref=reference)
    database.close()
else:
    ConfiguredServerTargetStore(data_file(selector, 'mcp_server_targets.json')).save_targets(
        [ConfiguredServerTarget(server_id=SERVER, label='Peer', base_url=SERVER,
                                auth_reference='keyring:api_key')])
    store.set_scoped_secret(scope, 'password-in-the-backup')

archive = Path.home() / 'app.tldw-backup.zip.age'
service = RecoveryService(CONTROL)
try:
    def backup(acknowledged):
        options = {'data_groups': GROUPS, 'encrypted': True, 'credential_mode': 'include',
                   'acknowledged_credential_issues': acknowledged}
        preview = service.preview_backup((selector,), options=options)
        return service.start_backup((selector,), preview.scope_digest, archive,
                                    options=options, password=PASSWORD)
    reviewed(service, backup)
finally:
    service.close()
if SCENARIO == 'calendar':
    # As the app does it: a new entry, then the account, then the old entry goes.
    # So the backup names an entry that the keyring no longer has.
    current = calendar_store.store_credentials(
        username='alice', password='password-since-the-backup')
    database = LocalCalendarDB(data_file(selector, 'tldw_chatbook_calendar.db'))
    database.update_external_account(account.id, {'secret_ref': current})
    database.close()
    calendar_store.delete_credentials(reference)
elif SCENARIO != 'personal_context':
    store.set_scoped_secret(scope, 'password-since-the-backup')
assert not network_guard.blocked_attempts()
os.environ['TEST_PROVIDER_API_KEY'] = 'private-fixture-key'
recovery_restart._ENTRY = DRIVER
recovery_restart.restart(recovery_restart.RecoveryRestart(archive, selector))
'''
)

_RECOVERY = (
    r"""
import json, sys
from pathlib import Path
import psutil
_process = psutil.Process()
_receipt = Path.home() / 'restart-process.json'
_receipt.with_suffix('.tmp').write_text(json.dumps(
    {'pid': _process.pid, 'create_time': _process.create_time()}))
_receipt.with_suffix('.tmp').replace(_receipt)
"""
    + _COMMON
    + r'''
assert 'TEST_PROVIDER_API_KEY' not in os.environ
archive, selector = map(Path, sys.argv[1:3])
before = entries()
service = RecoveryService(CONTROL)
seen = set()
try:
    inspection = service.start_inspection(archive, password=PASSWORD)
    assert service.wait(inspection)['state'] == 'succeeded'
    (profile,) = service.summary(inspection)['profile_ids']

    if SCENARIO == 'isolated':
        base = Path.home() / 'isolated' / 'copy'
        base.parent.mkdir(mode=0o700)
        reviewed(service, lambda ack: service.start_restore(inspection, service.preview_restore(
            inspection, mode='isolated', profile_bases={profile: base},
            external_destinations={}, profile_names={profile: 'restored'}, target=None,
            data_groups=GROUPS, acknowledged_credential_issues=ack)))
        (entry,) = service.profiles()
        # The real launch: only the program the child runs is shortened.
        from tldw_chatbook.Backup_Recovery import isolated_restore
        CHILD = """
import os, sys
from pathlib import Path
assert os.environ['PYTHON_KEYRING_BACKEND'] == 'keyring.backends.null.Keyring'
from tldw_chatbook.Backup_Recovery import isolated_restore
isolated_restore.select_profile(sys.argv[1], Path(sys.argv[2]))
import keyring
assert type(keyring.get_keyring()).__module__ == 'keyring.backends.null'
# Recovery mode started from this profile has no keyring either.
assert (isolated_restore._recovery_launch_environment()['PYTHON_KEYRING_BACKEND']
        == 'keyring.backends.null.Keyring')
"""
        call = subprocess.call
        def shortened(argv, **options):
            assert argv[4] == '--recovery-profile'
            return call([sys.executable, '-P', '-c', CHILD, argv[5], argv[7]], **options)
        isolated_restore.subprocess.call = shortened
        assert isolated_restore.launch_profile(entry['profile_id'], CONTROL) == 0
        assert entries() == before
    else:
        def replace(acknowledged):
            plan = service.preview_restore(
                inspection, mode='replace', profile_bases={}, target_configs={profile: selector},
                external_destinations={}, profile_names={},
                target=service.preview_backup((selector,), options={}), data_groups=GROUPS,
                acknowledged_credential_issues=acknowledged)
            return service.start_restore(inspection, plan, rollback_password=ROLLBACK)
        result = reviewed(service, replace, seen=seen)
        # Every entry from before the restore is still there, unchanged. The store's
        # own index of its entries is the one value that a new entry updates.
        after = entries()
        for name, users in before.items():
            for user, value in users.items():
                if not user.startswith('__credential_refs__'):
                    assert after[name][user] == value, user
    if SCENARIO == 'server':
        (target,) = json.loads(
            data_file(selector, 'mcp_server_targets.json').read_text())['targets']
        purpose = target['auth_reference'].removeprefix('keyring:')
        assert purpose.startswith('recovery_'), purpose
        # The app finds it: same profile name, server and referenced purpose.
        from tldw_chatbook.runtime_policy.server_credentials import (
            ServerCredentialScope, build_default_server_credential_store)
        store = build_default_server_credential_store()
        read = lambda name: store.get_scoped_secret(
            ServerCredentialScope(str(selector), SERVER, name))
        assert read(purpose) == 'password-in-the-backup'
        assert read('api_key') == 'password-since-the-backup'
    elif SCENARIO == 'calendar':
        path = data_file(selector, 'tldw_chatbook_calendar.db')
        with closing(sqlite3.connect(path)) as connection:
            (reference,) = connection.execute(
                'SELECT secret_ref FROM external_calendar_accounts').fetchone()
        assert reference.startswith('caldav:recovery_'), reference
        from tldw_chatbook.Calendar_Interop.caldav_credentials import (
            CALENDAR_CALDAV_KEYRING_SERVICE, CalDavCredentialStore)
        calendar_store = CalDavCredentialStore()
        assert calendar_store.load_credentials(reference).secret == 'password-in-the-backup'
        (current,) = before[CALENDAR_CALDAV_KEYRING_SERVICE]
        assert calendar_store.load_credentials(current).secret == 'password-since-the-backup'
    if SCENARIO in ('server', 'calendar'):
        # The safety copy kept the current password, with nothing to acknowledge for it.
        assert not {i for i in seen if i.startswith(
            ('credential_unreadable', 'credential_missing', 'credential_store',
             'credential_keychain'))}, seen
        copy = service.start_copy_inspection(
            result['result']['journal_operation_id'], password=ROLLBACK)
        assert service.wait(copy)['state'] == 'succeeded'
        import zipfile
        with zipfile.ZipFile(service.inspection(copy).path) as sealed:
            kept = b''.join(sealed.read(name) for name in sealed.namelist())
        assert b'password-since-the-backup' in kept
    if SCENARIO == 'personal_context':
        path = data_file(selector, 'tldw_chatbook_personal_context.db')
        with closing(sqlite3.connect(path)) as connection:
            (account,) = connection.execute('SELECT key_account FROM profile_meta').fetchone()
        assert account.startswith('personal-context:recovery_'), account
        from tldw_chatbook.Personal_Context.key_protector import KeyringProfileKeyProtector
        from tldw_chatbook.Personal_Context.repository import PersonalContextRepository
        restored = PersonalContextRepository(path, key_protector=KeyringProfileKeyProtector())
        assert [row.record_id for row in restored.list_records()] == ['record-device-only']
finally:
    service.close()
assert not network_guard.blocked_attempts()
print('retired and reopened')
'''
)


@pytest.mark.timeout(840)
@pytest.mark.parametrize(
    "scenario", ["server", "calendar", "personal_context", "isolated"]
)
def test_the_real_restart_gives_replace_but_no_isolated_profile_the_keyring(
    tmp_path, monkeypatch, scenario
):
    """``server``, ``calendar`` and ``personal_context`` finish a Replace with the
    password or key in a new entry. ``isolated`` opens a separately restored profile
    from the same restarted process: it, and recovery mode started from it, get no
    keyring."""
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", STANDIN)
    driver = _RECOVERY.replace("SCENARIO_VALUE", repr(scenario))
    script = f"DRIVER = {driver!r}\n" + _APP.replace("SCENARIO_VALUE", repr(scenario))
    _run(
        tmp_path,
        "restart-keyring",
        scenario,
        script=script,
        timeout=300,
        expect_restart=True,
    )


def test_the_restart_passes_on_only_what_selects_the_keyring(monkeypatch):
    from tldw_chatbook.Backup_Recovery import isolated_restore

    selectors = {
        "PYTHON_KEYRING_BACKEND": STANDIN,
        "KEYRING_PROPERTY_PREFERRED_COLLECTION": "/org/freedesktop/secrets/collection/x",
        "KEYCHAIN_PATH": "/scratch/other.keychain-db",
        "XDG_CONFIG_HOME": "/scratch/config",
        "LOCALAPPDATA": "/scratch/local",
        "DBUS_SESSION_BUS_ADDRESS": "unix:path=/scratch/bus",
        "XDG_RUNTIME_DIR": "/scratch/run",
        "XDG_CURRENT_DESKTOP": "KDE",
    }
    for name, value in selectors.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("OPENAI_API_KEY", "private-fixture-key")
    monkeypatch.setenv("TLDW_CONFIG_PATH", "/scratch/profile/config.toml")

    isolated = isolated_restore._launch_environment()
    recovery = isolated_restore._recovery_launch_environment()

    assert isolated["PYTHON_KEYRING_BACKEND"] == _NULL
    assert not set(selectors) & set(isolated) - {"PYTHON_KEYRING_BACKEND"}
    assert recovery == {**isolated, **selectors}

    # Nothing chosen: keyring finds the user's own, as in the normal app.
    for name in selectors:
        monkeypatch.delenv(name)
    del isolated["PYTHON_KEYRING_BACKEND"]
    assert isolated_restore._recovery_launch_environment() == isolated


@pytest.mark.parametrize("named", [True, False])
def test_the_restart_keeps_the_name_the_app_stores_server_passwords_under(
    monkeypatch, named
):
    """The app stores a server password under the configuration path only when
    ``TLDW_CONFIG_PATH`` is set, so naming the default path makes a difference."""
    from tldw_chatbook.Backup_Recovery import isolated_restore
    from tldw_chatbook.Backup_Recovery.credentials import profile_credential_scopes
    from tldw_chatbook.Backup_Recovery.models import Inventory, StorageItem
    from tldw_chatbook.Backup_Recovery.profile_paths import default_config_path

    default = default_config_path()
    if named:
        monkeypatch.setenv("TLDW_CONFIG_PATH", str(default))
    else:
        monkeypatch.delenv("TLDW_CONFIG_PATH", raising=False)
    environment = isolated_restore._recovery_launch_environment()
    monkeypatch.setattr(os, "environ", environment)
    item = StorageItem("config", "profile:p:config", Path(default), "included", ())
    assert profile_credential_scopes(Inventory((item,), True, "scope", ())) == {
        "p": str(default) if named else None
    }


def test_a_missing_keyring_is_named_when_a_restore_or_rollback_needs_it():
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        issue_code,
        issue_message,
    )

    code = issue_code(ValueError("credential_store_unavailable"))
    assert code == "credential_store_unavailable"
    assert "keyring" in issue_message(code)
    assert issue_message(code) != issue_message("backup_operation_failed")

    # A rollback stages in the same way, but offers no other mode and no groups.
    code = issue_code(ValueError("credential_store_unavailable"), kind="later_rollback")
    assert code == "rollback_credential_store_unavailable"
    assert "keyring" in issue_message(code)
    assert "separate profile" not in issue_message(code)
